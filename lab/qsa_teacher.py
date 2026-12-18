"""Single-request teacher forcing for the disposable QSA worker only."""
import json
import math
import os
from pathlib import Path

import qsa_hybrid as hook
from qsa_teacher_data import CORPUS, STEPS, digest, documents, prepare
from sources import sha256

ARMS = ("a1", "a2", "prefix", "packed")
PATHS = (0, 0, 1, 2)
_worker = None


def order(doc, length):
    # Four rotations balance position and first-order carryover for each length.
    offset = doc + int(length == 16384)
    return [ARMS[(offset + i) % 4] for i in (0, 1, 3, 2)]


def score(logits, target, greedy):
    """One aligned time step, four rows in ARMS order. Never store the vocabulary."""
    import torch

    if logits.ndim != 2 or logits.size(0) != len(ARMS) or not 0 <= target < logits.size(1):
        raise ValueError("Invalid logits or target")
    valid = torch.isfinite(logits[0])
    if (valid.sum() < 2 or not valid[target] or torch.isnan(logits).any()
            or torch.isposinf(logits).any() or not torch.equal(torch.isfinite(logits), valid.expand_as(logits))):
        raise ValueError("Invalid logits, incompatible support or masked target")
    x = logits.float()
    lp = x.log_softmax(-1)
    top, ids = x.topk(2, dim=1)
    # Tied maxima need not have the same index in argmax and topk.
    actual = torch.tensor(greedy, device=x.device)
    if (actual.shape != (4,) or (actual < 0).any() or (actual >= x.size(1)).any()
            or not torch.equal(x.gather(1, actual[:, None])[:, 0], top[:, 0])):
        raise ValueError("Forced or non-greedy token observed before scoring")
    second = torch.where(ids[:, 0] == actual, ids[:, 1], ids[:, 0])
    delta = (lp[0] - lp).masked_fill(~valid, 0)
    kl = (lp[0].exp() * delta).sum(1)
    difference = (x - x[0]).masked_fill(~valid, 0)
    centered = (difference - difference.sum(1, keepdim=True) / valid.sum()).masked_fill(~valid, 0)
    rms = (centered.square().sum(1) / valid.sum()).sqrt()
    metrics = torch.stack([lp[:, target], top[:, 0] - top[:, 1], kl, rms], dim=1).tolist()
    result = {}
    for arm, first, other, values in zip(ARMS, greedy, second.tolist(), metrics, strict=True):
        logp, margin, divergence, error = values
        if not all(map(math.isfinite, values)) or divergence < -1e-5:
            raise ValueError("Invalid teacher statistics")
        result[arm] = dict(top1=first, top2=other, margin=margin, target_logprob=logp,
                           kl=max(0., divergence), centered_rms=error)
    return result


def snapshot(logits, batch):
    state = hook.control()
    if state[0] != hook.SERVICE or not state[13]:
        return None
    if (not batch.sampling_info.is_all_greedy or batch.return_logprob
            or logits.ndim != 2 or logits.size(0) != 1):
        raise RuntimeError("Teacher forcing requires greedy TP1 and a single sequence")
    return logits.detach().clone()


class Worker:
    """Keep up to three trajectories for one prompt; discard them after alignment."""

    def __init__(self, cases):
        self.cases = cases
        self.case = 0
        self.slot = 0
        self.step = 0
        self.saved = {}

    def accept(self, state, raw, batch, natural):
        import torch

        case = int.from_bytes(state[14:18], "little")
        arm = state[13] - 1
        step = state[9]
        if (case != self.case or case >= len(self.cases) or not 0 <= arm < 4
                or state[11] != PATHS[arm] or step != self.step):
            raise RuntimeError("Teacher request out of order")
        meta = self.cases[case]
        if meta["order"][self.slot] != ARMS[arm] or len(meta["target_ids"]) != STEPS:
            raise RuntimeError("Unexpected teacher arm or target length")
        length = meta["length"]
        target = meta["target_ids"][step]
        if (natural.numel() != 1 or not 0 <= target < raw.size(1) or not raw[0, target].isfinite()
                or batch.seq_lens.numel() != 1 or batch.seq_lens.item() != length + step
                or batch.positions.flatten()[-1].item() != length + step - 1):
            raise RuntimeError("Wrong sampling position, shape or target")
        inputs = batch.input_ids.flatten()
        if step == 0:
            if batch.forward_mode.name != "EXTEND" or digest(inputs.tolist()) != meta["input_ids_hash"]:
                raise RuntimeError("Teacher prefill does not match the manifest")
        elif (not batch.forward_mode.is_decode() or inputs.numel() != 1
              or inputs.item() != meta["target_ids"][step - 1]):
            raise RuntimeError("Decoder did not consume the preceding forced token")

        self.saved.setdefault(step, {})[ARMS[arm]] = (raw, natural.item())
        if self.slot == 3:
            rows = self.saved.pop(step)
            values, greedy = zip(*(rows[a] for a in ARMS))
            data = score(torch.cat(values), target, list(greedy))
            hook.record("teacher_steps.jsonl", case=case, step=step, target=target,
                        position=length + step - 1, history=history(meta, step), arms=data)
        self.step += 1
        state[9] = self.step
        if self.step == STEPS:
            self.step = 0
            self.slot = (self.slot + 1) % 4
            if self.slot == 0:
                self.case += 1
        return torch.full_like(natural, target)


def history(meta, step):
    return digest([meta["input_ids_hash"], meta["target_ids"][:step]])


def force(raw, current, batch, natural):
    import torch
    global _worker

    if not torch.equal(raw, current):
        raise RuntimeError("Sampling pipeline modified raw logits")
    if _worker is None:
        path = Path(os.environ["QSA_AUDIT"]).with_name("teacher_inputs.json")
        _worker = Worker(json.loads(path.read_text())["cases"])
    return _worker.accept(hook.control(), raw, batch, natural)


def run(a, state, folder, pilot, *, post, generate, switch, counts):
    from qsa_teacher_report import summarize

    model = Path(a.model)
    vocab = model / "tiktoken.model"
    config = model / "tokenizer_config.json"
    if vocab.is_file():
        # The native Qwen4 snapshot keeps tokenizer.json only in tokenizer-compat/.
        added = json.loads(config.read_text())["added_tokens_decoder"]
        forbidden = {int(i) for i, v in added.items() if v.get("special")}
    else:
        vocab = model / "tokenizer.json"
        forbidden = {v["id"] for v in json.loads(vocab.read_text())["added_tokens"] if v.get("special")}
    for filename in ("config.json", "generation_config.json"):
        if (model / filename).exists():
            eos = json.loads((model / filename).read_text()).get("eos_token_id")
            if eos is not None:
                forbidden.update(eos if isinstance(eos, list) else [eos])

    docs = [d for d in documents() if pilot or d["split"] == "smoke"]
    docs.sort(key=lambda d: d["split"] != "smoke")
    samples = prepare(docs, lambda text: post(a, "tokenize", dict(prompt=text, add_special_tokens=False))["tokens"],
                      forbidden)
    cases = []
    for i, (meta, _) in enumerate(samples):
        cases.append(dict(meta, order=order(i // 2, meta["length"])))
    plan = dict(cases=cases, corpus_sha256=sha256(CORPUS), tokenizer_sha256=sha256(vocab), pilot=pilot)
    plan["tokenizer_files"] = {p.name: sha256(p) for p in (vocab, config, model / "tokenization_qwen4.py")
                               if p.is_file()}
    (folder / "teacher_inputs.json").write_text(json.dumps(plan, indent=2))
    with (folder / "teacher_requests.jsonl").open("x") as stream:
        for case, (meta, prompt) in enumerate(samples):
            n = meta["length"]
            for name in cases[case]["order"]:
                arm = ARMS.index(name)
                switch(state, hook.SERVICE)
                state[11], state[13] = PATHS[arm], arm + 1
                state[14:18] = case.to_bytes(4, "little")
                reply = generate(a, n, output=STEPS, ids=prompt)
                hist = counts(state, 1)
                if hist != [10, 0, 0, 0] or state[9] != STEPS or reply["output_ids"] != meta["target_ids"]:
                    raise RuntimeError("Teacher forcing did not complete on the intended path")
                print(json.dumps(dict(case=case, arm=name, emitted=digest(reply["output_ids"]),
                                      layers=hist, fallback=state[1], steps=state[9])), file=stream, flush=True)
                switch(state, hook.BASE)
            print("Teacher", meta["split"], meta["prompt_id"], "OK", flush=True)
            if case == 3:
                summarize(folder, smoke_only=True)
    if pilot:
        summarize(folder)

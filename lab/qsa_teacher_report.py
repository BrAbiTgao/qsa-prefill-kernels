"""Validate aligned teacher traces before aggregating. No torch or GPU required."""
from collections import Counter
import json
import math
import random
from statistics import mean, median

from qsa_teacher import ARMS, history, order
from qsa_teacher_data import LENGTHS, STEPS, digest


def paired_upper(deltas, seed=42, draws=5000):
    """Descriptive one-sided bootstrap bound, resampling whole documents."""
    rng = random.Random(seed)
    n = len(deltas)
    values = [sum(rng.choices(deltas, k=n)) / n for _ in range(draws)]
    return sorted(values)[math.ceil(draws * .95) - 1]


def validate(folder, smoke_only):
    plan = json.loads((folder / "teacher_inputs.json").read_text())
    cases = plan["cases"]
    if plan.get("preview_only") or len(cases) != (68 if plan["pilot"] else 4):
        raise ValueError("Incomplete teacher input plan")
    if smoke_only:
        cases = cases[:4]
    if (len({m["input_ids_hash"] for m in cases}) != len(cases)
            or len({m["doc_id"] for m in cases}) * 2 != len(cases)):
        raise ValueError("Wrong document or prompt count")
    for i, meta in enumerate(cases):
        n = LENGTHS[i % 2]
        if (meta["length"] != n or meta["answer_offset"] != n
                or meta["prompt_id"] != f"{meta['doc_id']}:{n}"
                or meta["doc_id"] != cases[i ^ 1]["doc_id"]
                or meta["split"] != ("smoke" if i < 4 else "pilot")
                or meta["order"] != order(i // 2, n) or len(meta["target_ids"]) != STEPS):
            raise ValueError("Wrong teacher case or order")

    def read(stem):
        with (folder / f"teacher_{stem}.jsonl").open() as stream:
            return [json.loads(row) for row in stream]

    requests = read("requests")
    steps = read("steps")
    if len(requests) != 4 * len(cases) or len(steps) != STEPS * len(cases):
        raise ValueError("Missing or extra teacher requests or steps")
    mismatches = Counter()
    for i, r in enumerate(requests):
        case, slot = divmod(i, 4)
        if (r["case"] != case or r["arm"] != cases[case]["order"][slot]
                or r["steps"] != STEPS or r["emitted"] != digest(cases[case]["target_ids"])
                or r["layers"] != [10, 0, 0, 0] or r["fallback"]):
            raise ValueError("Unverified teacher response or path")
    for i, r in enumerate(steps):
        case, step = divmod(i, STEPS)
        meta = cases[case]
        if (r["case"] != case or r["step"] != step or r["target"] != meta["target_ids"][step]
                or r["position"] != meta["length"] + step - 1 or r["history"] != history(meta, step)
                or set(r["arms"]) != set(ARMS)):
            raise ValueError("Duplicate, missing or misaligned teacher step")
        for arm, s in r["arms"].items():
            lp, gap, kl, rms = (s[k] for k in ("target_logprob", "margin", "kl", "centered_rms"))
            if (not all(map(math.isfinite, (lp, gap, kl, rms))) or min(gap, kl, rms) < 0 or lp > 0
                    or s["top1"] == s["top2"] or (arm == "a1" and (kl != 0 or rms != 0))):
                raise ValueError("Invalid teacher score")
            if case < 4 and s["top1"] != r["target"]:
                if lp >= 0:
                    raise ValueError("Scored after forcing")
                mismatches[arm] += 1
    if any(not mismatches[a] for a in ARMS):
        raise ValueError("Smoke test did not distinguish natural and forced tokens")
    return cases, steps


def breakdown(rows, arm):
    if len(rows) != STEPS:
        raise ValueError("Incomplete document")
    deltas = []
    for r in rows:
        scores = r["arms"]
        reference = scores["a1"]["target_logprob"]
        if arm != "a2":
            reference = (reference + scores["a2"]["target_logprob"]) / 2
        deltas.append(reference - scores[arm]["target_logprob"])
    return dict(first=deltas[0], decode=mean(deltas[1:]), total=mean(deltas))


def summarize(folder, smoke_only=False):
    cases, steps = validate(folder, smoke_only)
    print("Teacher smoke passed: 4 prompts, 16 requests, 1024 scores. Not a quality estimate.", flush=True)
    if len(cases) == 4:
        return
    for n in LENGTHS:
        groups = [(m, steps[i * STEPS:(i + 1) * STEPS]) for i, m in enumerate(cases)
                  if m["length"] == n and m["split"] == "pilot"]
        print("Pilot", n, dict(Counter(m["domain"] for m, _ in groups)))
        for arm in ARMS[1:]:
            docs = [breakdown(rows, arm) for _, rows in groups]
            deltas = [d["total"] for d in docs]
            all_scores = [r["arms"] for _, rows in groups for r in rows]
            kl = sorted(s[arm]["kl"] for s in all_scores)
            flips = [s for s in all_scores if s["a1"]["top1"] != s[arm]["top1"]]
            worst = max(range(len(deltas)), key=deltas.__getitem__)
            print(arm, "delta NLL (first/decode/all)",
                  *(f"{mean(d[k] for d in docs):+.6f}" for k in ("first", "decode", "total")),
                  f"PPL ratio={math.exp(mean(deltas)):.5f} delta_NLL_upper95={paired_upper(deltas):+.6f}",
                  f"KL median/p95={median(kl):.6g}/{kl[math.ceil(.95*len(kl))-1]:.6g}",
                  f"flips={len(flips)}/{len(kl)} gap>=1={sum(s['a1']['margin'] >= 1 for s in flips)}",
                  "worst", groups[worst][0]["doc_id"], f"{deltas[worst]:+.6f}")
            if arm == "packed":
                for domain in sorted({m["domain"] for m, _ in groups}):
                    subset = [d for d, (m, _) in zip(deltas, groups) if m["domain"] == domain]
                    print(" ", domain, f"packed delta NLL={mean(subset):+.6f}", "documents", len(subset))

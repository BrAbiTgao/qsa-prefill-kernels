"""Run only via verda.sh in the pinned, offline, disposable SGLang container."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from itertools import permutations
import json
import mmap
import os
from pathlib import Path
import secrets
from statistics import median
import subprocess
import sys
import tempfile
import time
import urllib.request

import qsa_hybrid as hook
from qsa_probe import SOURCE_SHA
import serving
from sources import LOCK, ROOT, new_run, sha256

TAIL_ACTIONS = {name: code for code, name in hook.TAIL_PROBES.items()}
TAIL_ACTIONS["canonical"] = hook.CANONICAL
ALL_LAYER_PHASES = tuple(hook.TAIL_PROBES[action] for action in hook.ALL_LAYER_PROBES)
SERVICE_PHASES = ("e2e", "e2e-v2")


# fast_topk's public API does not guarantee order. The length <= 512 fast
# path in this specific CUDA implementation does; reject unexamined versions.
ORDER_SOURCES = {
    "srt/layers/attention/qsa/kernel.py": "b01ec6d172bf76022e9bd35c662e2551c434ad9f691304904b3e6912a3a295e9",
    "srt/layers/attention/qsa/qsa_indexer.py": "15452cc0842c3b06982d65e6fa2b2c0775de6578f5e1dfc95c24f97bf1aa026b",
    "srt/layers/attention/qsa/metadata.py": "7a6057e6519e0c22055792dc406f6926b188f94d6062d5d8dea10a27bdf92331",
    "kernels/ops/attention/fast_topk.py": "800e0a6a54827230dd7e70c5ea66879aee7988ca487dfae2ca6446cc0fa48bfa",
    "kernels/jit/csrc/elementwise/fast_topk.cuh": "2705cbabf2b942d328ff497acb2ae9b586c866d13322ac82c55b82bab4523765",
}


def install(phase):
    base = Path("/sgl-workspace/sglang/python/sglang/srt/layers/attention")
    if not Path("/.dockerenv").exists() or ROOT != Path("/lab"):
        raise RuntimeError("Use the disposable Docker lab only")
    if phase in ("paired", "replay", "coverage", "topk", *SERVICE_PHASES, "teacher", *TAIL_ACTIONS):
        for rel, expected in ORDER_SOURCES.items():
            if sha256(base.parents[2] / rel) != expected:
                raise RuntimeError(f"Unverified index order: {rel}")
    if (sha256(base / "qwen_sparse_attn_backend.py") !=
            "fabab57ebc6a905d262c91805fa03e0c13ff887b858d8f30c41a1f26f8e85a76"
            or sha256(base / "qsa/sparse_attn.py") != SOURCE_SHA):
        raise RuntimeError("Wrong SGLang image")
    patch = ROOT / "qsa_hook.patch"
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-i", str(patch)], cwd=base, check=True)
    hashes = {patch.name: sha256(patch)}
    if phase == "topk":
        indexer = ROOT / "qsa_topk.patch"
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-i", str(indexer)], cwd=base, check=True)
        hashes[indexer.name] = sha256(indexer)
    elif phase not in ("audit", "reuse"):
        if sha256(base.parent / "sampler.py") != "1cd6dfefb192ba6c7f17b9313b3ff8399b2fcbbaff400c37cfdcd0d6ff38f22b":
            raise RuntimeError("Unexpected sampler")
        tail = ROOT / "qsa_tail.patch"
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-i", str(tail)],
                       cwd=base.parent, check=True)
        hashes[tail.name] = sha256(tail)
    if phase == "teacher":
        teacher = ROOT / "qsa_teacher.patch"
        pipeline = base.parents[1] / "sampling/sampling_pipeline.py"
        hashes["sampling_pipeline.py.before"] = sha256(pipeline)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-i", str(teacher)],
                       cwd=base.parents[1], check=True)
        hashes[teacher.name] = sha256(teacher)
        hashes["sampling_pipeline.py.after"] = sha256(pipeline)
    return hashes


def post(a, endpoint, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/{endpoint}",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as response:
        return json.load(response)


def lookup_prompt(a, n, seed):
    def encode(text):
        return post(a, "tokenize", dict(prompt=text, add_special_tokens=False))["tokens"]

    target = ("Violet", "Copper", "Indigo", "Silver")[seed % 4]
    start = encode(f"Read the dispatch notes. The Aurora project's code word is {target}.\n")
    end = encode("\nQuestion: What is the code word for the Aurora project?\nAnswer: The code word is")
    body = encode("".join(f"Entry {i}: The team reviewed order {i + seed} for local delivery.\n"
                          for i in range(n // 10 + 1)))
    data = start + body[:n - len(start) - len(end)] + end
    if len(data) != n:
        raise ValueError("Insufficient prompt length")
    return data, target


def synthetic_ids(length, seed):
    return [1000 + (seed * 113 + j * 31) % 27000 for j in range(length)]


def generate(a, length, seed=42, output=4, logits=False, ids=None):
    if ids is None:
        ids = synthetic_ids(length, seed)
    payload = dict(input_ids=ids, sampling_params=dict(temperature=0, ignore_eos=True,
                                                      max_new_tokens=output))
    if logits:
        payload.update(return_logprob=True, logprob_start_len=-1, top_logprobs_num=5)
    result = post(a, "generate", payload)
    if result["meta_info"]["prompt_tokens"] != length or len(result["output_ids"]) != output:
        raise RuntimeError("Unexpected token counts")
    return result


def audit(a, state, folder, lengths=(4096, 16384, 2047, 2048, 2049, 2051)):
    state[0] = hook.AUDIT
    path = folder / "indices.jsonl"
    offset = 0
    for n in lengths:
        generate(a, n)
        rows = [json.loads(line) for line in path.read_text().splitlines()][offset:]
        offset += len(rows)
        checked = sum(r["checked"] for r in rows)
        bad = sum(r["mismatches"] for r in rows)
        print(f"audit n={n} layers={len(rows)} checked={checked} mismatches={bad}", flush=True)
        if (len(rows) != 10 or len({r["layer"] for r in rows}) != 10 or bad
                or any(r["lengths"] != [n] or r["checked"] != min(n, hook.PREFIX) for r in rows)):
            raise RuntimeError("Unverified causal prefix; do not switch attention")
    state[0] = hook.BASE


def switch(state, mode, rounded=False, case=0):
    # The client only switches modes after all responses for the last case finish.
    state[:] = bytes(hook.CONTROL_SIZE)
    state[2] = int(rounded)
    state[8] = case
    state[0] = mode


def counts(state, expected):
    hist = list(state[4:8])
    if state[1] or sum((i + 1) * x for i, x in enumerate(hist)) != expected * 10:
        raise RuntimeError(f"Path not exercised: fallback={state[1]}, layers by batch={hist}")
    return hist


def reuse(a, state, folder):
    for n in (4096, 16384):
        for case, seed in enumerate((42, 43, 0, 1)):
            ids = lookup_prompt(a, n, seed)[0] if case >= 2 else None
            switch(state, hook.REUSE, case=case)
            generate(a, n, seed, ids=ids)
            counts(state, 1)
            print(f"reuse n={n} case={case}", flush=True)
    switch(state, hook.BASE)
    rows = [json.loads(line) for line in (folder / "reuse.jsonl").read_text().splitlines()]
    if len(rows) != 320:
        raise ValueError("Incomplete reuse audit")


def topk(a, state, folder):
    for case, (n, seed) in enumerate(((4096, 42), (16384, 43), (16384, 2))):
        ids = lookup_prompt(a, n, seed)[0] if seed == 2 else None
        switch(state, hook.TOPK, case=case)
        generate(a, n, seed, 1, ids=ids)
        rows = [json.loads(line) for line in (folder / "topk.jsonl").read_text().splitlines()]
        for rep in range(4):
            chunks = [r for r in rows if r["case"] == case and r["rep"] == rep]
            offset = 0
            for chunk in chunks:
                if chunk["offset"] != offset:
                    raise ValueError("Missing or repeated score rows")
                offset += chunk["count"]
            if offset != n or sum(r["rows"] for r in chunks) != n - 2051:
                raise ValueError("Unexpected number of top-k rows")
        print("topk", case, n, seed, flush=True)
    switch(state, hook.BASE)


def tail_measurements(a, state, folder, phase):
    action = TAIL_ACTIONS[phase]
    for case, (n, seed) in enumerate(((4096, 42), (4096, 2), (16384, 43), (16384, 2))):
        if phase in ALL_LAYER_PHASES and n != 16384:
            continue
        ids = lookup_prompt(a, n, seed)[0] if seed == 2 else None
        switch(state, action, case=case)
        generate(a, n, seed, 1, ids=ids)
        counts(state, 1)
        print(phase, case, n, seed, flush=True)
    switch(state, hook.BASE)
    if phase in ("operator", "w64"):
        from report import show_operator
        show_operator(folder / f"{phase}.jsonl", real=True, w64=phase == "w64")
        return
    if phase in ALL_LAYER_PHASES:
        from report import show_adaptive, show_reload
        show = show_adaptive if phase == "adaptive" else show_reload
        show(folder / f"{phase}.jsonl", real=True)
        return
    rows = [json.loads(line) for line in (folder / f"{phase}.jsonl").read_text().splitlines()]
    widths = (2, 4, 8) if phase == "union" else (None,)
    expected = [(i, layer, g) for i in range(4) for layer in (3, 39) for g in widths]
    if sorted((r["case"], r["layer"], r.get("rows")) for r in rows) != expected:
        raise ValueError(f"Incomplete {phase} real-layer timings")
    if phase == "hier":
        from report import show_hier
        show_hier(folder / "hier.jsonl", real=True)


def replay(a, state, folder):
    cases = [(4096, 42, None), (16384, 43, None), (16384, 2, lookup_prompt(a, 16384, 2)[0])]
    arms = [(False, False), (False, True), (True, False), (True, True)]
    case = 0
    with (folder / "replay.jsonl").open("x") as f:
        for n, seed, ids in cases:
            for rep in range(4):
                switch(state, hook.CAPTURE)
                ref = generate(a, n, seed, 1, ids=ids)["output_ids"][0]
                counts(state, 1)
                if state[9] != 1:
                    raise ValueError("Missing reference logits")
                for frozen, paired in arms[rep:] + arms[:rep]:
                    switch(state, hook.REPLAY, case=case)
                    state[3], state[10] = int(not paired), int(frozen)
                    tested = generate(a, n, seed, 1, ids=ids)["output_ids"][0]
                    counts(state, 1)
                    if state[9] != 1:
                        raise ValueError("Missing replay logits")
                    print(json.dumps(dict(case=case, n=n, seed=seed, rep=rep, frozen=frozen,
                                          paired=paired, ref=ref, tested=tested)), file=f, flush=True)
                    case += 1
                print("replay", n, seed, rep, flush=True)
    switch(state, hook.BASE)


def shadow(a, state, folder, paired):
    switch(state, hook.SHADOW)
    for n in (2048, 2049, 2051, 4096, 16384):
        generate(a, n)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda seed: generate(a, 4096, seed), range(43, 47)))
    if paired:
        for n in (4096, 16384):
            for seed in range(4):
                generate(a, n, seed, ids=lookup_prompt(a, n, seed)[0])
    requests = 17 if paired else 9
    hist = counts(state, requests)
    rows = [json.loads(line) for line in (folder / "shadow.jsonl").read_text().splitlines()]
    if not all(r["tail_equal"] for r in rows) or sum(len(r["lengths"]) for r in rows) != requests * 10:
        raise RuntimeError("Incomplete shadow comparison")
    if paired:
        if not all(r["bitwise"] for r in rows):
            raise RuntimeError("Not bitwise equal")
        print("paired bitwise equal, layers by batch", hist, flush=True)
        return False
    metrics = {name: median(r[name]["rel_l2"] for r in rows) for name in ("default", "rounded")}
    print("shadow layers by batch", hist, "prefix median rel_l2", metrics, flush=True)
    return metrics["rounded"] < metrics["default"]


def coverage(a, state, folder):
    # Send one extra request because the first often starts prefill alone.
    def burst(lengths, seed):
        switch(state, hook.SHADOW)
        with ThreadPoolExecutor(len(lengths)) as pool:
            jobs = [pool.submit(generate, a, n, seed + i, 1) for i, n in enumerate(lengths)]
            for job in jobs:
                job.result()
        print("coverage", lengths, list(state[4:8]), "fallback", state[1], flush=True)

    requests = 0
    for i, size in enumerate((3, 5, 4, 3, 5, 4)):
        burst([4096] * size, 50 + i * 6)
        counts(state, size)
        requests += size
    for n in (2047, 2050, 4095):
        burst([n], 42)
        if state[1] != 10 or any(state[4:8]):
            raise ValueError("Unsupported length did not fall back")
        requests += 1
    for i in range(2):
        burst([4096, 2048, 4096, 2048], 100 + i * 4)
        requests += 4
    switch(state, hook.BASE)

    def read(name):
        return [json.loads(line) for line in (folder / name).read_text().splitlines()]

    active = read("shadow.jsonl")
    fallback = read("fallback.jsonl")
    if (sum(len(r["lengths"]) for r in active + fallback) != requests * 10
            or not all(r["bitwise"] and len(set(r["lengths"])) == 1 for r in active)):
        raise ValueError("Incomplete or invalid layer coverage")
    for size in (1, 2, 3, 4):
        layers = {r["layer"] for r in active if r["lengths"] == [4096] * size}
        print("actual batch", size, "distinct layers", len(layers), flush=True)
        if len(layers) != 10:
            raise ValueError(f"Scheduler did not cover batch {size} at all 10 layers")
    mixed = [r for r in fallback if len(set(r["lengths"])) > 1]
    print("mixed fallback calls", len(mixed), flush=True)
    if len({r["layer"] for r in mixed}) != 10:
        raise ValueError("No complete mixed batch fallback")


def fixed_service(a, state, folder, *, v2=False, w64=False):
    """Run every branch through the sampler, holding all ten selected sets fixed."""
    case = 100  # Disjoint from the free-running quality case IDs.
    with (folder / "fixed.jsonl").open("x") as f:
        for n in ((16384,) if v2 or w64 else (4096, 16384)):
            for seed in (42, 2):
                ids = lookup_prompt(a, n, seed)[0] if seed == 2 else None
                switch(state, hook.CAPTURE)
                ref = generate(a, n, seed, 1, ids=ids)["output_ids"][0]
                counts(state, 1)
                if state[9] != 1:
                    raise RuntimeError("No captured logits")
                for arm in service_order(0, v2=v2, w64=w64)[1:]:
                    switch(state, hook.REPLAY, case=case)
                    state[10], state[11] = 1, arm
                    token = generate(a, n, seed, 1, ids=ids)["output_ids"][0]
                    counts(state, 1)
                    if state[9] != 1:
                        raise RuntimeError("Missing replay sample")
                    print(json.dumps(dict(case=case, n=n, seed=seed, variant=hook.SERVICE_VARIANTS[arm],
                                          baseline=ref, tested=token)), file=f, flush=True)
                    case += 1
    switch(state, hook.BASE)
    print("Fixed-index checks complete", flush=True)


def quality(a, state, folder, rounded, *, e2e=False, v2=False, w64=False):
    cases = [] if e2e else [(n, 42, None, None) for n in (2047, 2048, 2049, 2051)]
    for n in ((16384,) if v2 or w64 else (4096, 16384)):
        cases.extend((n, seed, None, None) for seed in (42, 43))
        cases.extend((n, seed, *lookup_prompt(a, n, seed)) for seed in range(4))
    # Pair an A/A control with each A/B, reversing order across cases.
    pairs = [(n, seed, ids, target, ab) for i, (n, seed, ids, target) in enumerate(cases)
             for ab in ((True, False) if i % 2 else (False, True))]
    if e2e:
        pairs = [(*prompt, arm) for i, prompt in enumerate(cases)
                 for arm in service_order(i, v2=v2, w64=w64)]
    with (folder / "quality.jsonl").open("x") as f:
        for case, (n, seed, ids, target, candidate) in enumerate(pairs):
            steps = 16
            switch(state, hook.REFERENCE, case=case)
            ref = generate(a, n, seed, steps, logits=True, ids=ids)
            if state[9] != steps:
                raise ValueError(f"Expected {steps} reference logits, got {state[9]}")
            switch(state, hook.COMPARE, rounded, case)
            if e2e:
                state[11] = candidate
            state[3] = int(not candidate)
            val = generate(a, n, seed, steps, logits=True, ids=ids)
            if state[9] != steps:
                raise ValueError(f"Expected {steps} candidate logits, got {state[9]}")
            if candidate and n >= hook.PREFIX:
                counts(state, 1)
            elif candidate and state[1] != 10:
                raise ValueError("Short input did not fall back")
            x, y = ref["output_ids"], val["output_ids"]
            common = next((i for i in range(steps) if x[i] != y[i]), steps)
            row = dict(case=case, length=n, seed=seed, candidate=candidate, rounded=rounded,
                       steps=steps, common=common, fallback=state[1], baseline=x, tested=y)
            if e2e:
                row["variant"] = hook.SERVICE_VARIANTS[candidate]
            if target:
                row.update(target=target, base_text=ref["text"], test_text=val["text"])
            print(json.dumps(row), file=f, flush=True)
            print(f"greedy case={case} n={n} seed={seed} common={common}/{steps}", flush=True)
    switch(state, hook.BASE)


def service_order(rep, *, v2=False, w64=False):
    if v2:
        # Each slot and each ordered pair of adjacent arms occurs once per four rounds.
        order = ((0, 1, 3, 2), (2, 3, 1, 0), (1, 2, 0, 3), (3, 0, 2, 1))[rep % 4]
        return tuple(hook.SERVICE_VARIANTS.index(hook.V2_ARMS[i]) for i in order)
    # Adjacent rounds are reversals. Six rounds balance all three slots.
    orders = list(permutations(range(3)))
    order = orders[(0, 5, 3, 1, 4, 2)[rep % 6]]
    if w64:
        return tuple(hook.SERVICE_VARIANTS.index(hook.W64_ARMS[i]) for i in order)
    return order


def service_memory(a, state, folder, *, v2=False, w64=False):
    """Read PyTorch worker allocator peaks separately from latency measurements."""
    with (folder / "memory_cases.jsonl").open("x") as log:
        for n in ((16384,) if v2 or w64 else (4096, 16384)):
            arms = sorted(service_order(0, v2=v2, w64=w64))
            for arm in arms:
                switch(state, hook.SERVICE)
                state[11] = arm
                generate(a, n, output=1)
                counts(state, 1)
            for rep in range(3):
                for arm in service_order(rep if v2 else 2 * rep, v2=v2, w64=w64):
                    case = (0 if v2 or w64 or n == 4096 else 9) + rep * len(arms) + arms.index(arm)
                    # Reset at the sampler of a separate one-token warm request.
                    for stage in (hook.RESET_PEAK, hook.READ_PEAK, hook.LAYER_PEAK):
                        switch(state, hook.SERVICE, case=case)
                        state[11], state[12] = arm, stage
                        generate(a, 2047 if stage == hook.RESET_PEAK else n, output=1)
                        if stage == hook.RESET_PEAK:
                            if state[1] != 10 or any(state[4:8]):
                                raise RuntimeError("Unsupported shape did not fall back")
                        else:
                            counts(state, 1)
                        if stage != hook.LAYER_PEAK and state[9] != 1:
                            raise RuntimeError("Missing worker allocator sample")
                    print(json.dumps(dict(case=case, n=n, rep=rep, variant=hook.SERVICE_VARIANTS[arm])),
                          file=log, flush=True)
    switch(state, hook.BASE)
    print("Memory probes complete", flush=True)


def benchmark(a, state, folder, rounded, rounds, *, e2e=False, v2=False, w64=False):
    from sglang.benchmark.serving import cli_main

    cases = [(16384, 1, 5)] if v2 or w64 else [(4096, 1, 5), (16384, 1, 5), (4096, 4, 12)]
    variants = [("base", hook.ORIGINAL), ("hybrid", hook.HYBRID)]
    with (folder / "ab.jsonl").open("x") as f, tempfile.TemporaryDirectory() as tmp:
        for rep in range(rounds):
            for n, c, requests in (cases if rep % 2 == 0 else cases[::-1]):
                a.concurrency, a.requests = c, requests
                order = variants if rep % 2 == 0 else variants[::-1]
                if e2e:
                    order = [(hook.SERVICE_VARIANTS[i], hook.SERVICE)
                             for i in service_order(rep, v2=v2, w64=w64)]
                for name, mode in order:
                    switch(state, mode, rounded)
                    if e2e:
                        state[11] = hook.SERVICE_VARIANTS.index(name)
                    label = f"r{rep}-l{n}-c{c}-{name}"
                    target = Path(tmp) / (label + ".jsonl")
                    _, client = serving.commands(a, n, target)
                    # Reuse the official client process; keep raw server metadata private.
                    with (folder / (label + ".log")).open("x") as log:
                        previous = sys.argv
                        try:
                            sys.argv = client[2:]
                            with redirect_stdout(log), redirect_stderr(log):
                                cli_main()
                        finally:
                            sys.argv = previous
                    raw = json.loads(target.read_text())
                    row = serving.validate(raw, a, n)
                    row.update(round=rep, length=n, concurrency=c, variant=name,
                               rounded=rounded, layers=counts(state, requests + 3),
                               median_e2e_ms=raw["median_e2e_latency_ms"],
                               median_itl_ms=raw["median_itl_ms"])
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(label, round(row["median_ttft_ms"], 3), "ms", row["layers"], flush=True)
    switch(state, hook.BASE)


def stream_first(a, ids):
    """Client wall clock to the first generated token. Drain before switching arms."""
    payload = dict(input_ids=ids, stream=True,
                   sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=4))
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/generate",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    first = None
    last = {}
    start = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            last = json.loads(data)["meta_info"]
            if first is None and last["completion_tokens"]:
                first = dict(ttft_ms=(time.perf_counter_ns() - start) / 1e6,
                             first_tokens=last["completion_tokens"])
    if (not first or last.get("prompt_tokens") != len(ids)
            or last.get("completion_tokens") != 4 or last.get("cached_tokens", 0)):
        raise ValueError("Incomplete or cached prompt TTFT sample")
    return first


def prompt_ttft(a, state, folder, rounds):
    # Unlike the official random-ids client, use exactly the two operator prompts.
    prompts = {2: synthetic_ids(16384, 43), 3: lookup_prompt(a, 16384, 2)[0]}
    with (folder / "prompt_ttft.jsonl").open("x") as f:
        for rep in range(-1, rounds):
            for case in ((2, 3) if rep % 2 == 0 else (3, 2)):
                for arm in service_order(rep, w64=True):
                    switch(state, hook.SERVICE)
                    state[11] = arm
                    row = stream_first(a, prompts[case])
                    row.update(case=case, round=rep, variant=hook.SERVICE_VARIANTS[arm],
                               layers=counts(state, 1))
                    if rep >= 0:
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
    switch(state, hook.BASE)


def run(opts):
    v2 = opts.phase == "e2e-v2"
    w64 = opts.phase == "w64"
    only_16k = opts.phase in ALL_LAYER_PHASES or v2
    lengths = ["--lengths", "16384"] if only_16k else []
    a = serving.parse(["--model", opts.model, "--chunk", "16384", "--mem-fraction-static", "0.78", *lengths])
    if sha256(Path(a.model) / "config.json") != LOCK["model"]["config_sha256"]:
        raise ValueError("Unexpected model")
    digest = install(opts.phase)
    folder = new_run("qsa-" + opts.phase, dict(vars(a), **vars(opts), patches=digest))
    server, _ = serving.commands(a, a.lengths[0], "unused")
    if opts.phase in ("audit", "reuse", "topk", *SERVICE_PHASES, "teacher", *TAIL_ACTIONS):
        server.append("--disable-prefill-cuda-graph")
    if opts.phase == "teacher":
        # Keep one sampler call per returned token and inspect the actual decode input.
        server.extend(["--disable-decode-cuda-graph", "--disable-overlap-schedule"])
    with tempfile.NamedTemporaryFile() as f:
        f.truncate(hook.CONTROL_SIZE)
        env = dict(os.environ, PYTHONPATH=f"{ROOT}:" + os.environ.get("PYTHONPATH", ""),
                   QSA_LAB_PREFIX="paired" if opts.phase in ("paired", "replay", "coverage", *SERVICE_PHASES, "teacher", "w64") else "flash",
                   SGLANG_ADMIN_API_KEY=secrets.token_hex(32), HF_HUB_OFFLINE="1",
                   QSA_CONTROL=f.name, QSA_AUDIT=str(folder / "indices.jsonl"),
                   NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
        if opts.capture_union:
            env["QSA_UNION_CAPTURE"] = "1"
        with mmap.mmap(f.fileno(), hook.CONTROL_SIZE) as state, serving.serve(
                server, env, a.port, folder) as log:
            print("GDN:", serving.resolved_backend(log, a.backend), flush=True)
            if only_16k:
                audit(a, state, folder, lengths=(16384,))
            else:
                audit(a, state, folder)
            if opts.phase == "teacher":
                import qsa_teacher
                qsa_teacher.run(a, state, folder, opts.teacher_pilot, post=post, generate=generate,
                                switch=switch, counts=counts)
            if opts.phase in TAIL_ACTIONS:
                tail_measurements(a, state, folder, opts.phase)
            if opts.phase in SERVICE_PHASES or w64:
                fixed_service(a, state, folder, v2=v2, w64=w64)
                quality(a, state, folder, False, e2e=True, v2=v2, w64=w64)
                service_memory(a, state, folder, v2=v2, w64=w64)
                benchmark(a, state, folder, False, opts.rounds, e2e=True, v2=v2, w64=w64)
                if w64:
                    prompt_ttft(a, state, folder, opts.rounds)
                from report import show_service
                show_service(folder, opts.rounds, v2=v2, w64=w64)
            if opts.phase == "reuse":
                reuse(a, state, folder)
            if opts.phase == "replay":
                replay(a, state, folder)
            if opts.phase == "coverage":
                coverage(a, state, folder)
            if opts.phase == "topk":
                topk(a, state, folder)
            if opts.phase in ("verify", "bench", "paired"):
                rounded = shadow(a, state, folder, opts.phase == "paired")
                if opts.phase in ("verify", "paired"):
                    quality(a, state, folder, rounded)
                if opts.phase in ("bench", "paired"):
                    benchmark(a, state, folder, rounded, opts.rounds)
    (folder / "COMPLETE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--phase", choices=["audit", "verify", "bench", "reuse", "paired", "replay",
                                            "coverage", "topk", *TAIL_ACTIONS, *SERVICE_PHASES, "teacher"],
                        required=True)
    parser.add_argument("--rounds", default=6, type=int, choices=(2, 4, 6, 8, 12))
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--teacher-pilot", action="store_true",
                        help="Run 32 pilot documents after the two-document teacher smoke test passes")
    parser.add_argument("--capture-union", action="store_true",
                        help="Save the last 16K layer (all ten for W64) privately for offline replay")
    opts = parser.parse_args()
    if opts.phase == "w64" and opts.rounds not in (6, 12):
        parser.error("w64 requires --rounds 6 or 12 for balanced orders")
    if opts.phase != "w64" and opts.rounds == 12:
        parser.error("12 rounds are reserved for the W64 three-way comparison")
    if opts.phase == "e2e-v2" and opts.rounds % 4:
        parser.error("e2e-v2 requires --rounds 4 or 8 for balanced orders")
    if opts.teacher_pilot and opts.phase != "teacher":
        parser.error("--teacher-pilot requires --phase teacher")
    if opts.capture_union and opts.phase not in hook.TAIL_PROBES.values():
        parser.error("--capture-union requires a union probe phase")
    run(opts)

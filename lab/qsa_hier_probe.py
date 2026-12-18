"""Compare packed G4 with the G4 2+2 schedule. Only called by the lab probe."""
from copy import copy
from functools import partial
from statistics import median

import torch

import qsa_hybrid as hook
from qsa_hier import HierarchicalTail
from qsa_union import UnionTail
from qsa_union_probe import time_rotations


def work(sizes, pairs, columns):
    """Per KV head. A private step computes two 16 x columns score tiles."""
    width = columns // 4
    full = private = middle = 0
    for size, pair in zip(sizes, pairs, strict=True):
        if not 0 <= 2 * pair <= size:
            raise ValueError("Invalid private pair count")
        rounds = pair // width
        full += (size + 7) // 8
        private += rounds
        middle += (size - 2 * rounds * width + 7) // 8
    if middle * 32 + private * 2 * columns != full * 32:
        raise ValueError("KV slot count changed")
    return dict(g4_steps=full, private_steps=private, middle_steps=middle,
                saved_fraction=private * columns / (full * 32))


def check_layout(base, hier):
    """Check every packed (block, membership) and both private spans, outside timing."""
    if not torch.equal(base.sizes, hier.sizes) or hier.bitmap.any():
        raise RuntimeError("Union size or bitmap mismatch")
    slot = torch.arange(base.capacity, device=base.q.device)[None, :]
    valid = slot < base.sizes[:, None]
    ids = hier.ids.int() & 0xffff
    expected = torch.where(valid, base.ids.int() & 0xffff, 65536)
    if not torch.equal(torch.where(valid, ids, 65536).sort(dim=1).values, expected):
        raise RuntimeError("Lost or duplicated a block or changed its membership")
    left = ((ids & 12) == 0) & valid
    right = ((ids & 3) == 0) & valid
    pairs = torch.minimum(left.sum(1), right.sum(1))
    if (not torch.equal(pairs, hier.pairs.long())
            or not torch.equal(left, slot < left.sum(1, keepdim=True))
            or not torch.equal(right, valid & (slot >= base.sizes[:, None] - right.sum(1, keepdim=True)))):
        raise RuntimeError("Unexpected private block layout")


def _reload_arms(g4, hier, zero):
    aligned = dict(private_first=False, full_blocks=True)
    attention = {
        "g4": g4.attend,
        "reorder": partial(hier.attend, columns=None),
        "s16_zero": partial(zero.attend, private_first=False),
        "reload_zero": partial(zero.attend, private_first=False, reload_q=True),
        "s16": partial(hier.attend, private_first=False),
        "reload": partial(hier.attend, private_first=False, reload_q=True),
        "g4_aligned": partial(g4.attend, full_blocks=True),
        "aligned_zero": partial(zero.attend, **aligned, reload_q=True),
        "aligned_only": partial(hier.attend, **aligned),
        "aligned": partial(hier.attend, **aligned, reload_q=True),
    }
    full = {"g4": g4.run, "s16": partial(hier.run, private_first=False),
            "reload": partial(hier.run, private_first=False, reload_q=True),
            "g4_aligned": partial(g4.run, full_blocks=True),
            "aligned_only": partial(hier.run, **aligned),
            "aligned": partial(hier.run, **aligned, reload_q=True)}
    references = {"s16_zero": "reorder", "reload_zero": "reorder", "reload": "s16",
                  "g4_aligned": "g4", "aligned_zero": "reorder", "aligned_only": "s16",
                  "aligned": "s16"}
    return attention, full, references


def _v2_arms(g4, hier, zero):
    v1 = dict(private_first=False, reload_q=True, full_blocks=True)
    v2 = dict(v1, remat_q_addr=True)
    # g4_same runs the G4+ kernel over the exact same IDs as both zero arms.
    attention = {
        "g4_aligned": partial(g4.attend, full_blocks=True),
        "g4_same": partial(hier.attend, columns=None, full_blocks=True),
        "v1_zero": partial(zero.attend, **v1),
        "v2_zero": partial(zero.attend, **v2),
        "v1": partial(hier.attend, **v1),
        "v2": partial(hier.attend, **v2),
    }
    full = {"g4_aligned": partial(g4.run, full_blocks=True),
            "v1": partial(hier.run, **v1), "v2": partial(hier.run, **v2)}
    references = {"v1_zero": "g4_same", "v2_zero": "g4_same", "v2": "v1"}
    return attention, full, references


def compare_reload(ref, layer, case, q, k, v, out, indices, scale, sample, target, base_err, profile,
                   *, v2=False):
    """Isolate the shared phase with a zero-pair buffer, not a different kernel."""
    args = q, k, v, out, indices, scale
    g4 = UnionTail(*args, 4, packed=True)
    hier = HierarchicalTail(*args, fused_scan=True)
    g4.build()
    hier.build()
    check_layout(g4, hier)
    # Share IDs and sizes, but never rebuild zero: that would overwrite its pairs.
    zero = copy(hier)
    zero.pairs = torch.zeros_like(hier.pairs)
    arms = _v2_arms if v2 else _reload_arms
    attention, full, references = arms(g4, hier, zero)
    checks, controls = {}, {}
    for name, attend in attention.items():
        out.fill_(float("nan"))
        kernel = attend()
        error = hook.distance(target, out[sample])
        if not torch.isfinite(out).all() or error["max_abs"] > max(0.002, 2 * base_err["max_abs"]):
            raise RuntimeError(f"{name} failed: {error}, reference {base_err}")
        if name in references.values():
            controls[name] = out.clone()
        bitwise = name in references
        if bitwise and not torch.equal(out.view(torch.int16), controls[references[name]].view(torch.int16)):
            raise RuntimeError(f"{name} changed output at the same traversal order")
        if v2 and name in full:
            expected = out.clone()
            out.fill_(float("nan"))
            full[name]()
            if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
                raise RuntimeError(f"{name} changed output after rebuilding the table")
            del expected
        checks[name] = dict(fp32=error, vs_row=hook.distance(ref, out),
                            bitwise=True if bitwise else None, registers=kernel.n_regs,
                            spills=kernel.n_spills, shared_bytes=kernel.metadata.shared)
    del controls
    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for attend in attention.values():
                attend()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    stats = work(hier.sizes.tolist(), hier.pairs.tolist(), 16)
    ms = dict(full=time_rotations(full, repeats=36),
              attention=time_rotations(attention, repeats=36 if v2 else 40))
    if g4.bitmap.any() or zero.pairs.any():
        raise RuntimeError("Dirty bitmap or nonzero private control")
    check_layout(g4, hier)
    medians = {stage: {name: median(times) for name, times in arms.items()}
               for stage, arms in ms.items()}
    kind = "v2" if v2 else "reload"
    hook.record(f"{kind}.jsonl", case=case, layer=layer, n=len(k), samples=(sample + hook.PREFIX).tolist(),
                base_fp32=base_err, checks=checks, work=stats, ms=ms, medians=medians)
    print(kind, case, layer, medians, flush=True)


def compare(ref, layer, case, q, k, v, out, indices, scale, sample, target, base_err, profile,
            sweep=False):
    """Q, reference, indices and output are already sliced to the sparse tail."""
    args = (q, k, v, out, indices, scale)
    g4 = UnionTail(*args, 4, packed=True)
    g8 = UnionTail(*args, 8, packed=True)
    hier = HierarchicalTail(*args)
    plans = dict(g4=g4, g8=g8, hier=hier)
    variants = {
        "g4": (g4, {}), "g8": (g8, {}),
        "reorder": (hier, dict(columns=None)),
        "p16": (hier, dict(columns=16)),
        "s16": (hier, dict(columns=16, private_first=False)),
        "p32": (hier, dict(columns=32)),
    }
    if not profile:
        plans["fused"] = HierarchicalTail(*args, fused_scan=True)
        for name in ("p16", "s16"):
            variants[name + "_fused"] = (plans["fused"], variants[name][1])
    if sweep:
        # Replay only: change one resource parameter at a time for each stage order.
        for name in ("p16", "s16"):
            for suffix, config in (("w4", dict(warps=4)), ("st1", dict(stages=1)),
                                   ("st3", dict(stages=3))):
                variants[name + "_" + suffix] = (hier, variants[name][1] | config)
    full, attention, checks = {}, {}, {}
    for name, (plan, options) in variants.items():
        full[name] = partial(plan.run, **options)
        attention[name] = partial(plan.attend, **options)
        out.fill_(float("nan"))
        kernel = full[name]()
        error = hook.distance(target, out[sample])
        if (not torch.isfinite(out).all() or plan.bitmap.any()
                or error["max_abs"] > max(0.002, 2 * base_err["max_abs"])):
            raise RuntimeError(f"{name} failed: {error}, row vs FP32 {base_err}")
        if isinstance(plan, HierarchicalTail):
            check_layout(g4, plan)
            if plan is not hier:
                live = torch.arange(plan.capacity, device=q.device)[None, :] < plan.sizes[:, None]
                if not torch.equal(plan.ids[live], hier.ids[live]):
                    raise RuntimeError("Fused scan changed the packed order")
        if name == "g4":
            baseline = out.clone()
        checks[name] = dict(fp32=error, vs_row=hook.distance(ref, out),
                            vs_g4=hook.distance(baseline, out), registers=kernel.n_regs,
                            spills=kernel.n_spills, shared_bytes=kernel.metadata.shared)
    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            full["g4"]()
            full["p16"]()
            for name in ("reorder", "s16", "p32"):
                attention[name]()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    sizes, pairs = g4.sizes.tolist(), hier.pairs.tolist()
    stats = {str(c): work(sizes, pairs, c) for c in (16, 32)}
    valid = int((indices >= 0).sum())
    useful = valid / (4 * 32 * stats["16"]["g4_steps"])
    # Separate rotations: do not add stage medians to estimate full latency.
    repeats = 42 if sweep else 32
    ms = dict(full=time_rotations(full, repeats), attention=time_rotations(attention, repeats),
              build=time_rotations({key: p.build for key, p in plans.items()}, 40 if sweep else 32))
    if any(p.bitmap.any() for p in plans.values()):
        raise RuntimeError("Dirty bitmap after timing")
    medians = {stage: {key: median(vals) for key, vals in data.items()} for stage, data in ms.items()}
    hook.record("hier.jsonl", case=case, layer=layer, n=len(k), base_fp32=base_err, checks=checks,
                work=stats, useful=useful, blocks=sizes, pairs=pairs,
                workspace_bytes={key: p.workspace_bytes for key, p in plans.items()},
                ms=ms, medians=medians)
    times = medians["full"]
    print("hier", case, layer, len(k), f"p16 cells saved={stats['16']['saved_fraction']:.1%}",
          f"p16 vs G4 time={times['p16']/times['g4']-1:+.2%}", "full ms", times, flush=True)

"""Whole-tail timings and segment-equivalence checks for the 16K schedule."""

from statistics import median

import torch

import qsa_hybrid as hook
from qsa_adaptive import AdaptiveTail, PRIMARY, REPEATS, SCHEDULES, UNIFORM
from qsa_hier_probe import check_layout
from qsa_union_probe import time_rotations


def work(plan):
    """Logical padded slots and score cells per KV head, ignoring head replication."""
    slots = cells = 0
    for kind, part, _ in plan.parts:
        steps = sum((size + 7) // 8 for size in part.sizes.tolist())
        slots += 32 * steps
        cells += part.rows * 32 * steps
        if kind == "s16_fused":
            # Two 2x16 tiles instead of one 4x32, for each complete private round.
            cells -= 64 * sum(pair // 4 for pair in part.pairs.tolist())
    return dict(kv_slots=slots, score_cells=cells)


def check_segment(part, whole, result):
    """Compare packed tables and every output bit with the unsplit schedule."""
    start = part.first - whole.first
    if start % part.rows or part.total % part.rows or part.rows != whole.rows:
        raise RuntimeError("Unaligned adaptive tile boundary")
    rows = slice(start, start + part.total)
    tiles = slice(start // part.rows, (start + part.total) // part.rows)
    if not torch.equal(part.out.view(torch.int16), result[rows].view(torch.int16)):
        raise RuntimeError(f"Split changed output at segment {part.first}:{part.length}")
    if not torch.equal(part.sizes, whole.sizes[tiles]):
        raise RuntimeError("Split changed union sizes")
    if hasattr(part, "pairs") and not torch.equal(part.pairs, whole.pairs[tiles]):
        raise RuntimeError("Split changed private pair counts")
    # The early table can have a smaller capacity (and row stride) than the full one.
    live = torch.arange(part.capacity, device=part.q.device)[None, :] < part.sizes[:, None]
    if not torch.equal(part.ids[live], whole.ids[tiles, :part.capacity][live]):
        raise RuntimeError("Split changed block IDs, membership or ordering")


def compare(ref, layer, case, q, k, v, out, indices, scale, sample, target, base_err, profile):
    args = (q, k, v, out, indices, scale)
    plans, outputs, checks = {}, {}, {}
    names = (*UNIFORM, PRIMARY) if profile else SCHEDULES
    for name in names:
        plan = plans[name] = AdaptiveTail(*args, schedule=name)
        out.fill_(float("nan"))
        plan.run()
        plan.check_reset()
        error = hook.distance(target, out[sample])
        if not torch.isfinite(out).all() or error["max_abs"] > max(0.002, 2 * base_err["max_abs"]):
            raise RuntimeError(f"{name} failed: {error}, row vs FP32 {base_err}")
        if name in UNIFORM:
            outputs[name] = out.clone()
            if name == "s16_fused":
                check_layout(plans["g4"].parts[0][1], plan.parts[0][1])
        else:
            for kind, part, _ in plan.parts:
                check_segment(part, plans[kind].parts[0][1], outputs[kind])
        checks[name] = dict(fp32=error, vs_row=hook.distance(ref, out),
                            split_bitwise=True if name not in UNIFORM else None)
    del outputs
    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for name in ("g4", "s16_fused", PRIMARY):
                plans[name].run()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    # One event pair encloses all 3 or 6 launches. Component rotations are
    # diagnostic only; each plan owns its tables throughout these measurements.
    ms = {}
    for stage, method in (("full", "run"), ("attention", "attend"), ("build", "build")):
        ms[stage] = time_rotations({n: getattr(p, method) for n, p in plans.items()}, repeats=REPEATS)
        for plan in plans.values():
            plan.check_reset()
    medians = {stage: {name: median(times) for name, times in arms.items()}
               for stage, arms in ms.items()}
    hook.record("adaptive.jsonl", case=case, layer=layer, n=len(k), base_fp32=base_err,
                samples=(sample + hook.PREFIX).tolist(), checks=checks, ms=ms, medians=medians,
                work={name: work(plan) for name, plan in plans.items()},
                workspace_bytes={name: plan.workspace_bytes for name, plan in plans.items()})
    print("adaptive", case, layer, "full ms", medians["full"], flush=True)

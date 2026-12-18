"""Benchmark online regrouping vs V2 from a saved 16K input, without a model."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import triton

from qsa_hier import HierarchicalTail
from qsa_hybrid import PREFIX, distance
from qsa_pageweaver import counts, layout, regroup, row_masks
from qsa_regroup import RegroupTail, V2
from qsa_service import forward
from qsa_union_probe import fp32_reference, time_rotations


def inputs(path):
    if path is None:
        from qsa_probe import make_indices

        torch.manual_seed(42)
        q, k, v = (torch.randn(16384, h, 256, dtype=torch.bfloat16, device="cuda")
                   for h in (16, 2, 2))
        indices = make_indices(torch, 1, 16384, "cuda")
        cols = torch.arange(2051, device=q.device)
        indices[:PREFIX] = torch.where(cols <= cols[:PREFIX, None], cols, -1)
        return q, k, v, indices

    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        if f.get_tensor("cu").tolist() != [0, 16384]:
            raise ValueError("Expected one fresh 16K request")
        return tuple(f.get_tensor(key).cuda() for key in ("q", "k", "v", "indices"))


def check_table(plan, masks, order):
    widths, pairs, _ = layout(masks, order)
    if plan.sizes.tolist() != widths or plan.pairs.tolist() != pairs:
        raise RuntimeError("G4 union width or private count differs from CPU")
    # Independent dense membership check, including the three partial tails.
    ids = plan.ids.int() & 0xffff
    live = torch.arange(plan.capacity, device=ids.device) < plan.sizes[:, None]
    row = torch.tensor(order, device=ids.device)
    membership = torch.zeros((plan.total, 4097), device=ids.device, dtype=torch.uint8)
    tok = plan.indices[:, ::4]
    membership.scatter_(1, torch.where(tok >= 0, tok // 4, 4096).long(), 1)
    expected = membership[row].view(-1, 4, 4097)
    packed = sum(expected[:, j] << j for j in range(4))
    actual = torch.zeros_like(packed)
    actual.scatter_(1, torch.where(live, ids >> 4, 4096).long(), (ids & 15).byte())
    if not torch.equal(packed[:, :-1], actual[:, :-1]):
        raise RuntimeError("Wrong per-row membership")
    step = torch.arange(plan.capacity, device=ids.device)
    left, right = live & ((ids & 12) == 0), live & ((ids & 3) == 0)
    if (not torch.equal(left, step < left.sum(1, keepdim=True)) or
            not torch.equal(right, live & (step >= plan.sizes[:, None] - right.sum(1, keepdim=True)))):
        raise RuntimeError("Wrong private spans")
    return counts(widths, pairs)


@torch.inference_mode()
def measure(path, repeats):
    q, k, v, indices = inputs(path)
    masks = row_masks(indices.cpu())
    cu = torch.tensor([0, len(q)], dtype=torch.int64, device=q.device)
    operator = {name: partial(forward, q, k, v, len(q), indices, cu, 0.0625, variant=name)
                for name in ("v2", "w64", "w128")}
    q, indices = q[PREFIX:], indices[PREFIX:]
    out = torch.empty_like(q)
    args = q, k, v, out, indices, 0.0625
    base = HierarchicalTail(*args, fused_scan=True)
    plans = {f"w{w}": RegroupTail(*args, window=w) for w in (64, 128)}
    attention = dict(v2=partial(base.attend, **V2))
    full = dict(v2=partial(base.run, **V2))
    fixed = dict(full)
    build = dict(v2=base.build)
    search = {}

    # No CPU orders, validations, allocation or model work in the timers.
    original = list(range(len(q)))
    sample = torch.arange(32, device=q.device)
    sample = sample * (len(q) // 32) + sample % 4
    sample[-1] = len(q) - 1
    target = fp32_reference(q[sample], k, v, indices[sample], 0.0625)
    out.fill_(float("nan"))
    full["v2"]()
    ref = out.clone()
    if not torch.isfinite(ref).all() or not torch.isfinite(target).all():
        raise RuntimeError("Invalid V2 or FP32 reference")
    baseline = distance(target, ref[sample])
    whole = operator["v2"]()
    if (whole is None or not torch.isfinite(whole).all()
            or not torch.equal(whole[PREFIX:].view(torch.int16), ref.view(torch.int16))):
        raise RuntimeError("V2 operator fallback or mismatch")
    checks = dict(v2=dict(work=check_table(base, masks, original), fp32=baseline))
    for name, plan in plans.items():
        plan.order.copy_(torch.arange(plan.total, device=q.device))
        out.fill_(float("nan"))
        plan.run(fixed=True)
        if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
            raise RuntimeError(f"{name} identity permutation changed V2")

        cpu = regroup(masks, plan.window, 4)
        plan.mark()
        kernel = plan.search()
        if plan.order.tolist() != cpu:
            raise RuntimeError(f"{name} GPU order differs from CPU")
        plan.pack()
        work = check_table(plan, masks, cpu)
        out.fill_(float("nan"))
        attn = plan.attend()
        error = distance(target, out[sample])
        if (not torch.isfinite(out).all()
                or error["max_abs"] > max(.002, 2 * baseline["max_abs"])):
            raise RuntimeError(f"{name} vs FP32 {error}, V2 {baseline}")
        expected = out.clone()
        out.fill_(float("nan"))
        plan.run()
        if plan.order.tolist() != cpu or not torch.equal(expected.view(torch.int16), out.view(torch.int16)):
            raise RuntimeError(f"{name} non-repeatable online rebuild")
        result = operator[name]()
        if (result is None
                or not torch.equal(result[:PREFIX].view(torch.int16), whole[:PREFIX].view(torch.int16))
                or not torch.equal(result[PREFIX:].view(torch.int16), expected.view(torch.int16))):
            raise RuntimeError(f"{name} operator fallback or mismatch")
        del result
        checks[name] = dict(work=work, fp32=error, vs_v2=distance(ref, out),
                            search_registers=kernel.n_regs, search_spills=kernel.n_spills,
                            attention_registers=attn.n_regs, attention_spills=attn.n_spills)
        attention[name] = plan.attend
        full[name] = plan.run
        fixed[name] = partial(plan.run, fixed=True)
        build[name] = plan.build
        search[name] = plan.search

    # Fixed still builds the row bitmap and packs it, skipping only greedy search.
    # Keep the end-to-end rotation separate from each diagnostic timing.
    paths = dict(full=full, operator=operator, fixed=fixed, attention=attention, build=build, search=search)
    ms = {stage: time_rotations(arms, repeats) for stage, arms in paths.items()}
    medians = {stage: {arm: median(times) for arm, times in values.items()}
               for stage, values in ms.items()}
    totals = medians["full"]
    saved = {name: 100 * (1 - totals[name] / totals["v2"]) for name in plans}
    ops = medians["operator"]
    op_saved = {name: 100 * (1 - ops[name] / ops["v2"]) for name in plans}
    return dict(case=path.stem if path else "synthetic-independent",
                run=path.parent.parent.name if path else "synthetic",
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                repeats=repeats, checks=checks, medians=medians, full_saved_pct=saved,
                operator_saved_pct=op_saved, ms=ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="*")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--repeats", type=int, default=36)
    args = parser.parse_args()
    if bool(args.captures) == args.synthetic or args.repeats < 6 or args.repeats % 6:
        parser.error("Choose captures or --synthetic and a positive multiple of six repeats")
    for path in args.captures or [None]:
        print(json.dumps(measure(path, args.repeats), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Paired attention and operator microbenchmarks on the same SGLang layer inputs."""

from functools import partial
import os
from pathlib import Path
from statistics import median

import torch

import qsa_hybrid as hook
from qsa_union import UnionTail


def fp32_reference(q, k, v, indices, scale):
    """Independent token gather, no quartet or union assumptions. Small samples only."""
    pos = indices.clamp_min(0)
    query = q.float().view(len(q), 2, 8, 256)
    scores = torch.einsum("rghd,rkgd->rghk", query, k[pos].float()) * scale
    scores.masked_fill_(indices[:, None, None, :] < 0, -torch.inf)
    answer = torch.einsum("rghk,rkgd->rghd", scores.softmax(-1), v[pos].float())
    return answer.reshape_as(q)


def time_rotations(arms, repeats=30):
    names = list(arms)
    if repeats % len(names):
        raise ValueError("Use complete rotations")
    events = {name: [] for name in names}
    for step in range(-2 * len(names), repeats):
        offset = step % len(names)
        for name in names[offset:] + names[:offset]:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            arms[name]()
            end.record()
            if step >= 0:
                events[name].append((begin, end))
    torch.cuda.synchronize()
    return {key: [a.elapsed_time(b) for a, b in pairs] for key, pairs in events.items()}


def profile_launches(original, control, packed):
    """Exactly nine launches, after warm-up and checks. Never time under NCU."""
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        original()
        control.run()
        packed.run()
        control.attend(wide=True)
        packed.attend(wide=True)
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


def compare_operator(ref, layer, case, args, out, original, sample, target, base_err, profile, *, w64=False):
    """Compare both the common sparse region and the real prefill entry points."""
    from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton
    from qsa_hier import HierarchicalTail
    from qsa_service import forward

    q, k, v, n, indices, cu, scale = args
    tail = slice(hook.PREFIX, n)
    inputs = (q[tail], k, v, out[tail], indices[tail], scale)
    v2 = HierarchicalTail(*inputs, fused_scan=True)
    v2.build()
    attend_v2 = partial(v2.attend, private_first=False, reload_q=True, full_blocks=True,
                        remat_q_addr=True)
    if w64:
        from qsa_regroup import RegroupTail
        plan = RegroupTail(*inputs, window=64)
        plan.build()
        attention = dict(base=original, v2=attend_v2, w64=plan.attend)
    else:
        g4 = UnionTail(*inputs, 4, packed=True)
        g4.build()
        attention = dict(base=original, packed=g4.attend, g4_aligned=partial(g4.attend, full_blocks=True),
                         v2=attend_v2)

    def call(name):
        if name == "base":
            return sparse_gqa_fwd_interface_triton(*args)
        result = forward(*args, variant=name)
        if result is None:
            raise RuntimeError(f"Unexpected service fallback: {name}")
        return result

    # Keep allocations, synchronized guards, table build and both regions inside call().
    operator = {name: partial(call, name) for name in attention}
    checks = {}
    for name in operator:
        out[tail].fill_(float("nan"))
        attention[name]()
        result = operator[name]()
        if (not torch.isfinite(result).all()
                or not torch.equal(result[:hook.PREFIX].view(torch.int16), ref[:hook.PREFIX].view(torch.int16))
                or not torch.equal(result[tail].view(torch.int16), out[tail].view(torch.int16))):
            raise RuntimeError(f"Service/prefix or prebuilt tail mismatch: {name}")
        error = hook.distance(target, result[sample])
        if error["max_abs"] > max(0.002, 2 * base_err["max_abs"]):
            raise RuntimeError(f"FP32 sample mismatch: {name} {error} vs {base_err}")
        checks[name] = dict(fp32=error, vs_row=hook.distance(ref[tail], result[tail]),
                            prefix_bitwise=True, tail_bitwise=True)
        del result
    paths = dict(attention=attention, operator=operator)
    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for arms in paths.values():
                for launch in arms.values():
                    launch()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    if w64:
        paths["search"] = {"w64": plan.search}
    ms = {stage: time_rotations(arms, repeats=36) for stage, arms in paths.items()}
    if w64:
        from qsa_pageweaver import regroup, row_masks
        from qsa_regroup_probe import check_table
        masks = row_masks(indices.cpu())
        order = regroup(masks, 64, 4)
        if plan.order.tolist() != order:
            raise RuntimeError("W64 GPU order differs from CPU")
        checks["v2"]["work"] = check_table(v2, masks, list(range(v2.total)))
        checks["w64"]["work"] = check_table(plan, masks, order)
    medians = {stage: {arm: median(times) for arm, times in values.items()}
               for stage, values in ms.items()}
    hook.record("w64.jsonl" if w64 else "operator.jsonl", case=case, layer=layer, n=n,
                ms=ms, medians=medians, checks=checks)
    print(case, layer, medians, flush=True)
    capture(layer, case, q, k, v, n, indices, cu, all_layers=w64)


def measure(ref, layer, case, q, k, v, n, indices, cu, scale, *, profile_rows=None, sweep=False,
            kind="union"):
    if kind not in hook.TAIL_PROBES.values():
        raise ValueError(f"Unknown union probe: {kind}")
    adaptive = kind == "adaptive"
    if kind in ("adaptive", "reload", "v2", "operator", "w64") and (n != 16384 or sweep or profile_rows not in (None, 4)):
        raise ValueError(f"{kind} probe requires one 16K input without hierarchical sweep")
    if len(cu) != 2 or n not in (4096, 16384):
        raise ValueError("Union probe expects a single fresh 4K/16K sequence")
    tail = slice(hook.PREFIX, n)
    out = torch.empty_like(q)

    def original():
        hook.original_tail(q, k, v, out, n, indices, cu, scale)

    original()
    if not torch.equal(out[tail].view(torch.int16), ref[tail].view(torch.int16)):
        raise RuntimeError("Offset baseline differs from SGLang")
    bins = torch.arange(16, device=q.device)
    sample = hook.PREFIX + bins * ((n - hook.PREFIX) // 16) + bins % 4
    sample[-1] = n - 1
    if adaptive:
        from qsa_adaptive import SPLITS
        offsets = torch.arange(-8, 8, device=q.device)
        sample = torch.cat([sample, *(offsets + split for split in SPLITS)]).unique()
    target = fp32_reference(q[sample], k, v, indices[sample], scale)
    base_err = hook.distance(target, ref[sample])
    if not torch.isfinite(target).all() or not torch.isfinite(ref[tail]).all():
        raise RuntimeError("Non-finite reference")
    if kind in ("operator", "w64"):
        return compare_operator(ref, layer, case, (q, k, v, n, indices, cu, scale), out, original,
                                sample, target, base_err, profile_rows is not None, w64=kind == "w64")
    if kind != "union":
        tail_args = (ref[tail], layer, case, q[tail], k, v, out[tail], indices[tail], scale,
                     sample - hook.PREFIX, target, base_err, profile_rows is not None)
        if adaptive:
            from qsa_adaptive_probe import compare
            compare(*tail_args)
        elif kind in ("reload", "v2"):
            from qsa_hier_probe import compare_reload
            compare_reload(*tail_args, v2=kind == "v2")
        else:
            from qsa_hier_probe import compare
            compare(*tail_args, sweep=sweep)
        if not profile_rows:
            capture(layer, case, q, k, v, n, indices, cu)
        return
    if sweep:
        # Change only the KV step, not the grouping, workspace or warp assignment.
        paths, checks = {"row": original}, {}
        for rows in (4, 8):
            plan = UnionTail(q[tail], k, v, out[tail], indices[tail], scale, rows, packed=True)
            for columns in (16, 32, 64):
                name = f"g{rows}_n{columns}"
                paths[name] = partial(plan.run, columns=columns)
                out[tail].fill_(float("nan"))
                kernel = paths[name]()
                error = hook.distance(target, out[sample])
                if (not torch.isfinite(out[tail]).all() or plan.bitmap.any()
                        or error["max_abs"] > max(2e-3, 2 * base_err["max_abs"])):
                    raise RuntimeError(f"{name} failed: {error}, reference {base_err}")
                checks[name] = dict(fp32=error, vs_row=hook.distance(ref[tail], out[tail]),
                                    registers=kernel.n_regs, spills=kernel.n_spills,
                                    shared_bytes=kernel.metadata.shared)
        ms = time_rotations(paths, repeats=35)
        medians = {name: median(vals) for name, vals in ms.items()}
        hook.record("columns.jsonl", case=case, layer=layer, n=n, checks=checks,
                    base_fp32=base_err, ms=ms, medians=medians)
        print(case, medians)
        return
    selected = int((indices[tail] >= 0).sum())
    for rows in ((profile_rows,) if profile_rows else (2, 4, 8)):
        args = (q[tail], k, v, out[tail], indices[tail], scale, rows)
        control, packed = UnionTail(*args), UnionTail(*args, packed=True)
        full = dict(row=original)
        stages = dict(build=control.build, packed_build=packed.build)
        checks = {}
        for wide in (False, True):
            for plan in (control, packed):
                prefix = ("packed_" if plan.packed else "") + ("wide_" if wide else "")
                name = prefix + "full"
                full[name] = partial(plan.run, wide=wide)
                stages[prefix + "attention"] = partial(plan.attend, wide=wide)
                out[tail].fill_(float("nan"))
                kernel = full[name]()
                error = hook.distance(target, out[sample])
                if (not torch.isfinite(out[tail]).all() or plan.bitmap.any()
                        or error["max_abs"] > max(2e-3, 2 * base_err["max_abs"])):
                    raise RuntimeError(f"{name} G={rows} failed: {error}, reference {base_err}")
                if not plan.packed:
                    expected = out[tail].view(torch.int16).clone()
                elif (not torch.equal(expected, out[tail].view(torch.int16))
                      or not torch.equal(control.sizes, packed.sizes)):
                    raise RuntimeError(f"Layout changed output or union sizes: {name} G={rows}")
                checks[name] = dict(fp32=error, vs_row=hook.distance(ref[tail], out[tail]),
                                    registers=kernel.n_regs, spills=kernel.n_spills,
                                    shared_bytes=kernel.metadata.shared, warps=rows if wide else rows // 2)
        del expected
        if profile_rows:
            return profile_launches(original, control, packed)
        counts = control.sizes.tolist()
        steps = sum((size + 7) // 8 for size in counts)
        ms = time_rotations(full)
        ms.update(time_rotations(stages))
        hook.record("union.jsonl", case=case, layer=layer, n=n, rows=rows, blocks=counts,
                    logical_reuse=selected / (32 * steps), useful=selected / (rows * 32 * steps),
                    workspace_bytes=control.workspace_bytes, packed_workspace_bytes=packed.workspace_bytes,
                    checks=checks, base_fp32=base_err, ms=ms,
                    medians={name: median(vals) for name, vals in ms.items()})
        del plan, control, packed, full, stages
    capture(layer, case, q, k, v, n, indices, cu)


def capture(layer, case, q, k, v, n, indices, cu, *, all_layers=False):
    if ((layer == 39 or all_layers) and n == 16384 and case in (2, 3)
            and os.environ.get("QSA_UNION_CAPTURE") == "1"):
        # These are generated lab prompts. Never include raw tensors in a pull.
        from safetensors.torch import save_file
        private = Path(os.environ["QSA_AUDIT"]).parent / "private"
        private.mkdir(mode=0o700, exist_ok=True)
        tensors = dict(q=q, k=k, v=v, indices=indices, cu=cu)
        save_file({key: val.cpu() for key, val in tensors.items()},
                  private / f"case{case}-layer{layer}.safetensors")


def collect_counters(folder, kind, *, all_layers=False):
    import subprocess
    import sys
    from report import show_qsa_ncu
    from serving import ncu_command

    traces = folder / "traces"
    traces.mkdir()
    # The parent installed the patch once, in the same disposable container.
    launches = {"adaptive": 12, "reload": 10, "v2": 6, "operator": 26, "w64": 19}.get(kind, 9)
    if all_layers:
        launches *= 10
    cmd = ncu_command(traces, launches, union=True, hier=kind != "union",
                      operator=kind in ("operator", "w64"), w64=kind == "w64")
    source_counters = kind in ("hier", "reload", "v2", "operator", "w64")
    if source_counters:
        cmd.extend(["--section", "SourceCounters"])
    subprocess.run([*cmd, sys.executable, __file__,
                    *sys.argv[1:], "--worker"], check=True)
    path = traces / f"{kind}-raw.csv"
    with path.open("x") as dest:
        subprocess.run(["ncu", "--import", str(traces / "qsa.ncu-rep"), "--page", "raw",
                        "--csv", "--print-units", "base"], stdout=dest, check=True)
    show_qsa_ncu(path, expected_launches=launches)
    if source_counters:
        source = traces / f"{kind}-sass.csv"
        with source.open("x") as dest:
            subprocess.run(["ncu", "--import", str(traces / "qsa.ncu-rep"), "--page", "source",
                            "--print-source", "sass", "--csv", "--print-units", "base"],
                           stdout=dest, check=True)
    print("NCU:", path)


def synthetic(n, case_filter, profile_rows, kind):
    from qsa_probe import make_indices
    from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

    torch.manual_seed(42)
    q, k, v = (torch.randn(n, h, 256, device="cuda", dtype=torch.bfloat16) for h in (16, 2, 2))
    cu = torch.tensor([0, n], device="cuda", dtype=torch.int64)
    indices = make_indices(torch, 1, n, "cuda")
    if kind in ("operator", "w64"):
        cols = torch.arange(indices.shape[1], device=q.device)
        indices[:hook.PREFIX] = torch.where(cols <= cols[:hook.PREFIX, None], cols, -1)
    cases = ("independent", "paired", "shared") if kind != "union" else ("independent", "shared")
    for case in ((case_filter,) if case_filter else cases):
        if case == "paired":
            # Share each even row's complete blocks with its neighbour, not its causal tail.
            indices[hook.PREFIX + 1::2, :2048] = indices[hook.PREFIX::2, :2048].clone()
        if case == "shared":
            # Same 512 complete blocks, permuted independently. Keep causal remainders.
            blocks = torch.rand(n - hook.PREFIX, 512, device="cuda").argsort(dim=1)
            indices[hook.PREFIX:, :2048] = (4 * blocks[..., None] + torch.arange(4, device="cuda")).flatten(1)
        ref = sparse_gqa_fwd_interface_triton(q, k, v, n, indices, cu, 0.0625)
        measure(ref, None, case, q, k, v, n, indices, cu, 0.0625,
                profile_rows=profile_rows, kind=kind)


def replay(path, profile_rows, sweep, kind, layer=39):
    from safetensors.torch import load_file
    from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

    data = load_file(path, device="cuda:0")
    q, k, v, indices, cu = (data[key] for key in ("q", "k", "v", "indices", "cu"))
    if not hook.eligible("EXTEND", [16384], 16384, q, k, v, 16384, indices, cu, 0.0625):
        raise ValueError("Expected a single captured 16K QSA layer")
    if cu.tolist() != [0, 16384]:
        raise ValueError("Invalid captured sequence boundaries")
    hook.check_tail(indices, 16384)
    args = q, k, v, 16384, indices, cu, 0.0625
    ref = sparse_gqa_fwd_interface_triton(*args)
    measure(ref, layer, path.stem, *args, profile_rows=profile_rows, sweep=sweep, kind=kind)


def run(args):
    """No weights needed. As for the other tail probes, patch only in /lab."""
    import qsa_lab
    from sources import new_run

    kind = next((key for key in ("hier", "adaptive", "reload", "v2", "operator", "w64")
                 if getattr(args, key)), "union")

    def launch():
        if args.replay:
            path = Path(args.replay)
            if args.all_layers:
                from qsa_adaptive import LAYERS
                for layer in LAYERS:
                    name = path.name.replace("-layer39.", f"-layer{layer}.")
                    replay(path.with_name(name), args.profile_rows, args.sweep, kind, layer)
                return
            return replay(path, args.profile_rows, args.sweep, kind)
        return synthetic(args.length, args.case, args.profile_rows, kind)

    if args.worker:
        return launch()
    patches = qsa_lab.install("union")
    label = kind + ("-replay" if args.replay else "-smoke")
    folder = new_run("profile-" + kind if args.profile_rows else label,
                     dict(vars(args), seed=42, patches=patches, profile=bool(args.profile_rows)))
    os.environ["QSA_AUDIT"] = str(folder / "indices.jsonl")
    if args.ncu:
        collect_counters(folder, kind, all_layers=args.all_layers)
    else:
        launch()
    if not args.profile_rows or args.ncu:
        (folder / "COMPLETE").touch()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--length", type=int, choices=(4096, 16384))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", choices=("independent", "paired", "shared"))
    inputs.add_argument("--replay", help="Replay one 16K safetensors capture from --capture-union")
    parser.add_argument("--profile-rows", type=int, choices=(2, 4, 8),
                        help="Only capture one warmed CUDA profiler range; requires --case or --replay")
    parser.add_argument("--ncu", action="store_true", help="Capture, export and validate all launches")
    parser.add_argument("--all-layers", action="store_true", help="Replay all ten siblings of a W64 layer39 capture")
    parser.add_argument("--sweep", action="store_true", help="Sweep KV steps or, with --hier, scan, warps and stages")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--hier", action="store_true", help="Compare hierarchical 2+2 with packed G4 and G8")
    modes.add_argument("--adaptive", action="store_true", help="Compare position-based schedules at 16K only")
    modes.add_argument("--reload", action="store_true", help="Isolate S16 query lifetime at 16K")
    modes.add_argument("--v2", action="store_true", help="Compare G4+, S16 V1 and late Q addresses at 16K")
    modes.add_argument("--operator", action="store_true", help="Compare the original, G4, G4+ and V2 at 16K")
    modes.add_argument("--w64", action="store_true", help="Compare the original, V2 and online W64-G4 at 16K")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    fixed = args.adaptive or args.reload or args.v2 or args.operator or args.w64
    if args.all_layers and not (args.w64 and args.replay and args.replay.endswith("-layer39.safetensors")):
        parser.error("--all-layers requires --w64 --replay ...-layer39.safetensors")
    if args.length is None:
        args.length = 16384 if fixed else 4096
    if fixed and (args.sweep or args.length != 16384):
        parser.error("Fixed probes require 16K without --sweep")
    if (args.hier or fixed) and args.profile_rows not in (None, 4):
        parser.error("Hierarchical profiling requires --profile-rows 4")
    if args.case == "paired" and not (args.hier or fixed):
        parser.error("--case paired requires a hierarchical probe")
    if args.sweep and (not args.replay or args.profile_rows):
        parser.error("--sweep requires --replay without profiling")
    if (args.ncu and not args.profile_rows) or (args.worker and not args.ncu):
        parser.error("Use --ncu with --profile-rows and --case")
    if args.replay:
        args.length = 16384
    if args.profile_rows and not (args.case or args.replay):
        parser.error("Select one --case or --replay for profiling")
    run(args)

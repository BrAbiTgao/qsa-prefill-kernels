"""Screen launch configs of the unmodified QSA Triton kernel, not model latency."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from sources import new_run, sha256


SOURCE_SHA = "732dd4dbe15c298cf2026c31f64dba70c670490ff7218fe70675606d28c2b46d"
CONFIGS = ((16, 1, 2), (16, 2, 2), (16, 4, 2), (32, 2, 2), (32, 4, 2), (16, 1, 1))
SHAPES = ((1, 16384), (1, 4096), (3, 4096))
FLASH = ("sdpa-flash",)


def make_indices(torch, batch, length, device):
    # Random complete four-token blocks, then the causal tail. Indices are
    # sequence-relative, shared by the KV heads, and padded with -1.
    rows = batch * length
    visible = torch.arange(rows, device=device)[:, None] % length + 1
    complete = visible // 4
    scores = torch.rand((rows, length // 4), device=device)
    scores.masked_fill_(torch.arange(length // 4, device=device) >= complete, -torch.inf)
    blocks = scores.topk(512, dim=1).indices
    cols = torch.arange(2051, device=device)
    expanded = blocks[:, (cols // 4).clamp_max(511)] * 4 + cols % 4
    count = complete.clamp_max(512) * 4
    tail = complete * 4 + cols - count
    return torch.where(cols < count, expanded, torch.where(tail < visible, tail, -1)).int()


def measure(torch, kernel, batch, length, repeats, dense_prefix=False, ordered_prefix=False, profile=False):
    rows = length * batch
    q, k, v = (torch.randn((rows, heads, 256), device="cuda", dtype=torch.bfloat16)
               for heads in (16, 2, 2))
    indices = make_indices(torch, batch, length, "cuda")
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int64) * length
    out = torch.empty_like(q)
    configs = CONFIGS
    if ordered_prefix:
        from qsa_pair import launch as direct

        if length != 2048:
            raise ValueError("Only use the isolated ordered prefix")
        cols = torch.arange(2051, device="cuda", dtype=torch.int32)
        pos = torch.arange(rows, device="cuda")[:, None] % length
        indices = torch.where(cols <= pos, cols, -1)
        configs = (CONFIGS[0], ("ordered", 1), ("ordered", 2))
    if dense_prefix:
        # This control is only valid when every row selects the entire causal prefix.
        if length != 2048 or batch != 1:
            raise ValueError("Only use the isolated 2048-token prefix")
        cols = torch.arange(indices.shape[1], device="cuda")
        expected = torch.where(cols <= cols[:length, None], cols, length)
        if not torch.equal(indices.masked_fill(indices < 0, length).sort().values, expected):
            raise ValueError("Not a complete causal mask")
        heads_first = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        configs = (CONFIGS[0], FLASH)

    def launch(cfg):
        if cfg[0] == "ordered":
            return direct(q, k, v, out, 256 ** -0.5, batch, length, cfg[1])
        if cfg == FLASH:
            y = torch.nn.functional.scaled_dot_product_attention(
                *heads_first, is_causal=True, enable_gqa=True, scale=256 ** -0.5)
            out.copy_(y[0].transpose(0, 1))
            return None
        block_n, warps, stages = cfg
        return kernel[(length, batch * 2)](
            q, k, v, out, indices, cu, 256 ** -0.5, indices.shape[-1],
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            indices.stride(0), 0, indices.stride(1),
            NUM_KV_HEADS=2, GROUP_SIZE=8, BLOCK_M=16, BLOCK_N=block_n, HEAD_DIM=256,
            num_warps=warps, num_stages=stages,
        )

    stats = {}
    for cfg in configs:
        out.fill_(float("nan"))
        compiled = launch(cfg)
        if not torch.isfinite(out).all():
            raise RuntimeError(f"Invalid output: {cfg}")
        if cfg == CONFIGS[0]:
            reference = out.float()
        if ordered_prefix and not torch.equal(reference.bfloat16().view(torch.int16), out.view(torch.int16)):
            raise RuntimeError(f"Not bitwise equal: {cfg}")
        delta = out.float() - reference
        resources = {} if compiled is None else dict(registers=compiled.n_regs,
                                                     spills=compiled.n_spills,
                                                     shared=compiled.metadata.shared)
        stats[cfg] = dict(config=cfg, **resources, max_abs=delta.abs().max().item(),
                          rel_l2=(delta.norm() / reference.norm()).item())

    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for i in range(3):
                for cfg in configs[i:] + configs[:i]:
                    launch(cfg)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    times = {cfg: [] for cfg in configs}
    for step in range(-len(CONFIGS), repeats):
        shift = step % len(configs)
        for cfg in configs[shift:] + configs[:shift]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            launch(cfg)
            end.record()
            if step >= 0:
                times[cfg].append((start, end))
    torch.cuda.synchronize()
    for cfg, pairs in times.items():
        values = [a.elapsed_time(b) for a, b in pairs]
        yield dict(batch=batch, length=length, **stats[cfg], median_ms=median(values), ms=values)


def profile_ordered():
    from serving import ncu_command

    folder = new_run("ncu-ordered", dict(profile=True, batch=1, length=2048, seed=42, source_sha256=SOURCE_SHA))
    traces = folder / "traces"
    traces.mkdir()
    subprocess.run([*ncu_command(traces, 9, ordered=True), sys.executable, __file__,
                    "--run", "--ncu-ordered"], env=dict(os.environ, QSA_ORDERED_WORKER="1"), check=True)
    path = traces / "qsa-raw.csv"
    with path.open("x") as dest:
        subprocess.run(["ncu", "--import", str(traces / "qsa.ncu-rep"), "--page", "raw",
                        "--csv", "--print-units", "base"], stdout=dest, check=True)
    with path.open(newline="") as f:
        launches = Counter((r["Kernel Name"], r["Grid Size"]) for r in csv.DictReader(f) if r["ID"])
    if sorted(launches.values()) != [3, 3, 3]:
        raise ValueError(f"Unexpected profile: {launches}")
    print(launches)
    (folder / "COMPLETE").touch()


def run(args):
    if args.ncu_ordered and not os.environ.get("QSA_ORDERED_WORKER"):
        return profile_ordered()
    import torch
    from sglang.srt.layers.attention.qsa import sparse_attn

    if sha256(Path(sparse_attn.__file__)) != SOURCE_SHA:
        raise RuntimeError("QSA source differs from measured image")
    if args.ncu_ordered:
        torch.manual_seed(42)
        list(measure(torch, sparse_attn._sparse_gqa_prefill, 1, 2048, 0, ordered_prefix=True, profile=True))
        return
    folder = new_run("qsa-probe", dict(vars(args), source_sha256=SOURCE_SHA))
    shapes = SHAPES
    context = nullcontext()
    if args.ordered_prefix:
        shapes = ((1, 2048), (3, 2048))
    if args.dense_prefix:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        context = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        shapes = ((1, 2048),)
    with context, (folder / "qsa.jsonl").open("x") as f:
        for seed in args.seeds:
            torch.manual_seed(seed)
            for batch, length in shapes:
                for row in measure(torch, sparse_attn._sparse_gqa_prefill, batch, length,
                                   args.repeats, args.dense_prefix, args.ordered_prefix):
                    print(json.dumps(dict(row, seed=seed), allow_nan=False), file=f, flush=True)
                    print(seed, batch, length, row["config"], round(row["median_ms"], 4),
                          row.get("registers"), row.get("spills"), row["rel_l2"], flush=True)
    (folder / "COMPLETE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--repeats", type=int, default=24)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense-prefix", action="store_true", help="Only compare a complete causal prefix with Flash SDPA")
    mode.add_argument("--ordered-prefix", action="store_true", help="Compare 1- and 2-query direct loads on ordered indices")
    mode.add_argument("--ncu-ordered", action="store_true", help="Profile one ordered 2048-token sequence, seed 42")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats % len(CONFIGS):
        parser.error("Use complete timing rotations (positive multiple of six)")
    if args.run:
        run(args)
    elif args.ncu_ordered:
        print("NCU: ordered 2048-token prefix, three launches per variant")
    elif args.ordered_prefix:
        print("Ordered 2048-token prefix: sparse vs direct with one or two queries")
    elif args.dense_prefix:
        print("Synthetic 2048-token causal prefix:", CONFIGS[0], FLASH)
    else:
        print("Synthetic shapes:", SHAPES, "launch configs:", CONFIGS)

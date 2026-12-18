"""Qwen4-35B-A3B TP1 prefill core, synthetic BF16 activations / FP32 state."""
import argparse
from itertools import accumulate
import json
from statistics import median

from sources import new_run


CASES = {
    "smoke": [65, 127],
    "single": [16384],
    "pair": [8192] * 2,
    "four": [4096] * 4,
    "eight": [2048] * 8,
    "skew": [12288] + [1024] * 4,
    "short": [256] * 64,
}


def build_probe(torch, ops, fi, qla, lengths, args, device):
    n, total = len(lengths), sum(lengths)
    torch.manual_seed(args.seed)
    cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64, device=device)
    slots = torch.arange(2 * n, 0, -2, dtype=torch.int32, device=device)
    pool0 = torch.randn(2 * n + 1, 32, 128, 128, device=device, dtype=torch.float32) * 0.05
    pool0[0].zero_()
    if args.initial == "zero":
        pool0[2::2].zero_()
    pool = torch.empty_like(pool0)
    q, k = [torch.nn.functional.normalize(torch.randn(total, 16, 128, device=device),
                                         dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn(total, 32, 128, dtype=torch.bfloat16, device=device)
    log_g = -torch.rand(total, 32, device=device) * 0.08
    beta = torch.rand(total, 32, device=device)
    cp = "auto" if args.cp == "auto" else False

    def invoke(method):
        # As in SGLang extend(), FI consumes linear gates; FlashQLA takes log gates.
        alpha = None if method == "flashqla" else log_g.exp()
        if method == "indexed":
            out, _ = fi(q=q, k=k, v=v, g=alpha, beta=beta, cu_seqlens=cu,
                        initial_state=pool, output_state=pool, state_indices=slots,
                        output_final_state=True, use_cp=cp)
            return out
        indices, live, state = ops.gather_pool_states(pool, slots)
        if method == "packed":
            out, final = fi(q=q, k=k, v=v, g=alpha, beta=beta, cu_seqlens=cu,
                            initial_state=state, output_state=torch.empty_like(state),
                            output_final_state=True, use_cp=cp)
        else:
            out, final = qla(q=q[None], k=k[None], v=v[None], g=log_g[None],
                             beta=beta[None], initial_state=state, cu_seqlens=cu,
                             output_final_state=True, state_v_first=True,
                             auto_cp=args.cp == "auto")
            out = out[0]
        ops.scatter_pool_states(pool, indices, live, final)
        return out

    return invoke, pool0, pool


def run_case(torch, ops, fi, qla, lengths, args):
    invoke, pool0, pool = build_probe(torch, ops, fi, qla, lengths, args, "cuda")
    n, total = len(lengths), sum(lengths)
    methods = ["packed", "indexed"] + (["flashqla"] if qla else [])
    pool.copy_(pool0)
    ref_out = invoke("packed").clone()
    ref_state = pool[2::2].clone()
    errors = {}
    for method in methods:
        pool.copy_(pool0)
        out = invoke(method)
        errors[method] = check(torch, pool0, pool, out, ref_out, ref_state, method)

    times = {m: [] for m in methods}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(args.warmup + args.repeats):
        # Rotate order. Reset all slots outside the measured range, on the same stream.
        j = i % len(methods)
        for method in methods[j:] + methods[:j]:
            pool.copy_(pool0)
            with torch.cuda.nvtx.range(f"gdn/{method}/n{n}/t{total}"):
                start.record()
                invoke(method)
                end.record()
            end.synchronize()
            if i >= args.warmup:
                times[method].append(start.elapsed_time(end))
    return dict(lengths=lengths, errors=errors, ms=times,
                median_ms={name: median(t) for name, t in times.items()})


def check(torch, original, pool, out, ref_out, ref_state, method):
    # Distinct, positive even slots only. Odd slots and the padding sink are guards.
    for sl in (slice(0, 1), slice(1, None, 2)):
        if not torch.equal(original[sl], pool[sl]):
            raise RuntimeError(f"{method}: inactive state slot overwritten")
    errors = {}
    for name, value, expected in (("output", out, ref_out), ("state", pool[2::2], ref_state)):
        if value.shape != expected.shape or not torch.isfinite(value).all():
            raise RuntimeError(f"{method}: bad {name} shape or non-finite values")
        delta = value.float() - expected.float()
        relative = float(delta.norm() / expected.float().norm().clamp_min(1e-12))
        errors[name] = {"max_abs": float(delta.abs().max()), "rel_l2": relative}
        if method == "flashqla":
            if relative > 0.02:
                raise RuntimeError(f"FlashQLA {name} failed screening: {errors[name]}")
        else:
            torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-5)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["smoke"])
    parser.add_argument("--cp", choices=["off", "auto"], default="off")
    parser.add_argument("--initial", choices=["nonzero", "zero"], default="nonzero")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--flashqla", action="store_true")
    parser.add_argument("--run", action="store_true", help="Actually execute on one SM90 GPU")
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("warmup and repeats must be positive")
    if not args.run:
        print("Plan only:", vars(args))
        for case in args.cases:
            sizes = CASES[case]
            print(case, "tokens", sum(sizes), "sequences", len(sizes),
                  "one dense FP32 state batch (MiB)", 2 * len(sizes))
        return

    import torch
    path = new_run("micro", vars(args))
    from flashinfer.gdn_prefill import chunk_gated_delta_rule
    from sglang.srt.layers.attention.linear.kernels import state_pool_io
    qla = None
    if args.flashqla:
        from flash_qla import chunk_gated_delta_rule as qla
    with torch.inference_mode(), (path / "micro.jsonl").open("x") as f:
        for name in args.cases:
            row = run_case(torch, state_pool_io, chunk_gated_delta_rule, qla, CASES[name], args)
            print(name, row["median_ms"], row["errors"], flush=True)
            print(json.dumps(dict(case=name, **row), allow_nan=False), file=f, flush=True)
    (path / "COMPLETE").touch()


if __name__ == "__main__":
    main()

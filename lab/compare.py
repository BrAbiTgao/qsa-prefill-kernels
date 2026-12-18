"""Run all three QSA prefill implementations on the same single-request input."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch

from qsa_hybrid import PREFIX, distance, eligible
from qsa_regroup_probe import inputs
from qsa_service import forward
from qsa_union_probe import fp32_reference, time_rotations


@torch.inference_mode()
def compare(capture, window, repeats, with_base):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("This comparison targets an SM90 GPU (H100/H200)")
    q, k, v, indices = inputs(capture)
    n = 16384
    cu = torch.tensor([0, n], device=q.device, dtype=torch.int64)
    args = q, k, v, n, indices, cu, 0.0625
    if not eligible("EXTEND", [n], n, *args):
        raise ValueError("Expected one contiguous 16K BF16 lab capture")
    arms = {name: partial(forward, *args, variant=name)
            for name in ("packed", "v2", f"w{window}")}
    if with_base:
        from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton
        arms["base"] = partial(sparse_gqa_fwd_interface_triton, *args)

    # Reject bad indices before passing them to the unchecked upstream kernel.
    sample = torch.tensor([0, 1, PREFIX - 1, PREFIX, PREFIX + 1, PREFIX + 2,
                           PREFIX + 3, n // 2, n - 2, n - 1], device=q.device)
    checks = {}
    ref = None
    for name, call in arms.items():
        out = call()
        if out is None or not torch.isfinite(out).all():
            raise RuntimeError(f"{name}: fallback or non-finite result")
        if ref is None:
            ref = fp32_reference(q[sample], k, v, indices[sample], 0.0625)
        checks[name] = distance(ref, out[sample])
        del out

    times = time_rotations(arms, repeats)
    return dict(gpu=torch.cuda.get_device_name(), input="capture" if capture else "synthetic",
                repeats=repeats, fp32_sample=checks,
                operator_ms={name: median(values) for name, values in times.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--capture", type=Path, help="Private 16K lab safetensors")
    parser.add_argument("--window", type=int, choices=(64, 128), default=64)
    parser.add_argument("--sglang", action="store_true", help="Also time the pinned SGLang baseline")
    parser.add_argument("--repeats", type=int, default=36)
    args = parser.parse_args()
    rotation = 4 if args.sglang else 3
    if args.repeats <= 0 or args.repeats % rotation:
        parser.error(f"--repeats must be a positive multiple of {rotation}")
    result = compare(args.capture, args.window, args.repeats, args.sglang)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

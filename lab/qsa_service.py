"""Strict QSA prefill path for the pinned, disposable TP1 SGLang worker."""

import torch
import triton
import triton.language as tl

from qsa_hybrid import PREFIX, original_tail
from qsa_pair import launch
from qsa_union import _attend, _pack, workspace


@triton.jit
def _finite(x, bad, BLOCK: tl.constexpr):
    # Q, K and V each have a multiple of BLOCK elements for the admitted lengths.
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x + cols).to(tl.float32)
    if tl.sum((tl.abs(vals) < float("inf")).to(tl.int32), 0) != BLOCK:
        tl.atomic_or(bad, 1, sem="relaxed")


@triton.jit
def _guard_mark(idx, cu, bitmap, bad, seq, length, stride, G: tl.constexpr, TAIL: tl.constexpr):
    """Validate one row and build the packed membership bits in the same pass."""
    pos = tl.program_id(0)
    ptr = idx + pos * 2051
    if pos == 0:
        if (tl.load(cu + seq) != seq * length) | (tl.load(cu + seq + 1) != (seq + 1) * length):
            tl.atomic_or(bad, 2, sem="relaxed")
    if pos < 2048:
        col = tl.arange(0, 2048)
        wrong = tl.load(ptr + col) != tl.where(col <= pos, col, -1)
        if tl.sum(wrong.to(tl.int32), 0) != 0:
            tl.atomic_or(bad, 4, sem="relaxed")
        if (tl.load(ptr + 2048) != -1) | (tl.load(ptr + 2049) != -1) | (tl.load(ptr + 2050) != -1):
            tl.atomic_or(bad, 4, sem="relaxed")
    else:
        if TAIL:
            r = pos - 2048
            words = bitmap + (r // G) * stride
            visible = pos + 1
            end = (visible // 4) * 4
            cols = 4 * tl.arange(0, 512)
            t = tl.load(ptr + cols)
            valid = (t >= 0) & (t < end) & (t % 4 == 0)
            # Never use unchecked token IDs for addressing, even on a rejected row.
            safe = tl.where(valid, t, 0)
            for j in tl.static_range(1, 4):
                valid = valid & (tl.load(ptr + cols + j) == safe + j)
            bits = (safe // 4) * G + r % G
            mask = 1 << (bits % 32)
            old = tl.atomic_or(words + bits // 32, mask, sem="relaxed")
            # Each (query, quartet) owns a bit. Seeing it already set proves a duplicate.
            if tl.sum((valid & ((old & mask) == 0)).to(tl.int32), 0) != 512:
                tl.atomic_or(bad, 8, sem="relaxed")
            for j in tl.static_range(3):
                if tl.load(ptr + 2048 + j) != tl.where(end + j < visible, end + j, -1):
                    tl.atomic_or(bad, 16, sem="relaxed")
            if visible % 4 != 0:
                bit = (visible // 4) * G + r % G
                tl.atomic_or(words + bit // 32, 1 << (bit % 32), sem="relaxed")


def forward(q, k, v, n, indices, cu, scale, *, variant):
    """Called only after the host layout gate. Return None for original-path fallback."""
    if n not in (4096, 16384) or any(t.device != q.device for t in (k, v, indices, cu)):
        return None
    batch = len(cu) - 1
    window = {"w64": 64, "w128": 128, "w64_fused": 64}.get(variant)
    if variant in ("g4_aligned", "v2") or window:
        if n != 16384 or batch != 1:
            return None
    elif variant not in ("prefix", "packed"):
        raise ValueError("Unknown service variant")
    tail = variant != "prefix"
    rows = 8 if n == 4096 else 4
    bad = indices.new_zeros(1)
    buffers = []
    for tensor in (q, k, v):
        _finite[(tensor.numel() // 4096,)](tensor, bad, BLOCK=4096, num_warps=4)
    for seq in range(batch):
        idx = indices[seq * n:(seq + 1) * n]
        if tail:
            buffers.append(workspace(idx[PREFIX:], n, rows, True))
            bitmap = buffers[-1][0]
            if window:
                # Mark one 4096-bit set per row, not four interleaved sets.
                bitmap = bitmap.view(n - PREFIX, 128)
        else:
            bitmap = None
        _guard_mark[(n if tail else PREFIX,)](
            idx, cu, bitmap, bad, seq, n, bitmap.shape[1] if tail else 0,
            G=1 if window else rows, TAIL=tail, num_warps=4)
    # One synchronization per layer, included in all experimental TTFT arms.
    if bad.item():
        return None
    out = torch.empty_like(q)
    launch(q, k, v, out, scale, batch, n, 2)
    if not tail:
        original_tail(q, k, v, out, n, indices, cu, scale)
        return out
    for seq, (bitmap, ids, _, sizes) in enumerate(buffers):
        start, stop = seq * n, (seq + 1) * n
        if variant == "v2" or window:
            from qsa_hier import _hier_attend, _pack3

            # _guard_mark already populated the bitmap. Do not mark twice.
            pairs = torch.empty_like(sizes)
            order = None
            if variant == "w64_fused":
                from qsa_regroup import regroup_pack

                order = indices.new_empty(n - PREFIX)
                regroup_pack(bitmap.view(n - PREFIX, 128), order, ids, sizes, pairs)
            elif window:
                from qsa_regroup import _regroup, _pack_ordered

                order = indices.new_empty(n - PREFIX)
                _regroup[((n - PREFIX) // window,)](
                    bitmap, order, W=window, num_warps=window // 8, num_stages=1)
                _pack_ordered[(len(sizes),)](
                    bitmap, order, ids, sizes, pairs, ids.shape[1], num_warps=4, num_stages=2)
            else:
                _pack3[(len(sizes),)](bitmap, ids, sizes, pairs, bitmap.shape[1], ids.shape[1],
                                      FUSED_SCAN=True, num_warps=4, num_stages=2)
            _hier_attend[(len(sizes), 2)](
                q[start + PREFIX:stop], k[start:stop], v[start:stop], out[start + PREFIX:stop],
                ids, sizes, pairs, ids.shape[1], n - PREFIX, n, scale, NP=16,
                PRIVATE_FIRST=False, RELOAD_Q=True, FULL_BLOCKS=True, REMAT_Q_ADDR=True,
                order=order, num_warps=2, num_stages=2)
            continue
        _pack[(len(sizes),)](bitmap, ids, None, sizes, bitmap.shape[1], ids.shape[1], PREFIX,
                             n, G=rows, CHUNK=512, PACKED=True, num_warps=4)
        _attend[(len(sizes), 2)](
            q[start + PREFIX:stop], k[start:stop], v[start:stop], out[start + PREFIX:stop],
            ids, None, sizes, ids.shape[1], n - PREFIX, n, scale,
            G=rows, N=32, PACKED=True, FULL_BLOCKS=variant == "g4_aligned",
            num_warps=rows // 2, num_stages=2)
    return out

"""Lab-only ordered prefix: BF16 Q[16,256], K/V[2,256], contiguous equal lengths."""

import triton
import triton.language as tl


@triton.jit
def _ordered_prefix(q, k, v, out, scale, length, ROWS: tl.constexpr):
    # The upstream kernel has 16 MMA rows but only eight live GQA heads.
    # Fill the second half with the next query; never pair across a 16-key tile.
    first = tl.program_id(0) * ROWS
    bg = tl.program_id(1)
    base = (bg // 2) * length
    group = bg % 2
    row = tl.arange(0, 16)
    d = tl.arange(0, 256)
    pos = first + row // (16 // ROWS)
    qoff = ((base + pos) * 16 + group * 8 + row % 8) * 256
    query = tl.load(q + qoff[:, None] + d[None, :], mask=row[:, None] < ROWS * 8, other=0.)
    query = (query * scale * 1.4426950408).to(query.dtype)
    acc = tl.zeros([16, 256], tl.float32)
    norm = tl.zeros([16], tl.float32)
    peak = tl.full([16], -float("inf"), tl.float32)
    limit = ((first + ROWS + 15) // 16) * 16
    for start in range(0, limit, 16):
        token = start + tl.arange(0, 16)
        offset = ((base + token) * 2 + group) * 256
        keys = tl.load(k + offset[None, :] + d[:, None])
        values = tl.load(v + offset[:, None] + d[None, :])
        scores = tl.where(token[None, :] <= pos[:, None], tl.dot(query, keys), -float("inf"))
        next_peak = tl.maximum(peak, tl.max(scores, 1))
        alpha = tl.math.exp2(peak - next_peak)
        probs = tl.math.exp2(scores - next_peak[:, None])
        acc = tl.dot(probs.to(values.dtype), values, acc * alpha[:, None])
        norm = norm * alpha + tl.sum(probs, 1)
        peak = next_peak
    tl.store(out + qoff[:, None] + d[None, :], acc / norm[:, None], mask=row[:, None] < ROWS * 8)


def launch(q, k, v, out, scale, batch, n, rows):
    if rows not in (1, 2) or n < 2048 or n * batch != len(q):
        raise ValueError("Unsupported prefix layout")
    return _ordered_prefix[(2048 // rows, batch * 2)](
        q, k, v, out, scale, n, ROWS=rows, num_warps=1, num_stages=2)

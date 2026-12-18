"""Experimental QSA tail for one packed request. See notes 18 and 19.

Reimplements the union idea of sgl-project/sglang #55526 in Triton, specialized
to 512 ordered-within-block quartets plus a causal remainder. No CuTe or paging.
The packed variant stores one selection bit per (row, block), not per token.
"""

import torch
import triton
import triton.language as tl

from qsa_hybrid import check_tail_rows


@triton.jit
def _mark(indices, bitmap, first, stride, G: tl.constexpr, PACKED: tl.constexpr):
    row = tl.program_id(0)
    words = bitmap + (row // G) * stride
    blocks = tl.load(indices + row * 2051 + 4 * tl.arange(0, 512)) // 4
    visible = first + row + 1
    if PACKED:
        bits = blocks * G + row % G
        tl.atomic_or(words + bits // 32, 1 << (bits % 32), sem="relaxed")
        if visible % 4 != 0:
            bit = (visible // 4) * G + row % G
            tl.atomic_or(words + bit // 32, 1 << (bit % 32), sem="relaxed")
    else:
        shift = (row % G) * 4
        tl.atomic_or(words + blocks, tl.full([512], 15, tl.int32) << shift, sem="relaxed")
        if visible % 4 != 0:
            mask = (1 << (visible % 4)) - 1
            tl.atomic_or(words + visible // 4, mask << shift, sem="relaxed")


@triton.jit
def _pack(bitmap, ids, members, sizes, stride, capacity, first, length,
          G: tl.constexpr, CHUNK: tl.constexpr, PACKED: tl.constexpr):
    tile = tl.program_id(0)
    count = 0
    stop = (tl.minimum(first + (tile + 1) * G, length) + 3) // 4
    for start in range(0, stop, CHUNK):
        block = start + tl.arange(0, CHUNK)
        if PACKED:
            B: tl.constexpr = 32 // G
            idx = start // B + tl.arange(0, CHUNK // B)
            ptr = bitmap + tile * stride + idx
            raw = tl.load(ptr, mask=idx * B < stop, other=0)
            # Multiple warps can read the same packed word before expanding it.
            tl.debug_barrier()
            tl.store(ptr, tl.zeros_like(raw), mask=raw != 0)
            shifts = tl.arange(0, B) * G
            fields = (raw[:, None] >> shifts[None, :]) & ((1 << G) - 1)
            word = tl.reshape(fields, (CHUNK,))
        else:
            ptr = bitmap + tile * stride + block
            word = tl.load(ptr, mask=block < stop, other=0)
            tl.store(ptr, tl.zeros_like(word), mask=word != 0)
        live = word != 0
        rank = count + tl.cumsum(live.to(tl.int32), axis=0) - 1
        dst = tile * capacity + rank
        if PACKED:
            tl.store(ids + dst, (block << G) | word, mask=live)
        else:
            tl.store(ids + dst, block, mask=live)
            tl.store(members + dst, word, mask=live)
        count += tl.sum(live.to(tl.int32), axis=0)
    tl.store(sizes + tile, count)


@triton.jit
def _attend(q, k, v, out, ids, members, sizes, capacity, total, length, scale,
            G: tl.constexpr, N: tl.constexpr, PACKED: tl.constexpr, FULL_BLOCKS: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    m = tl.arange(0, G * 8)
    row = tile * G + m // 8
    d = tl.arange(0, 256)
    qoff = ((row * 16 + head * 8 + m % 8) * 256)[:, None] + d[None, :]
    query = tl.load(q + qoff, mask=row[:, None] < total, other=0.)
    query = (query * scale * 1.4426950408).to(query.dtype)
    acc = tl.zeros((G * 8, 256), tl.float32)
    norm = tl.zeros((G * 8,), tl.float32)
    peak = tl.full((G * 8,), -float("inf"), tl.float32)
    size = tl.load(sizes + tile)
    lane = tl.arange(0, N)
    for start in range(0, 4 * size, N):
        slot = (start + lane) // 4
        src = tile * capacity + slot
        entry = tl.load(ids + src, mask=slot < size, other=0)
        if PACKED:
            if G <= 4:
                entry = entry.to(tl.int32) & 0xffff
            token = 4 * (entry >> G) + lane % 4
            selected = ((entry[None, :] >> (m // 8)[:, None]) & 1) != 0
            # Only the last visible quartet can have holes, always a suffix.
            keep = selected & (token[None, :] <= (length - total + row)[:, None])
        else:
            word = tl.load(members + src, mask=slot < size, other=0)
            token = 4 * entry + lane % 4
            bit = (m // 8 * 4)[:, None] + (lane % 4)[None, :]
            keep = ((word[None, :] >> bit) & 1) != 0
        valid = slot < size
        if not FULL_BLOCKS:
            valid = valid & (token < length)
        kv = ((token * 2 + head) * 256)[:, None] + d[None, :]
        keys = tl.load(k + kv, mask=valid[:, None], other=0.)
        scores = tl.where(keep, tl.dot(query, tl.trans(keys)), -float("inf"))
        next_peak = tl.maximum(peak, tl.max(scores, 1))
        # A row may not select any key until a later step of the union.
        anchor = tl.where(next_peak == -float("inf"), 0., next_peak)
        alpha = tl.exp2(peak - anchor)
        prob = tl.exp2(scores - anchor[:, None])
        values = tl.load(v + kv, mask=valid[:, None], other=0.)
        acc = tl.dot(prob.to(values.dtype), values, acc * alpha[:, None])
        norm = norm * alpha + tl.sum(prob, 1)
        peak = next_peak
    result = acc / tl.where(norm > 0., norm, 1.)[:, None]
    tl.store(out + qoff, result, mask=row[:, None] < total)


def workspace(indices, length, rows, packed):
    tiles = triton.cdiv(len(indices), rows)
    blocks = triton.cdiv(length, 4)
    stride = triton.cdiv(blocks * rows, 32) if packed else blocks
    capacity = min(blocks, rows * 513)
    # At most 4096 block IDs: 12 bits for the ID plus G selection bits.
    dtype = torch.int16 if packed and rows <= 4 else torch.int32
    bitmap = indices.new_zeros((tiles, stride))
    ids = indices.new_empty((tiles, capacity), dtype=dtype)
    members = None if packed else torch.empty_like(ids)
    return bitmap, ids, members, indices.new_empty(tiles)


class UnionTail:
    """Validated, fixed input views; workspace reused serially on one stream.

    Q, indices and output are tail-only. K and V include the entire prefix.
    Do not modify inputs or overlap output with inputs during a measurement.
    """

    def __init__(self, q, k, v, out, indices, scale, rows, *, packed=False):
        self.total, self.length = len(q), len(k)
        self.first = self.length - self.total
        if rows not in (2, 4, 8) or not self.total or self.length > 16384:
            raise ValueError("Expected 2/4/8 rows, nonempty tail, context <= 16K")
        if (q.shape != (self.total, 16, 256) or out.shape != q.shape
                or k.shape != (self.length, 2, 256) or v.shape != k.shape
                or indices.shape != (self.total, 2051) or indices.dtype != torch.int32
                or q.dtype not in (torch.bfloat16, torch.float16)
                or any(t.dtype != q.dtype for t in (k, v, out))
                or any(t.device != q.device or not t.is_contiguous() for t in (q, k, v, out, indices))):
            raise ValueError("Expected contiguous QSA tensors on one device")
        check_tail_rows(indices, self.first)
        if not all(torch.isfinite(t).all() for t in (q, k, v)):
            raise ValueError("Shared masked PV requires finite inputs")
        self.q, self.k, self.v, self.out = q, k, v, out
        self.indices, self.scale, self.rows = indices, scale, rows
        self.tiles = triton.cdiv(self.total, rows)
        self.packed = packed
        buffers = workspace(indices, self.length, rows, packed)
        self.bitmap, self.ids, self.members, self.sizes = buffers
        self.stride, self.capacity = self.bitmap.shape[1], self.ids.shape[1]
        self.workspace_bytes = sum(buf.nbytes for buf in buffers if buf is not None)

    def mark(self):
        return _mark[(self.total,)](self.indices, self.bitmap, self.first, self.stride,
                                    G=self.rows, PACKED=self.packed, num_warps=4)

    def pack(self):
        return _pack[(self.tiles,)](self.bitmap, self.ids, self.members, self.sizes,
                                    self.stride, self.capacity, self.first, self.length,
                                    G=self.rows, CHUNK=512, PACKED=self.packed, num_warps=4)

    def build(self):
        self.mark()
        self.pack()

    def attend(self, *, wide=False, columns=32, full_blocks=False):
        if full_blocks and self.length % 4:
            raise ValueError("Full blocks require KV length divisible by four")
        if columns not in (16, 32, 64):
            raise ValueError("Expected 16/32/64 KV columns")
        return _attend[(self.tiles, 2)](
            self.q, self.k, self.v, self.out, self.ids, self.members, self.sizes,
            self.capacity, self.total, self.length, self.scale, G=self.rows, N=columns,
            PACKED=self.packed, FULL_BLOCKS=full_blocks,
            num_warps=self.rows if wide else self.rows // 2, num_stages=2)

    def run(self, *, wide=False, columns=32, full_blocks=False):
        self.build()
        return self.attend(wide=wide, columns=columns, full_blocks=full_blocks)

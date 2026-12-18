"""Experimental G4 QSA tail: pair the two disjoint ends of a three-way union.

For the same finite, contiguous <=16K inputs as UnionTail. The experimental
V2 service arm reuses the two kernels after its own checked bitmap build.
"""
import torch
import triton
import triton.language as tl

from qsa_union import UnionTail


@triton.jit
def _pack3(bitmap, ids, sizes, pairs, stride, cap, FUSED_SCAN: tl.constexpr):
    # One pass through <=4096 packed membership fields for a G4 tile.
    t = tl.program_id(0)
    idx = tl.arange(0, 512)
    ptr = bitmap + t * stride + idx
    raw = tl.load(ptr, mask=idx < stride, other=0)
    tl.debug_barrier()
    tl.store(ptr, tl.zeros_like(raw), mask=raw != 0)
    fields = (raw[:, None] >> (tl.arange(0, 8)[None, :] * 4)) & 15
    word = tl.reshape(fields, (4096,))
    _compact3(word, t, ids, sizes, pairs, cap, FUSED_SCAN)


@triton.jit
def _compact3(word, t, ids, sizes, pairs, cap, FUSED_SCAN: tl.constexpr):
    a = (word & 3) != 0
    b = (word & 12) != 0
    left = (a & ~b).to(tl.int32)
    right = (b & ~a).to(tl.int32)
    both = (a & b).to(tl.int32)
    if FUSED_SCAN:
        # Each bucket is a subset of a pair's <= 2 * 513 blocks.
        # Three base-1027 digits fit in a signed int32, without carries.
        base: tl.constexpr = 1027
        counts = left + base * (right + base * both)
        size = tl.sum(counts, 0)
        rank = tl.cumsum(counts, 0)
        na, nb, nc = size % base, (size // base) % base, size // (base * base)
        ra, rb, rc = rank % base, (rank // base) % base, rank // (base * base)
    else:
        na, nb, nc = tl.sum(left, 0), tl.sum(right, 0), tl.sum(both, 0)
        ra = tl.cumsum(left, 0)
        rb = tl.cumsum(right, 0)
        rc = tl.cumsum(both, 0)
    pos = tl.where(a, tl.where(b, na + rc, ra), na + nc + rb) - 1
    tl.store(ids + t * cap + pos, (tl.arange(0, 4096) << 4) | word, mask=word != 0)
    tl.store(sizes + t, na + nc + nb)
    tl.store(pairs + t, tl.minimum(na, nb))


@triton.jit
def _hier_attend(q, k, v, out, ids, sizes, pairs, cap, total, length, scale,
                 NP: tl.constexpr, PRIVATE_FIRST: tl.constexpr, RELOAD_Q: tl.constexpr,
                 FULL_BLOCKS: tl.constexpr, REMAT_Q_ADDR: tl.constexpr, order=None):
    t = tl.program_id(0)
    h = tl.program_id(1)
    m = tl.arange(0, 32)
    r = t * 4 + m // 8
    if order is not None:
        # Membership is indexed by execution slot. Q, causality and output
        # always use the original tail-relative row.
        r = tl.load(order + r)
    d = tl.arange(0, 256)
    off = ((r * 16 + h * 8 + m % 8) * 256)[:, None] + d[None, :]
    query = tl.load(q + off, mask=r[:, None] < total, other=0.)
    query = (query * scale * 1.4426950408).to(query.dtype)
    acc = tl.zeros((32, 256), tl.float32)
    norm = tl.zeros((32,), tl.float32)
    peak = tl.full((32,), -float("inf"), tl.float32)
    size = tl.load(sizes + t)
    # Whole rounds only. All shared blocks and unmatched private blocks
    # remain contiguous in [private, size - private) for the ordinary G4 loop.
    private = (tl.load(pairs + t) // (NP // 4)) * (NP // 4)
    for phase in tl.static_range(2):
        if (phase == 0) == PRIVATE_FIRST:
            # Preserve the FP32 online state across layouts, with no global merge.
            if RELOAD_Q:
                if REMAT_Q_ADDR:
                    # Recompute row addresses after G4 rather than keeping the
                    # first load's 16 address pairs live. Keep d vectorizable.
                    live = (private > 0) & (r < total)
                    late_r = tl.where(live, r, 0)
                    late_off = ((late_r * 16 + h * 8 + m % 8) * 256)[:, None] + d[None, :]
                    late = tl.load(q + late_off, mask=live[:, None], other=0.)
                else:
                    # V1 reloads Q but reuses the first load's addresses.
                    late = tl.load(q + off, mask=(private > 0) & (r[:, None] < total), other=0.)
                late = (late * scale * 1.4426950408).to(late.dtype)
                qi = tl.reshape(late, (2, 16, 256))
            else:
                qi = tl.reshape(query, (2, 16, 256))
            pacc = tl.reshape(acc, (2, 16, 256))
            pnorm = tl.reshape(norm, (2, 16))
            ppeak = tl.reshape(peak, (2, 16))
            for i in range(0, private, NP // 4):
                side = tl.arange(0, 2)
                lane = tl.arange(0, NP)
                slot = side[:, None] * (size - private) + i + lane[None, :] // 4
                ent = tl.load(ids + t * cap + slot).to(tl.int32) & 0xffff
                tok = 4 * (ent >> 4) + lane[None, :] % 4
                kv = ((tok * 2 + h) * 256)[:, :, None] + d[None, None, :]
                # Only complete private rounds, with IDs from the validated union.
                if FULL_BLOCKS:
                    keys = tl.load(k + kv)
                else:
                    keys = tl.load(k + kv, mask=tok[:, :, None] < length, other=0.)
                dot = tl.dot(qi, tl.permute(keys, (0, 2, 1)))
                u = tl.arange(0, 16)
                rowid = 2 * side[:, None] + u[None, :] // 8
                sel = ((ent[:, None, :] >> rowid[:, :, None]) & 1) != 0
                if order is not None:
                    positions = tl.reshape(r, (2, 16))
                else:
                    positions = t * 4 + rowid
                causal = tok[:, None, :] <= (length - total + positions)[:, :, None]
                scores = tl.where(sel & causal, dot, -float("inf"))
                nxt = tl.maximum(ppeak, tl.max(scores, 2))
                anchor = tl.where(nxt == -float("inf"), 0., nxt)
                alpha = tl.exp2(ppeak - anchor)
                prob = tl.exp2(scores - anchor[:, :, None])
                if FULL_BLOCKS:
                    values = tl.load(v + kv)
                else:
                    values = tl.load(v + kv, mask=tok[:, :, None] < length, other=0.)
                pacc = pacc * alpha[:, :, None]
                pacc = tl.dot(prob.to(values.dtype), values, pacc)
                pnorm = pnorm * alpha + tl.sum(prob, 2)
                ppeak = nxt
            acc = tl.reshape(pacc, (32, 256))
            norm = tl.reshape(pnorm, (32,))
            peak = tl.reshape(ppeak, (32,))
        else:
            lane2 = tl.arange(0, 32)
            for j in range(private, size - private, 8):
                slots = j + lane2 // 4
                word = tl.load(ids + t * cap + slots, mask=slots < size - private, other=0)
                entry = word.to(tl.int32) & 0xffff
                token = 4 * (entry >> 4) + lane2 % 4
                selected = ((entry[None, :] >> (m // 8)[:, None]) & 1) != 0
                keep = selected & (token[None, :] <= (length - total + r)[:, None])
                valid = slots < size - private
                if not FULL_BLOCKS:
                    valid = valid & (token < length)
                idx = ((token * 2 + h) * 256)[:, None] + d[None, :]
                key = tl.load(k + idx, mask=valid[:, None], other=0.)
                s = tl.where(keep, tl.dot(query, tl.trans(key)), -float("inf"))
                next_peak = tl.maximum(peak, tl.max(s, 1))
                ref = tl.where(next_peak == -float("inf"), 0., next_peak)
                a = tl.exp2(peak - ref)
                p = tl.exp2(s - ref[:, None])
                val = tl.load(v + idx, mask=valid[:, None], other=0.)
                acc = tl.dot(p.to(val.dtype), val, acc * a[:, None])
                norm = norm * a + tl.sum(p, 1)
                peak = next_peak
    result = acc / tl.where(norm > 0., norm, 1.)[:, None]
    tl.store(out + off, result, mask=r[:, None] < total)


class HierarchicalTail(UnionTail):
    """One CTA per four positions and KV head. columns=None isolates reordering."""

    def __init__(self, q, k, v, out, indices, scale, *, fused_scan=False):
        super().__init__(q, k, v, out, indices, scale, 4, packed=True)
        self.fused_scan = fused_scan
        self.order = None
        self.pairs = torch.empty_like(self.sizes)
        self.workspace_bytes += self.pairs.nbytes

    def pack(self):
        return _pack3[(self.tiles,)](self.bitmap, self.ids, self.sizes, self.pairs,
                                    self.stride, self.capacity, FUSED_SCAN=self.fused_scan,
                                    num_warps=4, num_stages=2)

    def attend(self, *, columns=16, private_first=True, warps=2, stages=2, reload_q=False,
               full_blocks=False, remat_q_addr=False):
        if remat_q_addr and not (reload_q and full_blocks):
            raise ValueError("V2 requires query reload and full blocks")
        if columns is None and not reload_q:
            return super().attend(full_blocks=full_blocks)
        if (reload_q or full_blocks) and (columns != 16 or private_first):
            raise ValueError("Query reload and full blocks require shared-first S16")
        if full_blocks and self.length % 4:
            raise ValueError("Full blocks require KV length divisible by four")
        if columns not in (16, 32):
            raise ValueError("Expected 16 or 32 private KV columns per pair")
        return _hier_attend[(self.tiles, 2)](
            self.q, self.k, self.v, self.out, self.ids, self.sizes, self.pairs,
            self.capacity, self.total, self.length, self.scale, NP=columns,
            PRIVATE_FIRST=private_first, RELOAD_Q=reload_q, FULL_BLOCKS=full_blocks,
            REMAT_Q_ADDR=remat_q_addr, order=self.order, num_warps=warps, num_stages=stages)

    def run(self, *, columns=16, private_first=True, warps=2, stages=2, reload_q=False,
            full_blocks=False, remat_q_addr=False):
        self.build()
        return self.attend(columns=columns, private_first=private_first, warps=warps, stages=stages,
                           reload_q=reload_q, full_blocks=full_blocks, remat_q_addr=remat_q_addr)

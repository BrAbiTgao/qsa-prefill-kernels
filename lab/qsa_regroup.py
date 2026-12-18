"""Opt-in exact W64/W128 greedy grouping for the single-request 16K V2 tail."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from qsa_hier import HierarchicalTail, _compact3
from qsa_union import _mark


@triton.jit
def _regroup(bitmap, order, W: tl.constexpr):
    # One CTA owns a whole window. Keep the candidate sets resident while
    # growing each union. The lowest unused original ID starts each quartet.
    start = tl.program_id(0) * W
    rows = tl.arange(0, W)
    col = tl.arange(0, 128)
    bits = bitmap + start * 128
    sets = tl.load(bits + rows[:, None] * 128 + col[None, :])
    free = tl.full((W,), True, tl.int1)
    for slot in tl.range(0, W, 4, num_stages=1):
        winner = tl.min(tl.where(free, rows, W), 0)
        tl.store(order + start + slot, start + winner)
        free = free & (rows != winner)
        union = tl.full((128,), 0, tl.int32)
        for j in tl.static_range(1, 4):
            union = union | tl.load(bits + winner * 128 + col)
            added = tl.sum(libdevice.popc(sets & ~union[None, :]), 1)
            # Lexicographic min (marginal width, original row) in one reduction.
            key = tl.where(free, added * W + rows, 0x7fffffff)
            winner = tl.min(key, 0) % W
            tl.store(order + start + slot + j, start + winner)
            free = free & (rows != winner)


@triton.jit
def _pack_ordered(bitmap, order, ids, sizes, pairs, cap):
    # Read the same row bitsets used in the search instead of re-gathering
    # the 2051-token lists and atomically marking a second bitmap.
    t = tl.program_id(0)
    col = tl.arange(0, 128)
    shifts = tl.arange(0, 32)
    fields = tl.full((128, 32), 0, tl.int32)
    for j in tl.static_range(4):
        row = tl.load(order + 4 * t + j)
        bits = tl.load(bitmap + row * 128 + col)
        fields = fields | (((bits[:, None] >> shifts[None, :]) & 1) << j)
    _compact3(tl.reshape(fields, (4096,)), t, ids, sizes, pairs, cap, True)


V2 = dict(private_first=False, reload_q=True, full_blocks=True, remat_q_addr=True)


class RegroupTail(HierarchicalTail):
    """Same workspace as V2 plus one tail-relative int32 ID per row."""

    def __init__(self, q, k, v, out, indices, scale, window):
        if window not in (64, 128) or len(k) != 16384 or len(q) != 14336:
            raise ValueError("Expected W64/W128 and one complete 16K QSA tail")
        super().__init__(q, k, v, out, indices, scale, fused_scan=True)
        self.window = window
        self.bitmap = self.bitmap.view(self.total, 128)
        self.order = indices.new_empty(self.total)
        self.workspace_bytes += self.order.nbytes

    def mark(self):
        self.bitmap.zero_()
        return _mark[(self.total,)](self.indices, self.bitmap, self.first, 128,
                                    G=1, PACKED=True, num_warps=4)

    def search(self):
        return _regroup[(self.total // self.window,)](
            self.bitmap, self.order, W=self.window, num_warps=self.window // 8,
            num_stages=1)

    def pack(self):
        return _pack_ordered[(self.tiles,)](
            self.bitmap, self.order, self.ids, self.sizes, self.pairs, self.capacity,
            num_warps=4, num_stages=2)

    def build(self, *, fixed=False):
        self.mark()
        if not fixed:
            self.search()
        self.pack()

    def attend(self):
        return super().attend(**V2)

    def run(self, *, fixed=False):
        self.build(fixed=fixed)
        return self.attend()

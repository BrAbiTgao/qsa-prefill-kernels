"""Opt-in exact W64/W128 greedy grouping for the single-request 16K V2 tail."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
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


def _checked(result):
    status, *values = result
    if status:
        raise RuntimeError(f"regroup_pack: {status}")
    return values[0] if values else None


def compile_regroup_pack(arch):
    """Compile the lab kernel without requiring a host C++ toolchain or a GPU."""
    from cuda.bindings import nvrtc

    path = Path(__file__).with_name("qsa_regroup_pack.cu")
    prog = _checked(nvrtc.nvrtcCreateProgram(path.read_bytes(), path.name.encode(), 0, [], []))
    try:
        opts = [f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17"]
        if nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]:
            log = bytearray(_checked(nvrtc.nvrtcGetProgramLogSize(prog)))
            _checked(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace"))
        cubin = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(prog)))
        _checked(nvrtc.nvrtcGetCUBIN(prog, cubin))
        return cubin
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


@lru_cache(maxsize=None)
def _load_regroup_pack(device):
    from cuda.bindings import driver

    major, minor = torch.cuda.get_device_capability(device)
    module = _checked(driver.cuModuleLoadData(compile_regroup_pack(major * 10 + minor)))
    func = _checked(driver.cuModuleGetFunction(module, b"regroup_pack"))
    return module, func


def regroup_pack(bitmap, order, ids, sizes, pairs):
    """Internal launch on validated 4096-bit rows, at most 513 live blocks each."""
    from cuda.bindings import driver

    n = order.numel()
    buffers = (bitmap, order, ids, sizes, pairs)
    if (not n or n % 64 or bitmap.shape != (n, 128) or bitmap.data_ptr() % 16
            or ids.shape != (n // 4, 2052) or sizes.numel() != n // 4 or pairs.numel() != n // 4
            or ids.dtype != torch.int16 or any(x.dtype != torch.int32 for x in (bitmap, order, sizes, pairs))
            or not bitmap.is_cuda or any(not x.is_contiguous() or x.device != bitmap.device for x in buffers)):
        raise ValueError("Invalid W64-G4 workspace")
    with torch.cuda.device(bitmap.device):
        _, func = _load_regroup_pack(bitmap.device)
        stream = torch.cuda.current_stream().cuda_stream
        args = tuple(x.data_ptr() for x in buffers) + (ids.shape[1],)
        types = (ctypes.c_void_p,) * 5 + (ctypes.c_int,)
        _checked(driver.cuLaunchKernel(func, n // 64, 1, 1, 256, 1, 1, 0, stream, (args, types), 0))


class RegroupTail(HierarchicalTail):
    """Same workspace as V2 plus one tail-relative int32 ID per row."""

    def __init__(self, q, k, v, out, indices, scale, window, *, fused=False):
        if fused and window != 64:
            raise ValueError("Fused search and packing requires W64")
        if window not in (64, 128) or len(k) != 16384 or len(q) != 14336:
            raise ValueError("Expected W64/W128 and one complete 16K QSA tail")
        super().__init__(q, k, v, out, indices, scale, fused_scan=True)
        self.window = window
        self.fused = fused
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

    def search_pack(self):
        if self.fused:
            return regroup_pack(self.bitmap, self.order, self.ids, self.sizes, self.pairs)
        self.search()
        self.pack()

    def build(self, *, fixed=False):
        self.mark()
        if fixed:
            self.pack()
        else:
            self.search_pack()

    def attend(self):
        return super().attend(**V2)

    def run(self, *, fixed=False):
        self.build(fixed=fixed)
        return self.attend()

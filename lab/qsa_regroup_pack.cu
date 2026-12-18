// One CTA per 64-query window. Each quartet uses the original V2 bucket
// order: left-only blocks, shared blocks, then right-only blocks.
using U = unsigned;
constexpr U ALL = 0xffffffffu;
constexpr U BASE = 1027;  // Each bucket is a subset of at most 2 * 513 blocks.

__device__ __forceinline__ U scan(U x, int lane) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        U value = __shfl_up_sync(ALL, x, delta);
        if (lane >= delta) x += value;
    }
    return x;
}

__device__ __forceinline__ void pack4(
        const U bits[][128], const U *rows, unsigned short *ids, int *size, int *pairs) {
    int lane = threadIdx.x & 31;
    U a[4], b[4], c[4], d[4], prefix[4];
    U total = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int word = i * 32 + lane;
        a[i] = bits[rows[0]][word];
        b[i] = bits[rows[1]][word];
        c[i] = bits[rows[2]][word];
        d[i] = bits[rows[3]][word];
        U x = a[i] | b[i], y = c[i] | d[i];
        U count = __popc(x & ~y) + BASE * (__popc(y & ~x) + BASE * __popc(x & y));
        U end = scan(count, lane);
        prefix[i] = total + end - count;
        total += __shfl_sync(ALL, end, 31);
    }
    U nl = total % BASE, nr = (total / BASE) % BASE, ns = total / (BASE * BASE);
    if (lane == 0) {
        *size = nl + ns + nr;
        *pairs = min(nl, nr);
    }
    // Each lane owns a word during the scan, then one bit during scatter.
    // All 32 lanes write contiguous positions within each live bucket.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        U pl = prefix[i] % BASE;
        U ps = nl + prefix[i] / (BASE * BASE);
        U pr = nl + ns + (prefix[i] / BASE) % BASE;
        #pragma unroll 8
        for (int w = 0; w < 32; ++w) {
            U p = __shfl_sync(ALL, a[i], w), q = __shfl_sync(ALL, b[i], w);
            U r = __shfl_sync(ALL, c[i], w), s = __shfl_sync(ALL, d[i], w);
            U x = p | q, y = r | s, bit = 1u << lane;
            U left = __shfl_sync(ALL, pl, w), shared = __shfl_sync(ALL, ps, w);
            U right = __shfl_sync(ALL, pr, w);
            U base = (x & bit) ? ((y & bit) ? shared : left) : right;
            U bucket = (x & bit) ? ((y & bit) ? x & y : x & ~y) : y & ~x;
            U pos = base + __popc(bucket & (bit - 1));
            U field = ((p >> lane) & 1) | (((q >> lane) & 1) << 1)
                    | (((r >> lane) & 1) << 2) | (((s >> lane) & 1) << 3);
            if (field) ids[pos] = (((i * 32 + w) * 32 + lane) << 4) | field;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) regroup_pack(
        const uint4 *bitmap, int *order, unsigned short *ids, int *sizes, int *pairs, int cap) {
    __shared__ __align__(16) U bits[64][128];
    __shared__ U chosen[64], best[48][8];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int start = blockIdx.x * 64;
    int row = tid / 4, part = tid % 4;
    // Four adjacent lanes cover a row. Keep the candidate in registers,
    // and broadcast each selected row from shared memory to all candidates.
    uint4 mine[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int word = i * 4 + part;
        mine[i] = bitmap[(start + row) * 32 + word];
        reinterpret_cast<uint4 *>(bits[row])[word] = mine[i];
    }
    __syncthreads();
    unsigned long long free = ~0ull;
    for (int g = 0; g < 16; ++g) {
        int winner = __ffsll(free) - 1;
        if (!tid) chosen[4 * g] = winner;
        free &= ~(1ull << winner);
        uint4 mask[8] = {};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            U cost = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 m = reinterpret_cast<const uint4 *>(bits[winner])[i * 4 + part];
                mask[i].x |= m.x;
                mask[i].y |= m.y;
                mask[i].z |= m.z;
                mask[i].w |= m.w;
                cost += __popc(mine[i].x & ~mask[i].x) + __popc(mine[i].y & ~mask[i].y)
                      + __popc(mine[i].z & ~mask[i].z) + __popc(mine[i].w & ~mask[i].w);
            }
            cost += __shfl_xor_sync(ALL, cost, 1);
            cost += __shfl_xor_sync(ALL, cost, 2);
            U key = (free & (1ull << row)) ? cost * 64 + row : ALL;
            U value = __reduce_min_sync(ALL, key);
            int step = 3 * g + j;
            if (!lane) best[step][warp] = value;
            // Each step has its own scratch row: no overwrite while another
            // warp still consumes the preceding reduction.
            __syncthreads();
            winner = __reduce_min_sync(ALL, best[step][lane & 7]) & 63;
            if (!tid) chosen[4 * g + j + 1] = winner;
            free &= ~(1ull << winner);
        }
    }
    __syncthreads();
    if (tid < 64) order[start + tid] = start + chosen[tid];
    for (int g = warp; g < 16; g += 8) {
        int tile = start / 4 + g;
        pack4(bits, chosen + 4 * g, ids + tile * cap, sizes + tile, pairs + tile);
    }
}

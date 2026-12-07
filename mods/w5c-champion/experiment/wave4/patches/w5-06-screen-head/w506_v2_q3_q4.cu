
// W5-06-Q3 (3-bit group-64, 206.6 MB) and W5-06-Q4 (INT4 symmetric group-64 absmax, 270.2 MB)
// Pure CUDA C ABI shared library: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 + global-union BF16 vrescore.
// 100% CUDA-graph safe, zero PyTorch C++ ABI coupling, works on SM89 / SM120 / SM121a.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace w506_v2 {

constexpr int N_IN = 2048;
constexpr int NB = N_IN / 32;        // 64 k=32 slices per row
constexpr int NG64 = N_IN / 64;      // 32 groups of 64 per row
constexpr int NW64 = NG64 / 4;       // 8 groups of 64 per warp
constexpr int VHIST = 1024;
constexpr float VBIN = 8.0f;
constexpr int VMAXCOLS = 32;
constexpr int VLIST = 2048;

struct alignas(16) X81 {
    half2 ds;
    int8_t qs[32];
};

struct alignas(16) VScratch {
    unsigned hist[VMAXCOLS][VHIST];
    float thr[VMAXCOLS];
    float xdd[NB][VMAXCOLS];
    float xs[NB][VMAXCOLS];
    X81 x_q81[VMAXCOLS * NB];
    unsigned done_score;
    unsigned total_union_rows;
    unsigned aborted;
};

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void quant_x_bf16_to_q81_kernel(
    const __nv_bfloat16* __restrict__ x, int nc, VScratch* __restrict__ vs) {
    const int c = (int)blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = (int)blockIdx.y * 4 + warp;
    if (c >= nc || g >= NB) return;

    const float v = __bfloat162float(x[(size_t)c * N_IN + g * 32 + lane]);
    const float amax = warp_max(fabsf(v));
    const __half dh = __float2half(amax / 127.0f);
    const float d = __half2float(dh);
    int q = 0;
    if (d > 0.0f) {
        const float mag = floorf(fabsf(v) / d + 0.5f);
        q = min(127, max(-127, (int)copysignf(mag, v)));
    }
    const int qsum = warp_sum_int(q);

    X81* dst = &vs->x_q81[c * NB + g];
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __halves2half2(dh, __float2half(0.0f));
        vs->xdd[g][c] = d;
        vs->xs[g][c] = d * (float)qsum;
        if (c == 0 && g == 0) {
            vs->total_union_rows = 0u;
            vs->aborted = 0u;
        }
    }
}

// ============================================================================
// W5-06-Q4: INT4 symmetric group-64 absmax proxy (q in -7..+7, u = q + 7 in 0..14)
// Layout: wq4 [n_tiles, 32 (g64), 2 (half), 32 (lane)] of uint4  (256 MB)
//         sc4 [n_tiles, 32 (g64), 32 (lane)] of uint16_t (fp16)   (16 MB) -> Total 270.17 MB
// ============================================================================
__global__ void pack_q4_g64_kernel(
    const __nv_bfloat16* __restrict__ head,
    int n_rows,
    uint4* __restrict__ wq4,
    uint16_t* __restrict__ sc4) {
    const int row = (int)blockIdx.x;
    const int g64 = (int)threadIdx.x;  // 0..31
    const int n_tiles = (n_rows + 31) / 32;
    if (row >= n_tiles * 32 || g64 >= NG64) return;

    const int tile = row >> 5;
    const int lane = row & 31;
    uint4* wd0 = wq4 + (((size_t)tile * NG64 + g64) * 2 + 0) * 32 + lane;
    uint4* wd1 = wq4 + (((size_t)tile * NG64 + g64) * 2 + 1) * 32 + lane;
    uint16_t* sd = sc4 + ((size_t)tile * NG64 + g64) * 32 + lane;

    if (row >= n_rows) {
        *wd0 = make_uint4(0u, 0u, 0u, 0u);
        *wd1 = make_uint4(0u, 0u, 0u, 0u);
        *sd = 0u;
        return;
    }

    float w[64];
    const uint4* src = reinterpret_cast<const uint4*>(head + (size_t)row * N_IN + g64 * 64);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4 v = src[k];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        w[k * 8 + 0] = f0.x; w[k * 8 + 1] = f0.y;
        w[k * 8 + 2] = f1.x; w[k * 8 + 3] = f1.y;
        w[k * 8 + 4] = f2.x; w[k * 8 + 5] = f2.y;
        w[k * 8 + 6] = f3.x; w[k * 8 + 7] = f3.y;
    }

    float amax = 1e-9f;
#pragma unroll
    for (int l = 0; l < 64; ++l) amax = fmaxf(amax, fabsf(w[l]));
    const __half hs = __float2half(amax / 7.0f);
    const float sh = fmaxf(__half2float(hs), 1e-30f);
    const float inv_sh = 1.0f / sh;

    uint4 out_v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t words[4] = {0u, 0u, 0u, 0u};  // x=(c0,t01), y=(c0,t23), z=(c1,t01), w=(c1,t23)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const float val = w[h * 32 + c * 16 + 4 * ii + bb];
                    const int q = min(7, max(-7, (int)rintf(val * inv_sh)));
                    const uint32_t u = (uint32_t)(q + 7);
                    const int widx = c * 2 + (ii >> 1);
                    const int shift = 8 * bb + (ii & 1) * 4;
                    words[widx] |= (u << shift);
                }
            }
        }
        out_v[h] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    *wd0 = out_v[0];
    *wd1 = out_v[1];
    *sd = __half_as_ushort(hs);
}

template <int NG, bool OUT_BF16>
__global__ void __launch_bounds__(128) vscore_q4_mma_kernel(
    const uint4* __restrict__ wq4,
    const uint16_t* __restrict__ sc4,
    void* __restrict__ y_raw,
    int nc,
    int n_rows,
    int keep,
    float delta,
    VScratch* __restrict__ vs) {
    constexpr int NC_MAX = NG * 8;
    __shared__ __align__(16) float xs[NB][NC_MAX];
    __shared__ __align__(16) float xdd[NB][NC_MAX];
    __shared__ float red[4][NC_MAX][32];
    __shared__ bool last;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = (n_rows + 31) / 32;

    for (int i = tid; i < NB * NC_MAX; i += 128) {
        const int b = i / NC_MAX;
        const int c = i - b * NC_MAX;
        if (c < nc) {
            xdd[b][c] = vs->xdd[b][c];
            xs[b][c] = vs->xs[b][c];
        } else {
            xdd[b][c] = 0.0f;
            xs[b][c] = 0.0f;
        }
    }
    __syncthreads();

    const int r = lane >> 2;
    const int t = lane & 3;
    const int t_hi = t >> 1;
    const int t_sh = (t & 1) << 2;
    const float ninf = __int_as_float(0xff800000);
    const X81* x_q81 = vs->x_q81;

    for (int tile = (int)blockIdx.x; tile < n_tiles; tile += (int)gridDim.x) {
        float acc[NG][2][2][2];
#pragma unroll
        for (int cg = 0; cg < NG; ++cg)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[cg][mi][i][0] = acc[cg][mi][i][1] = 0.0f;

        // Stream 1 group of 64 at a time -> keeps register count LOW even at NG=4!
        const size_t tile_g_base = (size_t)tile * NG64 + warp * NW64;
        uint4 w0_cur = __ldcs(wq4 + (tile_g_base * 2 + 0) * 32 + lane);
        uint4 w1_cur = __ldcs(wq4 + (tile_g_base * 2 + 1) * 32 + lane);
        uint16_t s_cur = __ldcs(sc4 + tile_g_base * 32 + lane);

#pragma unroll 1
        for (int j = 0; j < NW64; ++j) {
            const int g64 = warp * NW64 + j;
            uint4 w0_nxt, w1_nxt;
            uint16_t s_nxt = 0u;
            if (j + 1 < NW64) {
                const size_t nxt_g = tile_g_base + (size_t)(j + 1);
                w0_nxt = __ldcs(wq4 + (nxt_g * 2 + 0) * 32 + lane);
                w1_nxt = __ldcs(wq4 + (nxt_g * 2 + 1) * 32 + lane);
                s_nxt = __ldcs(sc4 + nxt_g * 32 + lane);
            }

            float sg[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int src = 16 * mi + 8 * i + r;
                    const uint32_t sw = __shfl_sync(0xffffffffu, (uint32_t)s_cur, src);
                    sg[mi][i] = __half2float(__ushort_as_half((unsigned short)sw));
                }

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * g64 + h;
                const uint4 wv = h ? w1_cur : w0_cur;
                uint32_t a[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t vx = __shfl_sync(0xffffffffu, wv.x, src);
                        const uint32_t vy = __shfl_sync(0xffffffffu, wv.y, src);
                        const uint32_t vz = __shfl_sync(0xffffffffu, wv.z, src);
                        const uint32_t vw = __shfl_sync(0xffffffffu, wv.w, src);
                        const uint32_t p0 = t_hi ? vy : vx;
                        const uint32_t p1 = t_hi ? vw : vz;
                        a[mi][i]     = (p0 >> t_sh) & 0x0f0f0f0fu;
                        a[mi][2 + i] = (p1 >> t_sh) & 0x0f0f0f0fu;
                    }

#pragma unroll
                for (int cg = 0; cg < NG; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int* q = reinterpret_cast<const int*>(x_q81[col * NB + g].qs);
                        bw0 = __ldg(q + t);
                        bw1 = __ldg(q + 4 + t);
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                              "r"(bw0), "r"(bw1));
                        acc[cg][mi][0][0] += sg[mi][0] * (dd.x * (float)d0 - 7.0f * xx.x);
                        acc[cg][mi][0][1] += sg[mi][0] * (dd.y * (float)d1 - 7.0f * xx.y);
                        acc[cg][mi][1][0] += sg[mi][1] * (dd.x * (float)d2 - 7.0f * xx.x);
                        acc[cg][mi][1][1] += sg[mi][1] * (dd.y * (float)d3 - 7.0f * xx.y);
                    }
                }
            }
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            s_cur = s_nxt;
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                    for (int cg = 0; cg < NG; ++cg)
                        red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi][i][cc];
        __syncthreads();

        const int row = tile * 32 + lane;
        for (int c = warp; c < nc; c += 4) {
            const float v = ((red[0][c][lane] + red[1][c][lane]) + red[2][c][lane]) + red[3][c][lane];
            if (row < n_rows) {
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__nv_bfloat16*>(y_raw)[(size_t)c * n_rows + row] = __float2bfloat16(v);
                } else {
                    reinterpret_cast<float*>(y_raw)[(size_t)c * n_rows + row] = v;
                }
            }
            float tm = row < n_rows ? v : ninf;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            if (lane == 0 && tm > ninf) {
                const int bin = min(VHIST - 1, max(0, (int)floorf(tm * VBIN) + VHIST / 2));
                atomicAdd(&vs->hist[c][bin], 1u);
            }
        }
        __syncthreads();
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    const unsigned keep_u = (unsigned)max(1, keep);
    for (int c = warp; c < nc; c += 4) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int hrow = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i) {
            if (hrow < 0) {
                if (run + tot[i] >= keep_u) { hrow = i; row_v = v[i]; }
                else run += tot[i];
            }
        }
        int bin = -1;
        if (hrow >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= keep_u);
            bin = hrow * 32 + 31 - __clz((int)m);
        }
        if (lane == 0) {
            vs->thr[c] = bin > 0 ? (float)(bin - VHIST / 2) / VBIN - delta : ninf;
        }
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

// ============================================================================
// W5-06-Q3: 3-bit group-64 proxy (8 levels -3.5..+3.5, 6-step LS + UNSHRINK)
// Layout: wq_lo [n_tiles, 32 (g64), 32 (lane)] of uint4  (127.14 MB)
//         wq_hi [n_tiles, 32 (g64), 32 (lane)] of uint2  ( 63.57 MB)
//         sc3   [n_tiles, 32 (g64), 32 (lane)] of uint16 ( 15.89 MB) -> Total 206.60 MB
// ============================================================================
__device__ __forceinline__ int qlevel3(float w, float sh) {
    return min(7, max(0, (int)floorf(w / sh + 4.0f)));
}

__global__ void pack_q3_g64_kernel(
    const __nv_bfloat16* __restrict__ head,
    int n_rows,
    uint4* __restrict__ wq_lo,
    uint2* __restrict__ wq_hi,
    uint16_t* __restrict__ sc3) {
    const int row = (int)blockIdx.x;
    const int g64 = (int)threadIdx.x;  // 0..31
    const int n_tiles = (n_rows + 31) / 32;
    if (row >= n_tiles * 32 || g64 >= NG64) return;

    const int tile = row >> 5;
    const int lane = row & 31;
    const size_t idx = ((size_t)tile * NG64 + g64) * 32 + lane;
    if (row >= n_rows) {
        wq_lo[idx] = make_uint4(0u, 0u, 0u, 0u);
        wq_hi[idx] = make_uint2(0u, 0u);
        sc3[idx] = 0u;
        return;
    }

    float w[64];
    const uint4* src = reinterpret_cast<const uint4*>(head + (size_t)row * N_IN + g64 * 64);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4 v = src[k];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        w[k * 8 + 0] = f0.x; w[k * 8 + 1] = f0.y;
        w[k * 8 + 2] = f1.x; w[k * 8 + 3] = f1.y;
        w[k * 8 + 4] = f2.x; w[k * 8 + 5] = f2.y;
        w[k * 8 + 6] = f3.x; w[k * 8 + 7] = f3.y;
    }

    float amax = 1e-9f;
#pragma unroll
    for (int l = 0; l < 64; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax / 3.5f, best_e = INFINITY;
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 3.5f * (1.0f - 0.06f * (float)t);
        const float sh = fmaxf(__half2float(__float2half(s)), 1e-30f);
        float e = 0.0f;
#pragma unroll
        for (int l = 0; l < 64; ++l) {
            const float r = ((float)qlevel3(w[l], sh) - 3.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    __half hs = __float2half(best_s);
    const float sh = fmaxf(__half2float(hs), 1e-30f);

    float ww = 0.0f, wr = 0.0f;
#pragma unroll
    for (int l = 0; l < 64; ++l) {
        const float r = ((float)qlevel3(w[l], sh) - 3.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));

    uint32_t lo[4] = {0u, 0u, 0u, 0u};
    uint32_t hi[2] = {0u, 0u};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const uint32_t lvl = (uint32_t)qlevel3(w[h * 32 + c * 16 + 4 * ii + bb], sh);
                    lo[h * 2 + c] |= (lvl & 3u) << (8 * bb + 2 * ii);
                    hi[h] |= ((lvl >> 2) & 1u) << (8 * bb + 4 * c + ii);
                }
            }
        }
    }
    wq_lo[idx] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    wq_hi[idx] = make_uint2(hi[0], hi[1]);
    sc3[idx] = __half_as_ushort(hs);
}

template <int NG, bool OUT_BF16>
__global__ void __launch_bounds__(128) vscore_q3_mma_kernel(
    const uint4* __restrict__ wq_lo,
    const uint2* __restrict__ wq_hi,
    const uint16_t* __restrict__ sc3,
    void* __restrict__ y_raw,
    int nc,
    int n_rows,
    int keep,
    float delta,
    VScratch* __restrict__ vs) {
    constexpr int NC_MAX = NG * 8;
    __shared__ __align__(16) float xs[NB][NC_MAX];
    __shared__ __align__(16) float xdd[NB][NC_MAX];
    __shared__ float red[4][NC_MAX][32];
    __shared__ bool last;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = (n_rows + 31) / 32;

    for (int i = tid; i < NB * NC_MAX; i += 128) {
        const int b = i / NC_MAX;
        const int c = i - b * NC_MAX;
        if (c < nc) {
            xdd[b][c] = vs->xdd[b][c];
            xs[b][c] = vs->xs[b][c];
        } else {
            xdd[b][c] = 0.0f;
            xs[b][c] = 0.0f;
        }
    }
    __syncthreads();

    const int r = lane >> 2;
    const int t = lane & 3;
    const float ninf = __int_as_float(0xff800000);
    const X81* x_q81 = vs->x_q81;

    for (int tile = (int)blockIdx.x; tile < n_tiles; tile += (int)gridDim.x) {
        float acc[NG][2][2][2];
#pragma unroll
        for (int cg = 0; cg < NG; ++cg)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[cg][mi][i][0] = acc[cg][mi][i][1] = 0.0f;

        const size_t tile_g_base = (size_t)tile * NG64 + warp * NW64;
        uint4 lo_cur = __ldcs(wq_lo + tile_g_base * 32 + lane);
        uint2 hi_cur = __ldcs(wq_hi + tile_g_base * 32 + lane);
        uint16_t s_cur = __ldcs(sc3 + tile_g_base * 32 + lane);

#pragma unroll 1
        for (int j = 0; j < NW64; ++j) {
            const int g64 = warp * NW64 + j;
            uint4 lo_nxt;
            uint2 hi_nxt;
            uint16_t s_nxt = 0u;
            if (j + 1 < NW64) {
                const size_t nxt_g = tile_g_base + (size_t)(j + 1);
                lo_nxt = __ldcs(wq_lo + nxt_g * 32 + lane);
                hi_nxt = __ldcs(wq_hi + nxt_g * 32 + lane);
                s_nxt = __ldcs(sc3 + nxt_g * 32 + lane);
            }

            float sg[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int src = 16 * mi + 8 * i + r;
                    const uint32_t sw = __shfl_sync(0xffffffffu, (uint32_t)s_cur, src);
                    sg[mi][i] = __half2float(__ushort_as_half((unsigned short)sw));
                }

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * g64 + h;
                const uint32_t wa = h ? lo_cur.z : lo_cur.x;
                const uint32_t wb = h ? lo_cur.w : lo_cur.y;
                const uint32_t wh = h ? hi_cur.y : hi_cur.x;
                uint32_t a[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src);
                        const uint32_t v1 = __shfl_sync(0xffffffffu, wb, src);
                        const uint32_t vh = __shfl_sync(0xffffffffu, wh, src);
                        a[mi][i]     = ((v0 >> (2 * t)) & 0x03030303u) | (((vh >> t) & 0x01010101u) << 2);
                        a[mi][2 + i] = ((v1 >> (2 * t)) & 0x03030303u) | (((vh >> (4 + t)) & 0x01010101u) << 2);
                    }

#pragma unroll
                for (int cg = 0; cg < NG; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int* q = reinterpret_cast<const int*>(x_q81[col * NB + g].qs);
                        bw0 = __ldg(q + t);
                        bw1 = __ldg(q + 4 + t);
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                              "r"(bw0), "r"(bw1));
                        acc[cg][mi][0][0] += sg[mi][0] * (dd.x * (float)d0 - 3.5f * xx.x);
                        acc[cg][mi][0][1] += sg[mi][0] * (dd.y * (float)d1 - 3.5f * xx.y);
                        acc[cg][mi][1][0] += sg[mi][1] * (dd.x * (float)d2 - 3.5f * xx.x);
                        acc[cg][mi][1][1] += sg[mi][1] * (dd.y * (float)d3 - 3.5f * xx.y);
                    }
                }
            }
            lo_cur = lo_nxt;
            hi_cur = hi_nxt;
            s_cur = s_nxt;
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                    for (int cg = 0; cg < NG; ++cg)
                        red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi][i][cc];
        __syncthreads();

        const int row = tile * 32 + lane;
        for (int c = warp; c < nc; c += 4) {
            const float v = ((red[0][c][lane] + red[1][c][lane]) + red[2][c][lane]) + red[3][c][lane];
            if (row < n_rows) {
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__nv_bfloat16*>(y_raw)[(size_t)c * n_rows + row] = __float2bfloat16(v);
                } else {
                    reinterpret_cast<float*>(y_raw)[(size_t)c * n_rows + row] = v;
                }
            }
            float tm = row < n_rows ? v : ninf;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            if (lane == 0 && tm > ninf) {
                const int bin = min(VHIST - 1, max(0, (int)floorf(tm * VBIN) + VHIST / 2));
                atomicAdd(&vs->hist[c][bin], 1u);
            }
        }
        __syncthreads();
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    const unsigned keep_u = (unsigned)max(1, keep);
    for (int c = warp; c < nc; c += 4) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int hrow = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i) {
            if (hrow < 0) {
                if (run + tot[i] >= keep_u) { hrow = i; row_v = v[i]; }
                else run += tot[i];
            }
        }
        int bin = -1;
        if (hrow >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= keep_u);
            bin = hrow * 32 + 31 - __clz((int)m);
        }
        if (lane == 0) {
            vs->thr[c] = bin > 0 ? (float)(bin - VHIST / 2) / VBIN - delta : ninf;
        }
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

__device__ __forceinline__ float dot_uint4_bf16(uint4 wv, uint4 xv) {
    const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    float s = wf0.x * xf0.x;
    s = fmaf(wf0.y, xf0.y, s);
    s = fmaf(wf1.x, xf1.x, s);
    s = fmaf(wf1.y, xf1.y, s);
    s = fmaf(wf2.x, xf2.x, s);
    s = fmaf(wf2.y, xf2.y, s);
    s = fmaf(wf3.x, xf3.x, s);
    s = fmaf(wf3.y, xf3.y, s);
    return s;
}

template <bool OUT_BF16, bool COUNT_UNION>
__global__ void __launch_bounds__(256) bf16_vrescore_global_kernel(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ x,
    void* __restrict__ y_raw,
    int n_rows,
    int nc,
    VScratch* __restrict__ vs) {
    __shared__ uint32_t list_row[VLIST];
    __shared__ uint32_t list_mask[VLIST];
    __shared__ float thr_s[32];
    __shared__ unsigned count;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < nc) {
        thr_s[tid] = __ldcg(&vs->thr[tid]) - (OUT_BF16 ? 0.25f : 0.0f);
    }
    if (tid == 0) count = 0u;
    __syncthreads();

    const int n4 = n_rows >> 2;
    constexpr int step = 256;
    for (int r4_base = (int)blockIdx.x * step; r4_base < n4; r4_base += (int)gridDim.x * step) {
        const int r4 = r4_base + tid;
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        if (r4 < n4) {
            for (int b = 0; b < nc; ++b) {
                const float th = thr_s[b];
                const uint32_t bit = 1u << b;
                if constexpr (OUT_BF16) {
                    const uint2 raw = __ldcg(
                        reinterpret_cast<const uint2*>(
                            reinterpret_cast<const __nv_bfloat16*>(y_raw) + (size_t)b * n_rows) + r4);
                    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                    if (f01.x >= th) m0 |= bit;
                    if (f01.y >= th) m1 |= bit;
                    if (f23.x >= th) m2 |= bit;
                    if (f23.y >= th) m3 |= bit;
                } else {
                    const float4 fv = __ldcg(
                        reinterpret_cast<const float4*>(
                            reinterpret_cast<const float*>(y_raw) + (size_t)b * n_rows) + r4);
                    if (fv.x >= th) m0 |= bit;
                    if (fv.y >= th) m1 |= bit;
                    if (fv.z >= th) m2 |= bit;
                    if (fv.w >= th) m3 |= bit;
                }
            }
        }

        const int cnt = (m0 != 0u) + (m1 != 0u) + (m2 != 0u) + (m3 != 0u);
        int pre = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;
        if (wtot > 0) {
            unsigned base = 0u;
            if (lane == 31) base = atomicAdd(&count, (unsigned)wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = (base + (unsigned)wtot) > (unsigned)(VLIST - 4 * step);
            base += (unsigned)(pre - cnt);
            const uint32_t row0 = (uint32_t)(4 * r4);
            if (m0) { list_row[base] = row0 + 0u; list_mask[base] = m0; base++; }
            if (m1) { list_row[base] = row0 + 1u; list_mask[base] = m1; base++; }
            if (m2) { list_row[base] = row0 + 2u; list_mask[base] = m2; base++; }
            if (m3) { list_row[base] = row0 + 3u; list_mask[base] = m3; base++; }
        }

        if (__syncthreads_or(full) || (r4_base + (int)gridDim.x * step >= n4)) {
            const unsigned n = count;
            if (n > 0u) {
                if constexpr (COUNT_UNION) {
                    if (tid == 0) atomicAdd(&vs->total_union_rows, n);
                }
                constexpr int NWARPS = 8;
                for (unsigned idx = (unsigned)warp; idx < n; idx += NWARPS) {
                    const int row = (int)list_row[idx];
                    uint32_t mask = list_mask[idx];
                    const uint4* wptr = reinterpret_cast<const uint4*>(head + (size_t)row * N_IN);
                    uint4 wreg[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        wreg[k] = __ldcs(wptr + k * 32 + lane);
                    }
                    while (mask) {
                        const int b = __ffs((int)mask) - 1;
                        mask &= (mask - 1u);
                        const uint4* xptr = reinterpret_cast<const uint4*>(x + (size_t)b * N_IN);
                        float acc = 0.0f;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc += dot_uint4_bf16(wreg[k], __ldg(xptr + k * 32 + lane));
                        }
                        acc = warp_sum(acc);
                        if (lane == 0) {
                            const size_t out_idx = (size_t)b * n_rows + row;
                            if constexpr (OUT_BF16) {
                                reinterpret_cast<__nv_bfloat16*>(y_raw)[out_idx] = __float2bfloat16(acc);
                            } else {
                                reinterpret_cast<float*>(y_raw)[out_idx] = acc;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) count = 0u;
            __syncthreads();
        }
    }
}

static int get_sms() {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 48;
    }
    return sms;
}

template <typename K>
static int get_grid(K kern, int n_rows) {
    int per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 128, 0);
    int gm = get_sms() * (per_sm > 0 ? per_sm : 1);
    const int n_tiles = (n_rows + 31) / 32;
    return n_tiles < gm ? n_tiles : gm;
}

}  // namespace w506_v2

extern "C" {

int64_t v2_scratch_bytes() { return (int64_t)sizeof(w506_v2::VScratch); }

int v2_pack_q4(const void* head_bf16, int n_rows, void* wq4, void* sc4, void* stream_raw) {
    const int n_tiles = (n_rows + 31) / 32;
    w506_v2::pack_q4_g64_kernel<<<(unsigned)(n_tiles * 32), w506_v2::NG64, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
        reinterpret_cast<const __nv_bfloat16*>(head_bf16), n_rows,
        reinterpret_cast<uint4*>(wq4), reinterpret_cast<uint16_t*>(sc4));
    return (int)cudaGetLastError();
}

int v2_pack_q3(const void* head_bf16, int n_rows, void* wq_lo, void* wq_hi, void* sc3, void* stream_raw) {
    const int n_tiles = (n_rows + 31) / 32;
    w506_v2::pack_q3_g64_kernel<<<(unsigned)(n_tiles * 32), w506_v2::NG64, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
        reinterpret_cast<const __nv_bfloat16*>(head_bf16), n_rows,
        reinterpret_cast<uint4*>(wq_lo), reinterpret_cast<uint2*>(wq_hi), reinterpret_cast<uint16_t*>(sc3));
    return (int)cudaGetLastError();
}

int v2_forward_q4(
    const void* x_bf16, const void* head_bf16, const void* wq4, const void* sc4,
    void* scratch, void* out, int nc, int n_rows, int keep, float delta, int track_stats, void* stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* hp = reinterpret_cast<const __nv_bfloat16*>(head_bf16);
    auto* wp = reinterpret_cast<const uint4*>(wq4);
    auto* sp = reinterpret_cast<const uint16_t*>(sc4);
    auto* vs = reinterpret_cast<w506_v2::VScratch*>(scratch);

    w506_v2::quant_x_bf16_to_q81_kernel<<<dim3((unsigned)nc, 16), 128, 0, stream>>>(xp, nc, vs);
    if (nc <= 8)
        w506_v2::vscore_q4_mma_kernel<1, true><<<w506_v2::get_grid(w506_v2::vscore_q4_mma_kernel<1, true>, n_rows), 128, 0, stream>>>(wp, sp, out, nc, n_rows, keep, delta, vs);
    else if (nc <= 16)
        w506_v2::vscore_q4_mma_kernel<2, true><<<w506_v2::get_grid(w506_v2::vscore_q4_mma_kernel<2, true>, n_rows), 128, 0, stream>>>(wp, sp, out, nc, n_rows, keep, delta, vs);
    else if (nc <= 24)
        w506_v2::vscore_q4_mma_kernel<3, true><<<w506_v2::get_grid(w506_v2::vscore_q4_mma_kernel<3, true>, n_rows), 128, 0, stream>>>(wp, sp, out, nc, n_rows, keep, delta, vs);
    else
        w506_v2::vscore_q4_mma_kernel<4, true><<<w506_v2::get_grid(w506_v2::vscore_q4_mma_kernel<4, true>, n_rows), 128, 0, stream>>>(wp, sp, out, nc, n_rows, keep, delta, vs);

    const int gx = w506_v2::get_sms() * 2;
    if (track_stats)
        w506_v2::bf16_vrescore_global_kernel<true, true><<<(unsigned)gx, 256, 0, stream>>>(hp, xp, out, n_rows, nc, vs);
    else
        w506_v2::bf16_vrescore_global_kernel<true, false><<<(unsigned)gx, 256, 0, stream>>>(hp, xp, out, n_rows, nc, vs);
    return (int)cudaGetLastError();
}

int v2_forward_q3(
    const void* x_bf16, const void* head_bf16, const void* wq_lo, const void* wq_hi, const void* sc3,
    void* scratch, void* out, int nc, int n_rows, int keep, float delta, int track_stats, void* stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* hp = reinterpret_cast<const __nv_bfloat16*>(head_bf16);
    auto* wlp = reinterpret_cast<const uint4*>(wq_lo);
    auto* whp = reinterpret_cast<const uint2*>(wq_hi);
    auto* sp = reinterpret_cast<const uint16_t*>(sc3);
    auto* vs = reinterpret_cast<w506_v2::VScratch*>(scratch);

    w506_v2::quant_x_bf16_to_q81_kernel<<<dim3((unsigned)nc, 16), 128, 0, stream>>>(xp, nc, vs);
    if (nc <= 8)
        w506_v2::vscore_q3_mma_kernel<1, true><<<w506_v2::get_grid(w506_v2::vscore_q3_mma_kernel<1, true>, n_rows), 128, 0, stream>>>(wlp, whp, sp, out, nc, n_rows, keep, delta, vs);
    else if (nc <= 16)
        w506_v2::vscore_q3_mma_kernel<2, true><<<w506_v2::get_grid(w506_v2::vscore_q3_mma_kernel<2, true>, n_rows), 128, 0, stream>>>(wlp, whp, sp, out, nc, n_rows, keep, delta, vs);
    else if (nc <= 24)
        w506_v2::vscore_q3_mma_kernel<3, true><<<w506_v2::get_grid(w506_v2::vscore_q3_mma_kernel<3, true>, n_rows), 128, 0, stream>>>(wlp, whp, sp, out, nc, n_rows, keep, delta, vs);
    else
        w506_v2::vscore_q3_mma_kernel<4, true><<<w506_v2::get_grid(w506_v2::vscore_q3_mma_kernel<4, true>, n_rows), 128, 0, stream>>>(wlp, whp, sp, out, nc, n_rows, keep, delta, vs);

    const int gx = w506_v2::get_sms() * 2;
    if (track_stats)
        w506_v2::bf16_vrescore_global_kernel<true, true><<<(unsigned)gx, 256, 0, stream>>>(hp, xp, out, n_rows, nc, vs);
    else
        w506_v2::bf16_vrescore_global_kernel<true, false><<<(unsigned)gx, 256, 0, stream>>>(hp, xp, out, n_rows, nc, vs);
    return (int)cudaGetLastError();
}

void v2_read_stats(void* scratch, uint32_t* out_union_rows) {
    auto* vs = reinterpret_cast<w506_v2::VScratch*>(scratch);
    cudaMemcpy(out_union_rows, &vs->total_union_rows, sizeof(uint32_t), cudaMemcpyDeviceToHost);
}

}  // extern "C"

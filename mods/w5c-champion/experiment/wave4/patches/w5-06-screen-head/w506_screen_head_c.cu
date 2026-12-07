// W5-06: SM121a 2-bit proxy screened verify lm_head (Emerald MIT vscore_mma + union-row BF16 vrescore)
// Pure CUDA C ABI shared library -> zero PyTorch C++ ABI coupling, 2-second nvcc rebuild, 100% CUDA-graph safe.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace w506 {

constexpr int N_IN = 2048;
constexpr int NB = N_IN / 32;       // 64 groups per row
constexpr int KNW4 = N_IN / 64;     // 32 uint4 words per row
constexpr int NW = KNW4 / 4;        // 8 uint4 words per warp
constexpr int VHIST = 1024;
constexpr float VBIN = 8.0f;
constexpr int VMAXCOLS = 32;
constexpr int VLIST = 2048;
constexpr int VRESCORE_THREADS = 256;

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

__device__ __forceinline__ int qlevel(float w, float sh) {
    return min(3, max(0, (int)floorf(w / sh + 2.0f)));
}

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

__global__ void pack_bf16_proxy_kernel(
    const __nv_bfloat16* __restrict__ head,
    int n_rows,
    uint4* __restrict__ wq,
    uint16_t* __restrict__ sc) {
    const int row = (int)blockIdx.x;
    const int g = (int)threadIdx.x;
    const int n_tiles = (n_rows + 31) / 32;
    if (row >= n_tiles * 32 || g >= NB) return;

    const int tile = row >> 5;
    const int lane = row & 31;
    const int w4 = g >> 1;
    const int h = g & 1;
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t)tile * KNW4 + w4) * 32 + lane) * 4 + 2 * h;
    uint16_t* sd = sc + (((size_t)tile * KNW4 + w4) * 32 + lane) * 2 + h;

    if (row >= n_rows) {
        wd[0] = 0u;
        wd[1] = 0u;
        *sd = 0u;
        return;
    }

    float w[32];
    const uint4* src = reinterpret_cast<const uint4*>(head + (size_t)row * N_IN + g * 32);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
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
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float)t);
        const float sh = fmaxf(__half2float(__float2half(s)), 1e-30f);
        float e = 0.0f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float r = ((float)qlevel(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    __half hs = __float2half(best_s);
    const float sh = fmaxf(__half2float(hs), 1e-30f);

    float ww = 0.0f, wr = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const float r = ((float)qlevel(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));

    uint32_t words[2] = {0u, 0u};
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int ii = 0; ii < 4; ++ii)
#pragma unroll
            for (int bb = 0; bb < 4; ++bb)
                words[c] |= (uint32_t)qlevel(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);

    wd[0] = words[0];
    wd[1] = words[1];
    *sd = __half_as_ushort(hs);
}

__global__ void quant_x_bf16_to_q81_kernel(
    const __nv_bfloat16* __restrict__ x,
    int nc,
    VScratch* __restrict__ vs) {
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

template <int NG, bool OUT_BF16>
__global__ void __launch_bounds__(128) vscore_mma_kernel(
    const uint4* __restrict__ wq,
    const uint32_t* __restrict__ sc,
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
    int tile = (int)blockIdx.x;

    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {
        const size_t base = ((size_t)tile * KNW4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = __ldcs(wq + base + (size_t)j * 32);
            s[j] = __ldcs(sc + base + (size_t)j * 32);
        }
    }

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

    for (; tile < n_tiles; tile += (int)gridDim.x) {
        float acc[NG][2][2][2];
#pragma unroll
        for (int cg = 0; cg < NG; ++cg)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[cg][mi][i][0] = acc[cg][mi][i][1] = 0.0f;

#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x;
                const uint32_t wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float sg[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src);
                        const uint32_t v1 = __shfl_sync(0xffffffffu, wb, src);
                        a[mi][i] = (v0 >> (2 * t)) & 0x03030303u;
                        a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                        const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                        sg[mi][i] = __half2float(__ushort_as_half((unsigned short)(h ? (sw >> 16) : (sw & 0xffff))));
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
                        acc[cg][mi][0][0] += sg[mi][0] * (dd.x * (float)d0 - 1.5f * xx.x);
                        acc[cg][mi][0][1] += sg[mi][0] * (dd.y * (float)d1 - 1.5f * xx.y);
                        acc[cg][mi][1][0] += sg[mi][1] * (dd.x * (float)d2 - 1.5f * xx.x);
                        acc[cg][mi][1][1] += sg[mi][1] * (dd.y * (float)d3 - 1.5f * xx.y);
                    }
                }
            }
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

        const int nt = tile + (int)gridDim.x;
        if (nt < n_tiles) {
            const size_t base = ((size_t)nt * KNW4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                w[j] = __ldcs(wq + base + (size_t)j * 32);
                s[j] = __ldcs(sc + base + (size_t)j * 32);
            }
        }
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
__global__ void __launch_bounds__(VRESCORE_THREADS) bf16_vrescore_union_kernel(
    const __nv_bfloat16* __restrict__ head,
    const __nv_bfloat16* __restrict__ x,
    void* __restrict__ y_raw,
    int n_rows,
    int nc,
    VScratch* __restrict__ vs,
    unsigned fallback_cap) {
    __shared__ __align__(16) uint4 x_smem[8][256];
    __shared__ uint32_t list[VLIST];
    __shared__ float thr_s[8];
    __shared__ unsigned count;
    __shared__ int block_aborted;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = (int)blockIdx.y * 8;
    const int nc_g = min(8, nc - c0);
    if (nc_g <= 0) return;

    for (int idx = tid; idx < nc_g * 256; idx += VRESCORE_THREADS) {
        const int b = idx >> 8;
        const int k = idx & 255;
        x_smem[b][k] = reinterpret_cast<const uint4*>(x + (size_t)(c0 + b) * N_IN)[k];
    }
    if (tid < nc_g) {
        thr_s[tid] = __ldcg(&vs->thr[c0 + tid]) - (OUT_BF16 ? 0.25f : 0.0f);
    }
    if (tid == 0) {
        count = 0u;
        block_aborted = 0;
    }
    __syncthreads();

    const int n4 = n_rows >> 2;
    constexpr int step = VRESCORE_THREADS;
    for (int r4_base = (int)blockIdx.x * step; r4_base < n4; r4_base += (int)gridDim.x * step) {
        if (fallback_cap > 0u) {
            if (tid == 0) block_aborted = (*(volatile unsigned*)&vs->aborted != 0u);
            __syncthreads();
            if (block_aborted) return;
        }
        const int r4 = r4_base + tid;
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        if (r4 < n4) {
            for (int b = 0; b < nc_g; ++b) {
                const float th = thr_s[b];
                const uint32_t bit = 1u << b;
                if constexpr (OUT_BF16) {
                    const uint2 raw = __ldcg(
                        reinterpret_cast<const uint2*>(
                            reinterpret_cast<const __nv_bfloat16*>(y_raw) + (size_t)(c0 + b) * n_rows) + r4);
                    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                    if (f01.x >= th) m0 |= bit;
                    if (f01.y >= th) m1 |= bit;
                    if (f23.x >= th) m2 |= bit;
                    if (f23.y >= th) m3 |= bit;
                } else {
                    const float4 fv = __ldcg(
                        reinterpret_cast<const float4*>(
                            reinterpret_cast<const float*>(y_raw) + (size_t)(c0 + b) * n_rows) + r4);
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
            if (m0) list[base++] = (m0 << 24) | (row0 + 0u);
            if (m1) list[base++] = (m1 << 24) | (row0 + 1u);
            if (m2) list[base++] = (m2 << 24) | (row0 + 2u);
            if (m3) list[base++] = (m3 << 24) | (row0 + 3u);
        }

        if (__syncthreads_or(full) || (r4_base + (int)gridDim.x * step >= n4)) {
            const unsigned n = count;
            if (n > 0u) {
                if constexpr (COUNT_UNION) {
                    if (tid == 0) {
                        const unsigned prev = atomicAdd(&vs->total_union_rows, n);
                        if (fallback_cap > 0u && prev + n > fallback_cap) {
                            atomicExch(&vs->aborted, 1u);
                            block_aborted = 1;
                        }
                    }
                    if (fallback_cap > 0u) {
                        __syncthreads();
                        if (block_aborted) return;
                    }
                }
                constexpr int NWARPS = VRESCORE_THREADS / 32;
                for (unsigned idx = (unsigned)warp; idx < n; idx += NWARPS) {
                    const uint32_t e = list[idx];
                    const int row = (int)(e & 0xffffffu);
                    uint32_t mask = e >> 24;

                    const uint4* wptr = reinterpret_cast<const uint4*>(head + (size_t)row * N_IN);
                    uint4 wreg[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        wreg[k] = __ldcs(wptr + k * 32 + lane);
                    }

                    while (mask) {
                        const int b = __ffs((int)mask) - 1;
                        mask &= (mask - 1u);
                        const uint4* xptr = x_smem[b];
                        float acc = 0.0f;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc += dot_uint4_bf16(wreg[k], xptr[k * 32 + lane]);
                        }
                        acc = warp_sum(acc);
                        if (lane == 0) {
                            const size_t out_idx = (size_t)(c0 + b) * n_rows + row;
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

template <int NG, bool OUT_BF16>
static int get_vscore_grid(int n_rows) {
    static int gm = 0;
    if (gm == 0) {
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, vscore_mma_kernel<NG, OUT_BF16>, 128, 0);
        gm = get_sms() * (per_sm > 0 ? per_sm : 1);
    }
    const int n_tiles = (n_rows + 31) / 32;
    return n_tiles < gm ? n_tiles : gm;
}

template <bool OUT_BF16, bool COUNT_UNION>
static void dispatch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* head,
    const uint4* wq,
    const uint32_t* sc,
    VScratch* vs,
    void* out,
    int nc,
    int n_rows,
    int keep,
    float delta,
    int fallback_cap,
    cudaStream_t stream) {
    quant_x_bf16_to_q81_kernel<<<dim3((unsigned)nc, 16), 128, 0, stream>>>(x, nc, vs);
    if (nc <= 8) {
        vscore_mma_kernel<1, OUT_BF16><<<get_vscore_grid<1, OUT_BF16>(n_rows), 128, 0, stream>>>(
            wq, sc, out, nc, n_rows, keep, delta, vs);
    } else if (nc <= 16) {
        vscore_mma_kernel<2, OUT_BF16><<<get_vscore_grid<2, OUT_BF16>(n_rows), 128, 0, stream>>>(
            wq, sc, out, nc, n_rows, keep, delta, vs);
    } else if (nc <= 24) {
        vscore_mma_kernel<3, OUT_BF16><<<get_vscore_grid<3, OUT_BF16>(n_rows), 128, 0, stream>>>(
            wq, sc, out, nc, n_rows, keep, delta, vs);
    } else {
        vscore_mma_kernel<4, OUT_BF16><<<get_vscore_grid<4, OUT_BF16>(n_rows), 128, 0, stream>>>(
            wq, sc, out, nc, n_rows, keep, delta, vs);
    }
    const int num_groups = (nc + 7) / 8;
    const int sms = get_sms();
    const int grid_x = (num_groups == 1) ? (sms * 2) : sms;
    bf16_vrescore_union_kernel<OUT_BF16, COUNT_UNION><<<dim3((unsigned)grid_x, (unsigned)num_groups), VRESCORE_THREADS, 0, stream>>>(
        head, x, out, n_rows, nc, vs, (unsigned)(fallback_cap > 0 ? fallback_cap : 0));
}

}  // namespace w506

extern "C" {

int64_t w506_scratch_bytes() {
    return (int64_t)sizeof(w506::VScratch);
}

int w506_pack_proxy(
    const void* head_bf16,
    int n_rows,
    void* wq_out,
    void* sc_out,
    void* stream_raw) {
    const int n_tiles = (n_rows + 31) / 32;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    w506::pack_bf16_proxy_kernel<<<(unsigned)(n_tiles * 32), w506::NB, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(head_bf16),
        n_rows,
        reinterpret_cast<uint4*>(wq_out),
        reinterpret_cast<uint16_t*>(sc_out));
    return (int)cudaGetLastError();
}

int w506_screen_head_forward(
    const void* x_bf16,
    const void* head_bf16,
    const void* wq,
    const void* sc,
    void* scratch,
    void* out,
    int nc,
    int n_rows,
    int keep,
    float delta,
    int out_bf16,
    int track_stats,
    int fallback_cap,
    void* stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(head_bf16);
    const uint4* wqp = reinterpret_cast<const uint4*>(wq);
    const uint32_t* scp = reinterpret_cast<const uint32_t*>(sc);
    w506::VScratch* vs = reinterpret_cast<w506::VScratch*>(scratch);

    if (out_bf16) {
        if (track_stats || fallback_cap > 0)
            w506::dispatch<true, true>(xp, hp, wqp, scp, vs, out, nc, n_rows, keep, delta, fallback_cap, stream);
        else
            w506::dispatch<true, false>(xp, hp, wqp, scp, vs, out, nc, n_rows, keep, delta, 0, stream);
    } else {
        if (track_stats || fallback_cap > 0)
            w506::dispatch<false, true>(xp, hp, wqp, scp, vs, out, nc, n_rows, keep, delta, fallback_cap, stream);
        else
            w506::dispatch<false, false>(xp, hp, wqp, scp, vs, out, nc, n_rows, keep, delta, 0, stream);
    }
    return (int)cudaGetLastError();
}

void w506_read_stats(void* scratch, uint32_t* out_union_rows, uint32_t* out_aborted) {
    w506::VScratch* vs = reinterpret_cast<w506::VScratch*>(scratch);
    uint32_t stats[2] = {0, 0};
    cudaMemcpy(stats, &vs->total_union_rows, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    *out_union_rows = stats[0];
    *out_aborted = stats[1];
}

}  // extern "C"

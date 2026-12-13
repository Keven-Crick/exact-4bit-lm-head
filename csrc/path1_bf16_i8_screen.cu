// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// path1_bf16_i8_screen.cu: Matched SpecPilot/bbopen-style per-row symmetric INT8 certified
// screening for BF16 LM heads under the EXACT SAME scoring contract, workspace, race-free
// candidate filter, and exact BF16 rescoring path as Path 1 (4-bit).
//
// Enables a fair, apples-to-apples 3-way comparison on identical weights, hidden states,
// batch sizes, candidate caps, and timing schedule:
//   (1) Same-contract dense BF16 reference
//   (2) Per-row symmetric INT8 certified screen (max(lb) AND exact_leader)
//   (3) Group-32 symmetric INT4 certified screen (max(lb) AND exact_leader)

#include "common.cuh"
#include <string.h>
#include <type_traits>

namespace e4h {

// Extern declarations of shared BF16 exact kernels defined in path1_bf16_q4.cu
// (Re-defining inline helper here keeps this translation unit completely self-contained and 0-ULP identical.)
__device__ __forceinline__ float bf16_row_dot_warp_i8s(
    const __nv_bfloat16* __restrict__ w_row,
    const float*         __restrict__ x_row,
    int32_t D,
    int lane
) {
    const uint4*  w4 = reinterpret_cast<const uint4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const int n_vec  = D >> 3;

    float acc = 0.0f;
    for (int idx = lane; idx < n_vec; idx += 32) {
        const uint4 wv = __ldg(&w4[idx]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float4 xa = x4[(idx << 1)];
        const float4 xb = x4[(idx << 1) + 1];

        const float2 w0 = __bfloat1622float2(b2[0]);
        const float2 w1 = __bfloat1622float2(b2[1]);
        const float2 w2 = __bfloat1622float2(b2[2]);
        const float2 w3 = __bfloat1622float2(b2[3]);

        acc = fmaf(w0.x, xa.x, acc);
        acc = fmaf(w0.y, xa.y, acc);
        acc = fmaf(w1.x, xa.z, acc);
        acc = fmaf(w1.y, xa.w, acc);
        acc = fmaf(w2.x, xb.x, acc);
        acc = fmaf(w2.y, xb.y, acc);
        acc = fmaf(w3.x, xb.z, acc);
        acc = fmaf(w3.y, xb.w, acc);
    }
    return warp_sum_f32(acc);
}

// Offline per-row symmetric INT8 packer for BF16 weights with FP64 exact residual norm
__global__ void k_pack_bf16_i8(
    const __nv_bfloat16* __restrict__ w_bf16,
    int32_t V,
    int32_t D,
    int8_t*  __restrict__ out_codes,    // [V, D]
    float*   __restrict__ out_scales,   // [V]
    float*   __restrict__ out_r_tilde,  // [V]
    float*   __restrict__ out_w_hat_n,  // [V]
    int32_t* __restrict__ out_nonfinite // [1]
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= V) return;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* wr = w_bf16 + (size_t) row * D;
    int8_t* qr = out_codes + (size_t) row * D;

    float amax = 0.0f;
    int row_nf = 0;
    for (int j = lane; j < D; j += 32) {
        const float wv = __bfloat162float(wr[j]);
        if (!isfinite(wv) || fabsf(wv) > E4H_MAX_SAFE_W_ABS) row_nf = 1;
        const float av = fabsf(wv);
        if (av > amax) amax = av;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
        row_nf |= __shfl_xor_sync(0xFFFFFFFFu, row_nf, off);
    }

    const float sc = amax / 127.0f;
    if (!isfinite(sc)) row_nf = 1;
    if (lane == 0) out_scales[row] = sc;

    double row_res2  = 0.0;
    double row_w2    = 0.0;
    double row_what2 = 0.0;
    for (int j = lane; j < D; j += 32) {
        const float wv = __bfloat162float(wr[j]);
        int32_t q = 0;
        if (sc > 0.0f && isfinite(wv)) {
            int32_t r = __float2int_rn(wv / sc);
            if (r > 127)  r = 127;
            if (r < -127) r = -127;
            q = r;
        }
        qr[j] = (int8_t) q;
        const double dw    = (double) wv;
        const double dwhat = (double) sc * (double) q;
        const double dres  = dw - dwhat;
        row_w2    += dw * dw;
        row_what2 += dwhat * dwhat;
        row_res2  += dres * dres;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_res2  += __shfl_down_sync(0xFFFFFFFFu, row_res2, off);
        row_w2    += __shfl_down_sync(0xFFFFFFFFu, row_w2, off);
        row_what2 += __shfl_down_sync(0xFFFFFFFFu, row_what2, off);
    }

    if (lane == 0) {
        const double r_raw  = sqrt(row_res2);
        const double w_norm = sqrt(row_w2);
        const double wh_n   = sqrt(row_what2);
        const float rt = nextafter_up_f32((float) ((1.0 + 1e-3) * r_raw + 5e-5 * w_norm + 1e-6));
        const float wn = nextafter_up_f32((float) ((1.0 + 1e-3) * wh_n + 1e-6));
        out_r_tilde[row] = rt;
        out_w_hat_n[row] = wn;
        if (row_nf || !isfinite(rt) || !isfinite(wn)) atomicExch(out_nonfinite, 1);
    }
}

// Stage 1 (DP4A): Per-row symmetric INT8 screen with Q8_1(g=32) activations (M = 1..8 weight reuse!)
template <int M_FIXED>
__global__ void k_bf16_i8_screen_dp4a(
    const int8_t*  __restrict__ i8_codes,   // [V, D]
    const float*   __restrict__ i8_scales,  // [V]
    const float*   __restrict__ r_tilde,    // [V]
    const float*   __restrict__ w_hat_norm, // [V]
    const int8_t*  __restrict__ xq,         // [M, D]
    const float*   __restrict__ xd,         // [M, D/32]
    const float*   __restrict__ h_norm,     // [M]
    const float*   __restrict__ h_err,      // [M]
    int32_t V,
    int32_t D,
    int32_t M_actual,
    int32_t use_exact_leader,
    float*    __restrict__ u_buf,           // [M, V]
    uint64_t* __restrict__ block_top,       // [M, gridDim.x]
    uint64_t* __restrict__ block_lb         // [M, gridDim.x]
) {
    const int nb = D >> 5;
    extern __shared__ uint8_t smem_raw[];
    int8_t* xq_s = reinterpret_cast<int8_t*>(smem_raw);
    float*  xd_s = reinterpret_cast<float*>(xq_s + (size_t) M_FIXED * D);

    for (int idx = threadIdx.x; idx < M_actual * D; idx += blockDim.x) xq_s[idx] = xq[idx];
    for (int idx = threadIdx.x; idx < M_actual * nb; idx += blockDim.x) xd_s[idx] = xd[idx];
    __syncthreads();

    float hn[M_FIXED], he[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        hn[m] = (m < M_actual) ? h_norm[m] : 0.0f;
        he[m] = (m < M_actual) ? h_err[m]  : 0.0f;
    }

    const int sub_lane   = threadIdx.x & 7;
    const int row_in_cta = threadIdx.x >> 3;
    const int rows_per_cta = blockDim.x >> 3;
    constexpr int UNROLL_ROWS = 4;
    const int base_row = blockIdx.x * (rows_per_cta * UNROLL_ROWS);

    uint64_t local_top[M_FIXED];
    uint64_t local_lb[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) { local_top[m] = 0ull; local_lb[m] = 0ull; }

    for (int u = 0; u < UNROLL_ROWS; ++u) {
        const int row = base_row + u * rows_per_cta + row_in_cta;
        const bool valid = (row < V);

        float acc[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

        if (valid) {
            const uint4* w4 = reinterpret_cast<const uint4*>(i8_codes + (size_t) row * D);
            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 wa = __ldg(&w4[(b << 1) + 0]);
                const uint4 wb = __ldg(&w4[(b << 1) + 1]);
                const int32_t w0 = (int32_t) wa.x, w1 = (int32_t) wa.y, w2 = (int32_t) wa.z, w3 = (int32_t) wa.w;
                const int32_t w4i = (int32_t) wb.x, w5 = (int32_t) wb.y, w6 = (int32_t) wb.z, w7 = (int32_t) wb.w;

                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    if (m >= M_actual) break;
                    const int32_t* xm_i32 = reinterpret_cast<const int32_t*>(xq_s + (size_t) m * D + (b << 5));
                    int32_t s = 0;
                    s = __dp4a(w0,  xm_i32[0], s);
                    s = __dp4a(w1,  xm_i32[1], s);
                    s = __dp4a(w2,  xm_i32[2], s);
                    s = __dp4a(w3,  xm_i32[3], s);
                    s = __dp4a(w4i, xm_i32[4], s);
                    s = __dp4a(w5,  xm_i32[5], s);
                    s = __dp4a(w6,  xm_i32[6], s);
                    s = __dp4a(w7,  xm_i32[7], s);
                    acc[m] = fmaf((float) s, xd_s[(size_t) m * nb + b], acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (m >= M_actual) break;
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 4);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 2);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 1);
        }

        if (valid && sub_lane == 0) {
            const float sc = __ldg(&i8_scales[row]);
            const float rt = __ldg(&r_tilde[row]);
            const float wn = __ldg(&w_hat_norm[row]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (m >= M_actual) break;
                const float mid   = sc * acc[m];
                const float delta = fmaf(rt, hn[m], wn * he[m]);
                const float ub    = mid + delta;
                const float lb    = mid - delta;
                const bool ok     = isfinite(ub) && isfinite(lb);
                u_buf[(size_t) m * V + row] = ok ? ub : NAN;
                const float key_score = use_exact_leader ? mid : lb;
                const uint64_t k  = pack_score_id(key_score, row);
                const uint64_t kl = pack_score_id(lb, row);
                if (k  > local_top[m]) local_top[m] = k;
                if (kl > local_lb[m])  local_lb[m]  = kl;
            }
        }
    }

    __shared__ uint64_t s_top[M_FIXED][32];
    __shared__ uint64_t s_lb[M_FIXED][32];
    if (sub_lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            s_top[m][row_in_cta] = local_top[m];
            s_lb[m][row_in_cta]  = local_lb[m];
        }
    }
    __syncthreads();
    if (threadIdx.x < M_actual) {
        const int m = threadIdx.x;
        uint64_t bmax = 0ull, lmax = 0ull;
        for (int i = 0; i < 32; ++i) {
            if (s_top[m][i] > bmax) bmax = s_top[m][i];
            if (s_lb[m][i]  > lmax) lmax = s_lb[m][i];
        }
        block_top[(size_t) m * gridDim.x + blockIdx.x] = bmax;
        block_lb[(size_t) m * gridDim.x + blockIdx.x]  = lmax;
    }
}

// Stage 1 (FP32-x, M == 1 only): Per-row symmetric INT8 screen with exact FP32 activations
__global__ void k_bf16_i8_screen_fp32_m1(
    const int8_t* __restrict__ i8_codes,
    const float*  __restrict__ i8_scales,
    const float*  __restrict__ r_tilde,
    const float*  __restrict__ x,
    const float*  __restrict__ h_norm,
    int32_t V, int32_t D, int32_t use_exact_leader,
    float*    __restrict__ u_buf,
    uint64_t* __restrict__ block_top,
    uint64_t* __restrict__ block_lb
) {
    extern __shared__ float sx[];
    for (int j = threadIdx.x; j < D; j += blockDim.x) sx[j] = x[j];
    __syncthreads();

    const float hn = h_norm[0];
    const int sub_lane   = threadIdx.x & 7;
    const int row_in_cta = threadIdx.x >> 3;
    const int rows_per_cta = blockDim.x >> 3;
    constexpr int UNROLL_ROWS = 4;
    const int base_row = blockIdx.x * (rows_per_cta * UNROLL_ROWS);
    const int n_vec = D >> 4; // 16 int8s per uint4

    uint64_t local_top = 0ull, local_lb = 0ull;

    for (int u = 0; u < UNROLL_ROWS; ++u) {
        const int row = base_row + u * rows_per_cta + row_in_cta;
        const bool valid = (row < V);

        float acc = 0.0f;
        if (valid) {
            const uint4* w4 = reinterpret_cast<const uint4*>(i8_codes + (size_t) row * D);
            const float4* x4 = reinterpret_cast<const float4*>(sx);
            for (int v = sub_lane; v < n_vec; v += 8) {
                const uint4 wv = __ldg(&w4[v]);
                const int8_t* qb = reinterpret_cast<const int8_t*>(&wv);
                const float4 xa = x4[(v << 2) + 0];
                const float4 xb = x4[(v << 2) + 1];
                const float4 xc = x4[(v << 2) + 2];
                const float4 xd = x4[(v << 2) + 3];
                acc = fmaf((float) qb[0],  xa.x, acc); acc = fmaf((float) qb[1],  xa.y, acc);
                acc = fmaf((float) qb[2],  xa.z, acc); acc = fmaf((float) qb[3],  xa.w, acc);
                acc = fmaf((float) qb[4],  xb.x, acc); acc = fmaf((float) qb[5],  xb.y, acc);
                acc = fmaf((float) qb[6],  xb.z, acc); acc = fmaf((float) qb[7],  xb.w, acc);
                acc = fmaf((float) qb[8],  xc.x, acc); acc = fmaf((float) qb[9],  xc.y, acc);
                acc = fmaf((float) qb[10], xc.z, acc); acc = fmaf((float) qb[11], xc.w, acc);
                acc = fmaf((float) qb[12], xd.x, acc); acc = fmaf((float) qb[13], xd.y, acc);
                acc = fmaf((float) qb[14], xd.z, acc); acc = fmaf((float) qb[15], xd.w, acc);
            }
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);

        if (valid && sub_lane == 0) {
            const float mid   = __ldg(&i8_scales[row]) * acc;
            const float delta = __ldg(&r_tilde[row]) * hn;
            const float ub    = mid + delta;
            const float lb    = mid - delta;
            const bool ok     = isfinite(ub) && isfinite(lb);
            u_buf[row] = ok ? ub : NAN;
            const float key_score = use_exact_leader ? mid : lb;
            const uint64_t k  = pack_score_id(key_score, row);
            const uint64_t kl = pack_score_id(lb, row);
            if (k  > local_top) local_top = k;
            if (kl > local_lb)  local_lb  = kl;
        }
    }

    __shared__ uint64_t s_top[32];
    __shared__ uint64_t s_lb[32];
    if (sub_lane == 0) { s_top[row_in_cta] = local_top; s_lb[row_in_cta] = local_lb; }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t bmax = 0ull, lmax = 0ull;
        for (int i = 0; i < 32; ++i) {
            if (s_top[i] > bmax) bmax = s_top[i];
            if (s_lb[i]  > lmax) lmax = s_lb[i];
        }
        block_top[blockIdx.x] = bmax;
        block_lb[blockIdx.x]  = lmax;
    }
}

// Local Stage-1.5 / Stage-2 / finalize kernels using exact same BF16 helper
__global__ void k_bf16_i8_leader_seed(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    const uint64_t*      __restrict__ block_top,
    const uint64_t*      __restrict__ block_lb,
    const int32_t*       __restrict__ x_nf,
    int32_t num_blocks, int32_t D, int32_t M, int32_t K, int32_t use_exact_leader,
    float* __restrict__ out_thresh, int32_t* __restrict__ out_overflow
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (x_nf[m] != 0 || num_blocks < K) {
        if (threadIdx.x == 0) { out_overflow[m] = 1; out_thresh[m] = NAN; }
        return;
    }
    const uint64_t* bt = block_top + (size_t) m * num_blocks;
    __shared__ uint64_t s_best[256];
    __shared__ int32_t  s_chosen[64];

    for (int r = 0; r < K; ++r) {
        uint64_t best = 0ull;
        for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
            uint64_t key = bt[i];
            int32_t id = unpack_id(key);
            bool dup = false;
            for (int p = 0; p < r; ++p) if (s_chosen[p] == id) { dup = true; break; }
            if (!dup && key > best) best = key;
        }
        s_best[threadIdx.x] = best;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s && s_best[threadIdx.x + s] > s_best[threadIdx.x]) {
                s_best[threadIdx.x] = s_best[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) s_chosen[r] = unpack_id(s_best[0]);
        __syncthreads();
    }

    if (!use_exact_leader && K == 1) {
        if (threadIdx.x == 0) {
            uint32_t ord = (uint32_t)(s_best[0] >> 32);
            if (ord == 0u) { out_overflow[m] = 1; out_thresh[m] = NAN; }
            else {
                uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
                out_thresh[m] = __uint_as_float(ord ^ mask);
            }
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const float* xm   = x + (size_t) m * D;

    __shared__ float s_exact[64];
    for (int r = warp_id; r < K; r += nwarps) {
        const int32_t id = s_chosen[r];
        const float val = bf16_row_dot_warp_i8s(w_bf16 + (size_t) id * D, xm, D, lane);
        if (lane == 0) s_exact[r] = val;
    }
    __syncthreads();

    float t0_val = -INFINITY;
    if (K == 1 && block_lb != nullptr) {
        const uint64_t* bl = block_lb + (size_t) m * num_blocks;
        uint64_t best_l = 0ull;
        for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
            uint64_t kl = bl[i];
            if (kl > best_l) best_l = kl;
        }
        s_best[threadIdx.x] = best_l;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s && s_best[threadIdx.x + s] > s_best[threadIdx.x]) {
                s_best[threadIdx.x] = s_best[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            uint32_t ord = (uint32_t)(s_best[0] >> 32);
            if (ord != 0u) {
                uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
                t0_val = __uint_as_float(ord ^ mask);
            }
        }
    }

    if (threadIdx.x == 0) {
        float tau = INFINITY;
        bool bad = false;
        for (int r = 0; r < K; ++r) {
            float v = s_exact[r];
            if (!isfinite(v)) bad = true;
            if (v < tau) tau = v;
        }
        if (K == 1 && isfinite(t0_val) && t0_val > tau) tau = t0_val;
        if (bad) { out_overflow[m] = 1; out_thresh[m] = NAN; }
        else out_thresh[m] = tau;
    }
}

__global__ void k_bf16_i8_verify_cands(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    const int32_t*       __restrict__ cand_ids,
    const int32_t*       __restrict__ cand_counts,
    const int32_t*       __restrict__ overflow,
    int32_t D, int32_t M, int32_t max_cand,
    float* __restrict__ cand_vals
) {
    const int m = blockIdx.y;
    if (m >= M || overflow[m] != 0) return;
    const int n = cand_counts[m];
    if (n <= 0 || n > max_cand) return;

    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int stride_warps = gridDim.x * (blockDim.x >> 5);
    const int lane = threadIdx.x & 31;
    const float* xm = x + (size_t) m * D;
    const int32_t* cids = cand_ids + (size_t) m * max_cand;
    float* cvals        = cand_vals + (size_t) m * max_cand;

    for (int p = warp_global; p < n; p += stride_warps) {
        const int32_t row = cids[p];
        const float dot = bf16_row_dot_warp_i8s(w_bf16 + (size_t) row * D, xm, D, lane);
        if (lane == 0) cvals[p] = dot;
    }
}

__global__ void k_bf16_i8_finalize(
    const int32_t* __restrict__ cand_counts,
    int32_t*       __restrict__ overflow,
    int32_t M, int32_t K, int32_t max_cand,
    int32_t* __restrict__ out_survivors,
    int32_t* __restrict__ out_fallbacks
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int32_t cnt = cand_counts[m];
    int32_t ovf = overflow[m];
    if (cnt < K || cnt > max_cand) { ovf = 1; overflow[m] = 1; }
    if (out_survivors) out_survivors[m] = ovf ? -1 : cnt;
    if (out_fallbacks) out_fallbacks[m] = ovf;
}

__global__ void k_bf16_i8_fb_reduce_k1(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    int32_t V, int32_t D, int32_t M,
    uint64_t* __restrict__ block_top,
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.y;
    if (m >= M || (row_filter && row_filter[m] == 0)) return;
    extern __shared__ float smem_x[];
    const float* xm = x + (size_t) m * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) smem_x[j] = xm[j];
    __syncthreads();
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const int rows_per_block = nwarps * 4;
    uint64_t best_key = 0ull;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float dot = bf16_row_dot_warp_i8s(w_bf16 + (size_t) row * D, smem_x, D, lane);
            if (lane == 0) {
                uint64_t key = pack_score_id(dot, row);
                if (key > best_key) best_key = key;
            }
        }
    }
    __shared__ uint64_t s_top[8];
    if (lane == 0) s_top[warp_id] = best_key;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t bmax = 0ull;
        for (int w = 0; w < nwarps; ++w) if (s_top[w] > bmax) bmax = s_top[w];
        block_top[(size_t) m * gridDim.x + blockIdx.x] = bmax;
    }
}

__global__ void k_bf16_i8_fb_finish_k1(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    const uint64_t*      __restrict__ block_top,
    int32_t num_blocks, int32_t D, int32_t M,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.x;
    if (m >= M || (row_filter && row_filter[m] == 0)) return;
    const uint64_t* bt = block_top + (size_t) m * num_blocks;
    uint64_t best = 0ull;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        uint64_t k = bt[i];
        if (k > best) best = k;
    }
    __shared__ uint64_t s_best[256];
    s_best[threadIdx.x] = best;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_best[threadIdx.x + s] > s_best[threadIdx.x]) {
            s_best[threadIdx.x] = s_best[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        const int32_t win_id = unpack_id(s_best[0]);
        const float win_val  = bf16_row_dot_warp_i8s(w_bf16 + (size_t) win_id * D,
                                                     x + (size_t) m * D, D, threadIdx.x);
        if (threadIdx.x == 0) { out_vals[m] = win_val; out_ids[m] = win_id; }
    }
}

__global__ void k_bf16_i8_fb_full_logits(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    int32_t V, int32_t D, int32_t M,
    float* __restrict__ out_logits,
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.y;
    if (m >= M || (row_filter && row_filter[m] == 0)) return;
    extern __shared__ float smem_x[];
    const float* xm = x + (size_t) m * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) smem_x[j] = xm[j];
    __syncthreads();
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const int rows_per_block = nwarps * 4;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float dot = bf16_row_dot_warp_i8s(w_bf16 + (size_t) row * D, smem_x, D, lane);
            if (lane == 0) out_logits[(size_t) m * V + row] = dot;
        }
    }
}

} // namespace e4h

extern "C" {

cudaError_t e4h_pack_bf16_i8(const __nv_bfloat16* d_w_bf16, int32_t V, int32_t D,
                             e4h_bf16_i8_weights_t* out_w, cudaStream_t stream) {
    if (!d_w_bf16 || !out_w || V <= 0 || D <= 0 || (D % 32) != 0) return cudaErrorInvalidValue;
    memset(out_w, 0, sizeof(*out_w));
    out_w->V = V;
    out_w->D = D;
    out_w->d_w_bf16 = d_w_bf16;

    cudaError_t err;
    int32_t* d_nf = nullptr;
    #define ALLOC(ptr, sz) do { err = cudaMalloc((void**)&(ptr), (size_t)(sz)); if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_bf16_i8(out_w); return err; } } while(0)
    ALLOC(out_w->d_i8_codes,   (size_t) V * D);
    ALLOC(out_w->d_i8_scales,  (size_t) V * sizeof(float));
    ALLOC(out_w->d_r_tilde,    (size_t) V * sizeof(float));
    ALLOC(out_w->d_w_hat_norm, (size_t) V * sizeof(float));
    ALLOC(d_nf, sizeof(int32_t));
    #undef ALLOC

    err = cudaMemsetAsync(d_nf, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_bf16_i8(out_w); return err; }
    const int grid = (V + 7) / 8;
    e4h::k_pack_bf16_i8<<<grid, 256, 0, stream>>>(
        d_w_bf16, V, D, out_w->d_i8_codes, out_w->d_i8_scales,
        out_w->d_r_tilde, out_w->d_w_hat_norm, d_nf
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_bf16_i8(out_w); return err; }

    int32_t h_nf = 0;
    err = cudaMemcpyAsync(&h_nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_nf);
    if (err != cudaSuccess) { e4h_free_bf16_i8(out_w); return err; }
    out_w->has_nonfinite = h_nf;
    return cudaSuccess;
}

void e4h_free_bf16_i8(e4h_bf16_i8_weights_t* w) {
    if (!w) return;
    cudaFree(w->d_i8_codes);
    cudaFree(w->d_i8_scales);
    cudaFree(w->d_r_tilde);
    cudaFree(w->d_w_hat_norm);
    memset(w, 0, sizeof(*w));
}

cudaError_t e4h_bf16_i8_forward(const e4h_bf16_i8_weights_t* w, const float* d_x,
                                int32_t M, int32_t K, e4h_q4_mode_t mode,
                                int32_t use_exact_leader,
                                float* d_out_vals, int32_t* d_out_ids,
                                int32_t* d_out_survivors, int32_t* d_out_fallbacks,
                                e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!w || !d_x || !wb || M <= 0 || M > wb->M_cap || K <= 0 || K > 64 ||
        w->V > wb->V_cap || w->D > wb->D_cap || w->D > 8192 || K > w->V || wb->max_cand > wb->V_cap) {
        return cudaErrorInvalidValue;
    }
    if (mode == E4H_Q4_FP32 && M != 1) return cudaErrorInvalidValue;

    const int32_t V = w->V;
    const int32_t D = w->D;

    if (w->has_nonfinite) {
        if (d_out_survivors) e4h::k_fill_i32<<<(M + 31) / 32, 32, 0, stream>>>(d_out_survivors, -1, M);
        if (d_out_fallbacks) e4h::k_fill_i32<<<(M + 31) / 32, 32, 0, stream>>>(d_out_fallbacks,  1, M);
        E4H_CUDA_CHECK_RET(cudaGetLastError());
        return e4h_bf16_exact_baseline(w->d_w_bf16, d_x, V, D, M, K, d_out_vals, d_out_ids, wb, stream);
    }

    E4H_CUDA_CHECK_RET(cudaMemsetAsync(wb->d_cand_counts, 0, (size_t) M * sizeof(int32_t), stream));
    E4H_CUDA_CHECK_RET(cudaMemsetAsync(wb->d_overflow,    0, (size_t) M * sizeof(int32_t), stream));

    e4h::k_prep_activations<<<M, 256, 0, stream>>>(
        d_x, nullptr, M, D,
        wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm, nullptr,
        wb->d_xq, wb->d_xd, wb->d_xs, wb->d_x_nonfinite
    );

    const int num_blocks  = (V + 127) / 128;
    const int nb          = D / 32;
    const size_t row_smem = (size_t) D + (size_t) nb * sizeof(float);
    const int max_m_tile  = (row_smem * 8 <= 45056) ? 8 : ((row_smem * 4 <= 45056) ? 4 : 1);

    if (mode == E4H_Q4_FP32) {
        e4h::k_bf16_i8_screen_fp32_m1<<<num_blocks, 256, (size_t) D * sizeof(float), stream>>>(
            w->d_i8_codes, w->d_i8_scales, w->d_r_tilde,
            d_x, wb->d_h_norm, V, D, use_exact_leader,
            wb->d_u_buf, wb->d_block_top, wb->d_block_lb
        );
    } else {
        for (int m0 = 0; m0 < M; m0 += max_m_tile) {
            const int mc = (M - m0 < max_m_tile) ? (M - m0) : max_m_tile;
            auto launch = [&](auto m_tag) {
                constexpr int MF = decltype(m_tag)::value;
                e4h::k_bf16_i8_screen_dp4a<MF><<<num_blocks, 256, (size_t) MF * row_smem, stream>>>(
                    w->d_i8_codes, w->d_i8_scales, w->d_r_tilde, w->d_w_hat_norm,
                    wb->d_xq + (size_t) m0 * D, wb->d_xd + (size_t) m0 * nb,
                    wb->d_h_norm + m0, wb->d_h_err_norm + m0,
                    V, D, mc, use_exact_leader,
                    wb->d_u_buf + (size_t) m0 * V,
                    wb->d_block_top + (size_t) m0 * num_blocks,
                    wb->d_block_lb + (size_t) m0 * num_blocks
                );
            };
            if (mc == 1)      launch(std::integral_constant<int, 1>{});
            else if (mc <= 4) launch(std::integral_constant<int, 4>{});
            else              launch(std::integral_constant<int, 8>{});
        }
    }

    e4h::k_bf16_i8_leader_seed<<<M, 256, 0, stream>>>(
        w->d_w_bf16, d_x, wb->d_block_top, wb->d_block_lb, wb->d_x_nonfinite,
        num_blocks, D, M, K, use_exact_leader, wb->d_thresh, wb->d_overflow
    );

    {
        const int fgrid = (V + 255) / 256;
        dim3 grid(fgrid > 256 ? 256 : fgrid, M);
        e4h::k_filter_candidates<<<grid, 256, 0, stream>>>(
            wb->d_u_buf, wb->d_thresh, wb->d_x_nonfinite,
            V, M, wb->max_cand, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow
        );
    }

    e4h::k_bf16_i8_finalize<<<(M + 31) / 32, 32, 0, stream>>>(
        wb->d_cand_counts, wb->d_overflow, M, K, wb->max_cand, d_out_survivors, d_out_fallbacks
    );

    {
        dim3 vgrid(64, M);
        e4h::k_bf16_i8_verify_cands<<<vgrid, 256, 0, stream>>>(
            w->d_w_bf16, d_x, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
            D, M, wb->max_cand, wb->d_u_buf
        );
    }

    e4h::k_select_topk_from_cands<<<M, 256, 0, stream>>>(
        wb->d_u_buf, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
        M, K, wb->max_cand, d_out_vals, d_out_ids
    );

    const int fb_raw    = (V + 31) / 32;
    const int fb_blocks = fb_raw > 140 ? 140 : fb_raw;
    const size_t smem   = (size_t) D * sizeof(float);
    if (K == 1) {
        dim3 grid(fb_blocks, M);
        e4h::k_bf16_i8_fb_reduce_k1<<<grid, 256, smem, stream>>>(
            w->d_w_bf16, d_x, V, D, M, wb->d_block_top, wb->d_overflow
        );
        e4h::k_bf16_i8_fb_finish_k1<<<M, 256, 0, stream>>>(
            w->d_w_bf16, d_x, wb->d_block_top, fb_blocks, D, M, d_out_vals, d_out_ids, wb->d_overflow
        );
    } else {
        dim3 grid(fb_blocks, M);
        e4h::k_bf16_i8_fb_full_logits<<<grid, 256, smem, stream>>>(
            w->d_w_bf16, d_x, V, D, M, wb->d_u_buf, wb->d_overflow
        );
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, wb->d_overflow
        );
    }

    return cudaGetLastError();
}

} // extern "C"

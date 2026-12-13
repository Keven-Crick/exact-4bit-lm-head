// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// path1_bf16_q4.cu: Path 1 — BF16 -> Q4_0(g=32) + exact_leader
//
// Implements:
// - Offline FP64-certified Q4_0(g=32) packing with Higham rounding-slack radii
// - Custom 94%-SOL BF16 exact baseline (zero full-V logit writes for K=1)
// - cuBLAS BF16 Tensor Core baseline
// - Exact 4-bit screened forward (dp4a and fp32 Stage 1, M=1..16, K=1..64,
//   configurable exact_leader vs max(lb) for 2x2 ablation, zero-sync fallback)

#include "common.cuh"
#include <string.h>
#include <type_traits>

namespace e4h {

// ============================================================================
// Shared deterministic BF16 dot-product helper (bit-identical across baseline,
// exact_leader, Stage 2 verify, and overflow fallback).
// 1 warp (32 lanes) computes <W_bf16[row], x[0..D-1]> using 16-byte uint4 loads.
// ============================================================================
__device__ __forceinline__ float bf16_row_dot_warp(
    const __nv_bfloat16* __restrict__ w_row,
    const float*         __restrict__ x_row,
    int32_t D,
    int lane
) {
    const uint4*  w4 = reinterpret_cast<const uint4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const int n_vec  = D >> 3; // 8 BF16 elements per uint4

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

// ============================================================================
// Offline Q4_0(g=32) packer with FP64 exact residual norm & non-finite check.
// Block layout per 32 weights: 16 bytes packed nibbles where byte j in [0..15]
// stores u[j] in low nibble [3:0] and u[j+16] in high nibble [7:4], u = q + 8.
// ============================================================================
__global__ void k_pack_bf16_q4(
    const __nv_bfloat16* __restrict__ w_bf16,
    int32_t V,
    int32_t D,
    uint8_t* __restrict__ out_nibbles,  // [V, D/2]
    __half*  __restrict__ out_scales,   // [V, D/32]
    float*   __restrict__ out_r_tilde,  // [V]
    float*   __restrict__ out_w_hat_n,  // [V]
    int32_t* __restrict__ out_nonfinite // [1]
) {
    // 1 warp per row
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= V) return;
    const int lane = threadIdx.x & 31;
    const int nb   = D >> 5;

    const __nv_bfloat16* wr = w_bf16 + (size_t) row * D;
    uint8_t* nib_r          = out_nibbles + (size_t) row * (D >> 1);
    __half*  sc_r           = out_scales  + (size_t) row * nb;

    double row_res2  = 0.0;
    double row_w2    = 0.0;
    double row_what2 = 0.0;
    int    row_nf    = 0;

    for (int b = 0; b < nb; ++b) {
        const float wv = __bfloat162float(wr[(b << 5) + lane]);
        if (!isfinite(wv) || fabsf(wv) > E4H_MAX_SAFE_W_ABS) row_nf = 1;
        float amax = fabsf(wv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
            if (o > amax) amax = o;
        }
        const __half d_h = __float2half_rn(amax / 7.0f);
        const float  d_f = __half2float(d_h);
        if (!isfinite(d_f)) row_nf = 1;
        if (lane == 0) sc_r[b] = d_h;

        int32_t q = 0;
        if (d_f > 0.0f && isfinite(wv)) {
            int32_t r = __float2int_rn(wv / d_f);
            if (r > 7)  r = 7;
            if (r < -8) r = -8;
            q = r;
        }
        const uint32_t u = (uint32_t) (q + 8); // [0..15]
        const uint32_t u_hi = __shfl_down_sync(0xFFFFFFFFu, u, 16);
        if (lane < 16) {
            nib_r[(b << 4) + lane] = (uint8_t) ((u & 0xFu) | ((u_hi & 0xFu) << 4));
        }

        const double dw    = (double) wv;
        const double dwhat = (double) d_f * (double) q;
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
        row_nf    |= __shfl_down_sync(0xFFFFFFFFu, row_nf, off);
    }

    if (lane == 0) {
        const double r_raw  = sqrt(row_res2);
        const double w_norm = sqrt(row_w2);
        const double wh_n   = sqrt(row_what2);
        // Higham binary32 rounding slack: (1 + 1e-3)*r_raw + 5e-5*||w||_2 + 1e-6
        const float rt = nextafter_up_f32((float) ((1.0 + 1e-3) * r_raw + 5e-5 * w_norm + 1e-6));
        const float wn = nextafter_up_f32((float) ((1.0 + 1e-3) * wh_n + 1e-6));
        out_r_tilde[row] = rt;
        out_w_hat_n[row] = wn;
        if (row_nf || !isfinite(rt) || !isfinite(wn)) {
            atomicExch(out_nonfinite, 1);
        }
    }
}

// ============================================================================
// Custom 94%-SOL BF16 exact baseline (zero full-V logit writes for K=1).
// ============================================================================
__global__ void k_bf16_exact_block_reduce_k1(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    int32_t V,
    int32_t D,
    int32_t M,
    uint64_t* __restrict__ block_top, // [M, gridDim.x]
    const int32_t* __restrict__ row_filter // nullptr -> run all m; else run only if row_filter[m] != 0
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    if (row_filter != nullptr && row_filter[m] == 0) return;

    extern __shared__ float smem_x[];
    const float* xm = x + (size_t) m * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        smem_x[j] = xm[j];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;

    uint64_t best_key = 0ull;
    const int rows_per_block = nwarps * 4;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float dot = bf16_row_dot_warp(w_bf16 + (size_t) row * D, smem_x, D, lane);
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
        for (int w = 0; w < nwarps; ++w) {
            if (s_top[w] > bmax) bmax = s_top[w];
        }
        block_top[(size_t) m * gridDim.x + blockIdx.x] = bmax;
    }
}

__global__ void k_bf16_exact_finish_k1(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    const uint64_t*      __restrict__ block_top,
    int32_t num_blocks,
    int32_t D,
    int32_t M,
    float*   __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (row_filter != nullptr && row_filter[m] == 0) return;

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
    // Re-evaluate exact dot on the winning row with 1 warp to recover exact IEEE float bits (incl. NaN/-0)
    if (threadIdx.x < 32) {
        const int32_t win_id = unpack_id(s_best[0]);
        const float win_val  = bf16_row_dot_warp(w_bf16 + (size_t) win_id * D,
                                                 x + (size_t) m * D, D, threadIdx.x);
        if (threadIdx.x == 0) {
            out_vals[m] = win_val;
            out_ids[m]  = win_id;
        }
    }
}

// General K > 1 exact BF16 baseline (writes [M, V] logits to wb->d_u_buf then selects top-K)
__global__ void k_bf16_exact_full_logits(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    int32_t V,
    int32_t D,
    int32_t M,
    float* __restrict__ out_logits,
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    if (row_filter != nullptr && row_filter[m] == 0) return;

    extern __shared__ float smem_x[];
    const float* xm = x + (size_t) m * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        smem_x[j] = xm[j];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const int rows_per_block = nwarps * 4;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float dot = bf16_row_dot_warp(w_bf16 + (size_t) row * D, smem_x, D, lane);
            if (lane == 0) {
                out_logits[(size_t) m * V + row] = dot;
            }
        }
    }
}

// ============================================================================
// Stage 1: Q4_0(g=32) __dp4a screening kernel (M = 1..8 batched weight reuse!)
// Reads each Q4_0 weight block ONCE across all M batch rows!
// ============================================================================
template <int M_FIXED>
__global__ void k_q4_screen_dp4a(
    const uint8_t* __restrict__ q4_nibbles, // [V, D/2]
    const __half*  __restrict__ q4_scales,  // [V, D/32]
    const float*   __restrict__ r_tilde,    // [V]
    const float*   __restrict__ w_hat_norm, // [V]
    const int8_t*  __restrict__ xq,         // [M, D]
    const float*   __restrict__ xd,         // [M, D/32]
    const int32_t* __restrict__ xs,         // [M, D/32]
    const float*   __restrict__ h_norm,     // [M]
    const float*   __restrict__ h_err,      // [M]
    const int32_t* __restrict__ x_nf,       // [M]
    int32_t V,
    int32_t D,
    int32_t M_actual,
    int32_t use_exact_leader,
    float*    __restrict__ u_buf,           // [M, V]
    uint64_t* __restrict__ block_top,       // [M, gridDim.x]
    uint64_t* __restrict__ block_lb         // [M, gridDim.x] per-CTA max(L_i) for safe T = max(T_0, s_j)
) {
    const int nb = D >> 5;
    extern __shared__ uint8_t smem_raw[];
    // Layout in shared memory:
    // xq_s: [M_FIXED, D] int8 (aligned 16B)
    // xd_s: [M_FIXED, nb] float
    // xs_s: [M_FIXED, nb] int32
    int8_t*  xq_s = reinterpret_cast<int8_t*>(smem_raw);
    float*   xd_s = reinterpret_cast<float*>(xq_s + ((size_t) M_FIXED * D));
    int32_t* xs_s = reinterpret_cast<int32_t*>(xd_s + ((size_t) M_FIXED * nb));

    for (int idx = threadIdx.x; idx < M_actual * D; idx += blockDim.x) {
        xq_s[idx] = xq[idx];
    }
    for (int idx = threadIdx.x; idx < M_actual * nb; idx += blockDim.x) {
        xd_s[idx] = xd[idx];
        xs_s[idx] = xs[idx];
    }
    __syncthreads();

    float hn[M_FIXED], he[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        hn[m] = (m < M_actual) ? h_norm[m] : 0.0f;
        he[m] = (m < M_actual) ? h_err[m]  : 0.0f;
    }

    // 8 threads per row -> 4 rows per warp -> 32 rows per 256-thread CTA!
    // Each group of 8 lanes handles 1 row: lanes 0..7 stride over 32-weight blocks b = sublane, sublane+8, ...
    const int sub_lane = threadIdx.x & 7;
    const int row_in_cta = threadIdx.x >> 3; // [0..31]
    const int rows_per_cta = blockDim.x >> 3; // 32
    constexpr int UNROLL_ROWS = 4; // 128 rows per CTA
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
            const uint4* nib4 = reinterpret_cast<const uint4*>(q4_nibbles + (size_t) row * (D >> 1));
            const __half* sc_r = q4_scales + (size_t) row * nb;

            for (int b = sub_lane; b < nb; b += 8) {
                // Single 16-byte coalesced load of 32 packed 4-bit weights
                const uint4 wpack = __ldg(&nib4[b]);
                const float dw = __half2float(__ldg(&sc_r[b]));

                const int32_t wlo0 = (int32_t)(wpack.x & 0x0F0F0F0Fu);
                const int32_t wlo1 = (int32_t)(wpack.y & 0x0F0F0F0Fu);
                const int32_t wlo2 = (int32_t)(wpack.z & 0x0F0F0F0Fu);
                const int32_t wlo3 = (int32_t)(wpack.w & 0x0F0F0F0Fu);

                const int32_t whi0 = (int32_t)((wpack.x >> 4) & 0x0F0F0F0Fu);
                const int32_t whi1 = (int32_t)((wpack.y >> 4) & 0x0F0F0F0Fu);
                const int32_t whi2 = (int32_t)((wpack.z >> 4) & 0x0F0F0F0Fu);
                const int32_t whi3 = (int32_t)((wpack.w >> 4) & 0x0F0F0F0Fu);

                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    if (m >= M_actual) break;
                    const int32_t* xm_i32 = reinterpret_cast<const int32_t*>(xq_s + (size_t) m * D + (b << 5));
                    int32_t s = 0;
                    s = __dp4a(wlo0, xm_i32[0], s);
                    s = __dp4a(wlo1, xm_i32[1], s);
                    s = __dp4a(wlo2, xm_i32[2], s);
                    s = __dp4a(wlo3, xm_i32[3], s);
                    s = __dp4a(whi0, xm_i32[4], s);
                    s = __dp4a(whi1, xm_i32[5], s);
                    s = __dp4a(whi2, xm_i32[6], s);
                    s = __dp4a(whi3, xm_i32[7], s);
                    s -= 8 * xs_s[(size_t) m * nb + b]; // avoid UB signed left-shift on negative xs
                    acc[m] = fmaf((float) s, dw * xd_s[(size_t) m * nb + b], acc[m]);
                }
            }
        }

        // Reduce across the 8 sub-lanes (lockstep across full warp)
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (m >= M_actual) break;
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 4);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 2);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 1);
        }

        if (valid && sub_lane == 0) {
            const float rt = __ldg(&r_tilde[row]);
            const float wn = __ldg(&w_hat_norm[row]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (m >= M_actual) break;
                const float mid   = acc[m];
                const float delta = fmaf(rt, hn[m], wn * he[m]);
                const float ub    = mid + delta;
                const float lb    = mid - delta;
                u_buf[(size_t) m * V + row] = (isfinite(ub) && isfinite(lb)) ? ub : NAN;
                // Track argmax(mid) if exact_leader else max(L_i); always track T_0 = max(L_i)
                const float key_score = use_exact_leader ? mid : lb;
                const uint64_t k  = pack_score_id(key_score, row);
                const uint64_t kl = pack_score_id(lb, row);
                if (k  > local_top[m]) local_top[m] = k;
                if (kl > local_lb[m])  local_lb[m]  = kl;
            }
        }
    }

    // CTA-wide reduction of local_top[m] and local_lb[m] across the 32 row-leaders (sub_lane == 0)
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

// ============================================================================
// Stage 1 (FP32-x variant): Q4_0(g=32) direct FP32 x screening (zero x-error).
// ============================================================================
__global__ void k_q4_screen_fp32_m1(
    const uint8_t* __restrict__ q4_nibbles,
    const __half*  __restrict__ q4_scales,
    const float*   __restrict__ r_tilde,
    const float*   __restrict__ x,
    const float*   __restrict__ h_norm,
    int32_t V,
    int32_t D,
    int32_t use_exact_leader,
    float*    __restrict__ u_buf,
    uint64_t* __restrict__ block_top,
    uint64_t* __restrict__ block_lb
) {
    const int nb = D >> 5;
    extern __shared__ float sx[];
    for (int j = threadIdx.x; j < D; j += blockDim.x) sx[j] = x[j];
    __syncthreads();

    const float hn = h_norm[0];
    const int sub_lane   = threadIdx.x & 7;
    const int row_in_cta = threadIdx.x >> 3;
    const int rows_per_cta = blockDim.x >> 3;
    constexpr int UNROLL_ROWS = 4;
    const int base_row = blockIdx.x * (rows_per_cta * UNROLL_ROWS);

    uint64_t local_top = 0ull;
    uint64_t local_lb  = 0ull;

    for (int u = 0; u < UNROLL_ROWS; ++u) {
        const int row = base_row + u * rows_per_cta + row_in_cta;
        const bool valid = (row < V);

        float acc = 0.0f;
        if (valid) {
            const uint4* nib4  = reinterpret_cast<const uint4*>(q4_nibbles + (size_t) row * (D >> 1));
            const __half* sc_r = q4_scales + (size_t) row * nb;

            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 wp = __ldg(&nib4[b]);
                const float dw = __half2float(__ldg(&sc_r[b]));
                const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
                const float* xb = sx + (b << 5);
                float bsum = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t w = words[wi];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float qlo = (float)((int)((w >> (k * 8)) & 0xFu) - 8);
                        const float qhi = (float)((int)((w >> (k * 8 + 4)) & 0xFu) - 8);
                        bsum = fmaf(qlo, xb[wi * 4 + k], bsum);
                        bsum = fmaf(qhi, xb[16 + wi * 4 + k], bsum);
                    }
                }
                acc = fmaf(bsum, dw, acc);
            }
        }

        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);

        if (valid && sub_lane == 0) {
            const float delta = __ldg(&r_tilde[row]) * hn;
            const float ub = acc + delta;
            const float lb = acc - delta;
            u_buf[row] = (isfinite(ub) && isfinite(lb)) ? ub : NAN;
            const float key_score = use_exact_leader ? acc : lb;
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

// ============================================================================
// Stage 1.5: Exact-Leader evaluation (Theorem 1 — 4 KiB read per token!).
// Finds top-K distinct CTA leaders from block_top[M, num_blocks], evaluates
// exact BF16 dot products on those K rows, and sets thresh[m] = min_{r=1..K} s_exact.
// When use_exact_leader == 0 (K == 1 ablation Arm A), uses max(lb) directly.
// ============================================================================
__global__ void k_bf16_exact_leader_seed(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    const uint64_t*      __restrict__ block_top, // [M, num_blocks]
    const uint64_t*      __restrict__ block_lb,  // [M, num_blocks]
    const int32_t*       __restrict__ x_nf,      // [M]
    int32_t num_blocks,
    int32_t D,
    int32_t M,
    int32_t K,
    int32_t use_exact_leader,
    float*   __restrict__ out_thresh,            // [M]
    int32_t* __restrict__ out_overflow           // [M]
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (x_nf[m] != 0) {
        if (threadIdx.x == 0) {
            out_overflow[m] = 1;
            out_thresh[m]   = NAN;
        }
        return;
    }
    if (num_blocks < K) {
        if (threadIdx.x == 0) {
            out_overflow[m] = 1;
            out_thresh[m]   = NAN;
        }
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
            for (int p = 0; p < r; ++p) {
                if (s_chosen[p] == id) { dup = true; break; }
            }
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
        if (threadIdx.x == 0) {
            s_chosen[r] = unpack_id(s_best[0]);
        }
        __syncthreads();
    }

    if (!use_exact_leader && K == 1) {
        // Arm A (max(lb)): decode float from s_best[0] upper 32 bits
        if (threadIdx.x == 0) {
            uint32_t ord = (uint32_t)(s_best[0] >> 32);
            if (ord == 0u) {
                out_overflow[m] = 1;
                out_thresh[m]   = NAN;
            } else {
                uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
                float lb = __uint_as_float(ord ^ mask);
                out_thresh[m] = lb;
            }
        }
        return;
    }

    // Evaluate exact BF16 dot product on the K leader rows (8 warps in parallel!)
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const float* xm   = x + (size_t) m * D;

    __shared__ float s_exact[64];
    for (int r = warp_id; r < K; r += nwarps) {
        const int32_t id = s_chosen[r];
        const float val  = bf16_row_dot_warp(w_bf16 + (size_t) id * D, xm, D, lane);
        if (lane == 0) s_exact[r] = val;
    }
    __syncthreads();

    // Also reduce T_0 = max_i L_i for K == 1 safe threshold T = max(T_0, s_j)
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
        bool bad  = false;
        for (int r = 0; r < K; ++r) {
            float v = s_exact[r];
            if (!isfinite(v)) bad = true;
            if (v < tau) tau = v;
        }
        if (K == 1 && isfinite(t0_val) && t0_val > tau) tau = t0_val; // Theorem 1: T = max(T_0, s_j)
        if (bad) {
            out_overflow[m] = 1;
            out_thresh[m]   = NAN;
        } else {
            out_thresh[m] = tau;
        }
    }
}

// ============================================================================
// Stage 2: Exact BF16 verify on surviving candidates ONLY.
// ============================================================================
__global__ void k_bf16_verify_cands(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ x,
    const int32_t*       __restrict__ cand_ids,    // [M, max_cand]
    const int32_t*       __restrict__ cand_counts, // [M]
    const int32_t*       __restrict__ overflow,    // [M]
    int32_t D,
    int32_t M,
    int32_t max_cand,
    float* __restrict__ cand_vals                  // [M, max_cand] (reuses d_u_buf!)
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    if (overflow[m] != 0) return;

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
        const float dot   = bf16_row_dot_warp(w_bf16 + (size_t) row * D, xm, D, lane);
        if (lane == 0) cvals[p] = dot;
    }
}

// Record survivor counts & check if any batch row needs fallback (zero host sync!)
__global__ void k_finalize_stats(
    const int32_t* __restrict__ cand_counts,
    int32_t*       __restrict__ overflow,
    int32_t M,
    int32_t K,
    int32_t max_cand,
    int32_t* __restrict__ out_survivors,
    int32_t* __restrict__ out_fallbacks
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int32_t cnt = cand_counts[m];
    int32_t ovf = overflow[m];
    if (cnt < K || cnt > max_cand) {
        ovf = 1;
        overflow[m] = 1;
    }
    if (out_survivors) out_survivors[m] = ovf ? -1 : cnt;
    if (out_fallbacks) out_fallbacks[m] = ovf;
}

} // namespace e4h

extern "C" {

cudaError_t e4h_pack_bf16_q4(const __nv_bfloat16* d_w_bf16, int32_t V, int32_t D,
                             e4h_bf16_q4_weights_t* out_w, cudaStream_t stream) {
    if (!d_w_bf16 || !out_w || V <= 0 || D <= 0 || (D % 32) != 0) return cudaErrorInvalidValue;
    memset(out_w, 0, sizeof(*out_w));
    out_w->V = V;
    out_w->D = D;
    out_w->d_w_bf16 = d_w_bf16;

    cudaError_t err;
    int32_t* d_nf = nullptr;
    #define ALLOC(ptr, sz) do { err = cudaMalloc((void**)&(ptr), (size_t)(sz)); if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_bf16_q4(out_w); return err; } } while(0)
    ALLOC(out_w->d_q4_nibbles, (size_t) V * (D / 2));
    ALLOC(out_w->d_q4_scales,  (size_t) V * (D / 32) * sizeof(__half));
    ALLOC(out_w->d_r_tilde,    (size_t) V * sizeof(float));
    ALLOC(out_w->d_w_hat_norm, (size_t) V * sizeof(float));
    ALLOC(d_nf, sizeof(int32_t));
    #undef ALLOC

    cudaMemsetAsync(d_nf, 0, sizeof(int32_t), stream);
    const int warps_per_blk = 8;
    const int grid = (V + warps_per_blk - 1) / warps_per_blk;
    e4h::k_pack_bf16_q4<<<grid, warps_per_blk * 32, 0, stream>>>(
        d_w_bf16, V, D, out_w->d_q4_nibbles, out_w->d_q4_scales,
        out_w->d_r_tilde, out_w->d_w_hat_norm, d_nf
    );
    int32_t h_nf = 0;
    err = cudaMemcpyAsync(&h_nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_nf);
    out_w->has_nonfinite = h_nf;
    return err;
}

void e4h_free_bf16_q4(e4h_bf16_q4_weights_t* w) {
    if (!w) return;
    cudaFree(w->d_q4_nibbles);
    cudaFree(w->d_q4_scales);
    cudaFree(w->d_r_tilde);
    cudaFree(w->d_w_hat_norm);
    memset(w, 0, sizeof(*w));
}

cudaError_t e4h_bf16_exact_baseline(const __nv_bfloat16* d_w_bf16, const float* d_x,
                                    int32_t V, int32_t D, int32_t M, int32_t K,
                                    float* d_out_vals, int32_t* d_out_ids,
                                    e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!d_w_bf16 || !d_x || !d_out_vals || !d_out_ids || !wb) return cudaErrorInvalidValue;
    const int rows_per_blk = 32; // 8 warps * 4 rows
    const int num_blocks = (V + rows_per_blk - 1) / rows_per_blk;
    const size_t smem = (size_t) D * sizeof(float);

    if (K == 1) {
        dim3 grid(num_blocks, M);
        e4h::k_bf16_exact_block_reduce_k1<<<grid, 256, smem, stream>>>(
            d_w_bf16, d_x, V, D, M, wb->d_block_top, nullptr
        );
        e4h::k_bf16_exact_finish_k1<<<M, 256, 0, stream>>>(
            d_w_bf16, d_x, wb->d_block_top, num_blocks, D, M, d_out_vals, d_out_ids, nullptr
        );
    } else {
        dim3 grid(num_blocks, M);
        e4h::k_bf16_exact_full_logits<<<grid, 256, smem, stream>>>(
            d_w_bf16, d_x, V, D, M, wb->d_u_buf, nullptr
        );
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, nullptr
        );
    }
    return cudaGetLastError();
}

cudaError_t e4h_bf16_cublas_baseline(cublasHandle_t handle, const __nv_bfloat16* d_w_bf16,
                                     const __nv_bfloat16* d_x_bf16, int32_t V, int32_t D,
                                     int32_t M, int32_t K, float* d_out_vals, int32_t* d_out_ids,
                                     e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!handle || !d_w_bf16 || !d_x_bf16 || !wb) return cudaErrorInvalidValue;
    cudaError_t err = e4h_work_buffer_ensure_cublas(wb);
    if (err != cudaSuccess) return err;

    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major C[M, V] = X[M, D] * W[V, D]^T  <=>  Col-major C^T[V, M] = W^T[V, D]^T * X^T[D, M]
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        V, M, D,
        &alpha,
        d_w_bf16, CUDA_R_16BF, D,
        d_x_bf16, CUDA_R_16BF, D,
        &beta,
        wb->d_cublas_logits, CUDA_R_32F, V,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;

    e4h::k_logits_topk<<<M, 256, 0, stream>>>(
        wb->d_cublas_logits, V, M, K, d_out_vals, d_out_ids, nullptr
    );
    return cudaGetLastError();
}

cudaError_t e4h_bf16_q4_forward(const e4h_bf16_q4_weights_t* w, const float* d_x,
                                int32_t M, int32_t K, e4h_q4_mode_t mode,
                                int32_t use_exact_leader,
                                float* d_out_vals, int32_t* d_out_ids,
                                int32_t* d_out_survivors, int32_t* d_out_fallbacks,
                                e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!w || !d_x || !wb || M <= 0 || M > wb->M_cap || K <= 0 || K > 64 ||
        w->V > wb->V_cap || w->D > wb->D_cap || w->D > 8192 || K > w->V || wb->max_cand > wb->V_cap) {
        return cudaErrorInvalidValue;
    }
    const int32_t V = w->V;
    const int32_t D = w->D;

    // Non-finite / out-of-domain weight guard: deterministic exact path + explicit int32 fallback=1
    if (w->has_nonfinite) {
        if (d_out_survivors) e4h::k_fill_i32<<<(M + 31) / 32, 32, 0, stream>>>(d_out_survivors, -1, M);
        if (d_out_fallbacks) e4h::k_fill_i32<<<(M + 31) / 32, 32, 0, stream>>>(d_out_fallbacks,  1, M);
        return e4h_bf16_exact_baseline(w->d_w_bf16, d_x, V, D, M, K, d_out_vals, d_out_ids, wb, stream);
    }

    // Clear per-call counters
    cudaMemsetAsync(wb->d_cand_counts, 0, (size_t) M * sizeof(int32_t), stream);
    cudaMemsetAsync(wb->d_overflow,    0, (size_t) M * sizeof(int32_t), stream);

    // Stage 0: Activation norms, Q8_1 quantization, and non-finite/no-overflow domain detection
    e4h::k_prep_activations<<<M, 256, 0, stream>>>(
        d_x, nullptr, M, D,
        wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm, nullptr,
        wb->d_xq, wb->d_xd, wb->d_xs, wb->d_x_nonfinite
    );

    // Stage 1: Q4_0(g=32) screening (SMEM-safe batch tiling <= 44 KiB)
    const int rows_per_cta = 128; // 32 row-groups * 4 unroll
    const int num_blocks   = (V + rows_per_cta - 1) / rows_per_cta;
    const int nb           = D / 32;
    const size_t row_smem  = (size_t) D + (size_t) nb * (sizeof(float) + sizeof(int32_t));
    const int max_m_tile   = (row_smem * 8 <= 45056) ? 8 : ((row_smem * 4 <= 45056) ? 4 : 1);

    if (mode == E4H_Q4_FP32 && M == 1) {
        const size_t smem = (size_t) D * sizeof(float);
        e4h::k_q4_screen_fp32_m1<<<num_blocks, 256, smem, stream>>>(
            w->d_q4_nibbles, w->d_q4_scales, w->d_r_tilde,
            d_x, wb->d_h_norm, V, D, use_exact_leader,
            wb->d_u_buf, wb->d_block_top, wb->d_block_lb
        );
    } else {
        for (int m0 = 0; m0 < M; m0 += max_m_tile) {
            const int mc = (M - m0 < max_m_tile) ? (M - m0) : max_m_tile;
            auto launch_dp4a = [&](auto m_tag) {
                constexpr int MF = decltype(m_tag)::value;
                const size_t smem = (size_t) MF * row_smem;
                e4h::k_q4_screen_dp4a<MF><<<num_blocks, 256, smem, stream>>>(
                    w->d_q4_nibbles, w->d_q4_scales, w->d_r_tilde, w->d_w_hat_norm,
                    wb->d_xq + (size_t) m0 * D, wb->d_xd + (size_t) m0 * nb, wb->d_xs + (size_t) m0 * nb,
                    wb->d_h_norm + m0, wb->d_h_err_norm + m0, wb->d_x_nonfinite + m0,
                    V, D, mc, use_exact_leader,
                    wb->d_u_buf + (size_t) m0 * V, wb->d_block_top + (size_t) m0 * num_blocks,
                    wb->d_block_lb + (size_t) m0 * num_blocks
                );
            };
            if (mc == 1)      launch_dp4a(std::integral_constant<int, 1>{});
            else if (mc <= 4) launch_dp4a(std::integral_constant<int, 4>{});
            else              launch_dp4a(std::integral_constant<int, 8>{});
        }
    }

    // Stage 1.5: Exact-Leader evaluation (Theorem 1: T = max(T_0, s_j)) -> sound threshold tau_m
    e4h::k_bf16_exact_leader_seed<<<M, 256, 0, stream>>>(
        w->d_w_bf16, d_x, wb->d_block_top, wb->d_block_lb, wb->d_x_nonfinite,
        num_blocks, D, M, K, use_exact_leader, wb->d_thresh, wb->d_overflow
    );

    // Stage 2A: Warp-aggregated candidate filter
    {
        const int fgrid = (V + 255) / 256;
        dim3 grid(fgrid > 256 ? 256 : fgrid, M);
        e4h::k_filter_candidates<<<grid, 256, 0, stream>>>(
            wb->d_u_buf, wb->d_thresh, wb->d_x_nonfinite,
            V, M, wb->max_cand, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow
        );
    }

    // Check overflow & record stats (device-only, zero host sync, supports arbitrary M)
    e4h::k_finalize_stats<<<(M + 31) / 32, 32, 0, stream>>>(
        wb->d_cand_counts, wb->d_overflow, M, K, wb->max_cand, d_out_survivors, d_out_fallbacks
    );

    // Stage 2B: Exact BF16 verify on surviving candidates ONLY (reuses d_u_buf for cand_vals)
    {
        dim3 vgrid(64, M);
        e4h::k_bf16_verify_cands<<<vgrid, 256, 0, stream>>>(
            w->d_w_bf16, d_x, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
            D, M, wb->max_cand, wb->d_u_buf
        );
    }

    // Stage 2C: Deterministic top-K reduction over verified candidates
    e4h::k_select_topk_from_cands<<<M, 256, 0, stream>>>(
        wb->d_u_buf, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
        M, K, wb->max_cand, d_out_vals, d_out_ids
    );

    // Stage 3: Zero-host-sync device fallback ONLY for rows where overflow[m] != 0
    // Capped at 140 grid-stride CTAs so non-overflow rows exit in <2 us!
    const int fb_raw    = (V + 31) / 32;
    const int fb_blocks = fb_raw > 140 ? 140 : fb_raw;
    const size_t smem   = (size_t) D * sizeof(float);
    if (K == 1) {
        dim3 grid(fb_blocks, M);
        e4h::k_bf16_exact_block_reduce_k1<<<grid, 256, smem, stream>>>(
            w->d_w_bf16, d_x, V, D, M, wb->d_block_top, wb->d_overflow
        );
        e4h::k_bf16_exact_finish_k1<<<M, 256, 0, stream>>>(
            w->d_w_bf16, d_x, wb->d_block_top, fb_blocks, D, M, d_out_vals, d_out_ids, wb->d_overflow
        );
    } else {
        dim3 grid(fb_blocks, M);
        e4h::k_bf16_exact_full_logits<<<grid, 256, smem, stream>>>(
            w->d_w_bf16, d_x, V, D, M, wb->d_u_buf, wb->d_overflow
        );
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, wb->d_overflow
        );
    }

    return cudaGetLastError();
}

} // extern "C"

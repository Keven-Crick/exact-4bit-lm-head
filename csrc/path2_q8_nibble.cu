// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// path2_q8_nibble.cu: Path 2 — Q8_0(g=32) -> 4+4 lossless nibble-split + exact_leader
//
// Zero extra weight storage: each Q8_0(g=32) block (34 bytes = 2B fp16 scale + 32B int8)
// is losslessly split into Plane A (16B high nibbles + 2B fp16 scale = 18B, read on Stage 1)
// and Plane B (16B low nibbles, untouched on Stage 1 and read ONLY for ~0.1% surviving rows).
//
// Bijection: u = q + 128 in [0..255], h = u >> 4 in [0..15], l = u & 15 in [0..15]
//   q = (16*h - 120.5) + (l - 7.5),  |l - 7.5| <= 7.5.
// Supports both:
//   - E4H_RAD_CS: tighter FP64-derived per-row Euclidean residual norm r_tilde + w_hat_norm (+0.33%-0.37% allocated norms)
//   - E4H_RAD_L1_NO_RES_NORM: block-wise L1 residual bound (0.00% extra weight-plane bytes; skips r_tilde reads, reads w_hat_norm for DP4A x-error)

#include "common.cuh"
#include <string.h>
#include <type_traits>

namespace e4h {

// ============================================================================
// Deterministic Q8_0(g=32) exact row dot product (1 warp per row).
// Two identical entry points:
//  - q8_row_dot_warp_direct: reads contiguous int8[D] + half[D/32] (baseline)
//  - q8_row_dot_warp_reconstruct: reconstructs q = 16*h + l - 128 from Plane A + Plane B
// Both execute the EXACT same per-lane block loop and warp reduction -> 0 ULP bit-identical!
// ============================================================================
__device__ __forceinline__ float q8_row_dot_warp_direct(
    const int8_t* __restrict__ q8_row,
    const __half* __restrict__ sc_row,
    const float*  __restrict__ x_row,
    int32_t D,
    int lane
) {
    // Coalesced 16-byte loads: 16 int8s per lane -> 512 bytes per warp per step (95%-SOL baseline!)
    const int n_vec = D >> 4; // D / 16 (2 vectors per 32-weight block)
    const uint4* q4  = reinterpret_cast<const uint4*>(q8_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    float acc = 0.0f;
    for (int v = lane; v < n_vec; v += 32) {
        const int b = v >> 1;
        const float dw = __half2float(__ldg(&sc_row[b]));
        const uint4 wv = __ldg(&q4[v]);
        const int8_t* qb = reinterpret_cast<const int8_t*>(&wv);
        const float4 xa = x4[(v << 2) + 0];
        const float4 xb = x4[(v << 2) + 1];
        const float4 xc = x4[(v << 2) + 2];
        const float4 xd = x4[(v << 2) + 3];
        float bsum = 0.0f;
        bsum = fmaf((float) qb[0],  xa.x, bsum); bsum = fmaf((float) qb[1],  xa.y, bsum);
        bsum = fmaf((float) qb[2],  xa.z, bsum); bsum = fmaf((float) qb[3],  xa.w, bsum);
        bsum = fmaf((float) qb[4],  xb.x, bsum); bsum = fmaf((float) qb[5],  xb.y, bsum);
        bsum = fmaf((float) qb[6],  xb.z, bsum); bsum = fmaf((float) qb[7],  xb.w, bsum);
        bsum = fmaf((float) qb[8],  xc.x, bsum); bsum = fmaf((float) qb[9],  xc.y, bsum);
        bsum = fmaf((float) qb[10], xc.z, bsum); bsum = fmaf((float) qb[11], xc.w, bsum);
        bsum = fmaf((float) qb[12], xd.x, bsum); bsum = fmaf((float) qb[13], xd.y, bsum);
        bsum = fmaf((float) qb[14], xd.z, bsum); bsum = fmaf((float) qb[15], xd.w, bsum);
        acc = fmaf(bsum, dw, acc);
    }
    return warp_sum_f32(acc);
}

__device__ __forceinline__ float q8_row_dot_warp_reconstruct(
    const uint8_t* __restrict__ hi_row, // [D/2]
    const uint8_t* __restrict__ lo_row, // [D/2]
    const __half*  __restrict__ sc_row, // [D/32]
    const float*   __restrict__ x_row,  // [D]
    int32_t D,
    int lane
) {
    // Identical lane stride and FMA order as q8_row_dot_warp_direct -> 0 ULP bit-identical!
    const int n_vec = D >> 4;
    const uint4* hi4 = reinterpret_cast<const uint4*>(hi_row);
    const uint4* lo4 = reinterpret_cast<const uint4*>(lo_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    float acc = 0.0f;
    for (int v = lane; v < n_vec; v += 32) {
        const int b     = v >> 1;
        const int shift = (v & 1) << 2;
        const float dw  = __half2float(__ldg(&sc_row[b]));
        const uint4 hv  = __ldg(&hi4[b]);
        const uint4 lv  = __ldg(&lo4[b]);
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(&hv);
        const uint8_t* lb = reinterpret_cast<const uint8_t*>(&lv);
        const float4 xa = x4[(v << 2) + 0];
        const float4 xb = x4[(v << 2) + 1];
        const float4 xc = x4[(v << 2) + 2];
        const float4 xd = x4[(v << 2) + 3];
        auto rec = [&](int k) -> float {
            int h = (hb[k] >> shift) & 0xF;
            int l = (lb[k] >> shift) & 0xF;
            return (float)(((h << 4) | l) - 128);
        };
        float bsum = 0.0f;
        bsum = fmaf(rec(0),  xa.x, bsum); bsum = fmaf(rec(1),  xa.y, bsum);
        bsum = fmaf(rec(2),  xa.z, bsum); bsum = fmaf(rec(3),  xa.w, bsum);
        bsum = fmaf(rec(4),  xb.x, bsum); bsum = fmaf(rec(5),  xb.y, bsum);
        bsum = fmaf(rec(6),  xb.z, bsum); bsum = fmaf(rec(7),  xb.w, bsum);
        bsum = fmaf(rec(8),  xc.x, bsum); bsum = fmaf(rec(9),  xc.y, bsum);
        bsum = fmaf(rec(10), xc.z, bsum); bsum = fmaf(rec(11), xc.w, bsum);
        bsum = fmaf(rec(12), xd.x, bsum); bsum = fmaf(rec(13), xd.y, bsum);
        bsum = fmaf(rec(14), xd.z, bsum); bsum = fmaf(rec(15), xd.w, bsum);
        acc = fmaf(bsum, dw, acc);
    }
    return warp_sum_f32(acc);
}

// ============================================================================
// Offline lossless 4+4 nibble-split packer for Q8_0(g=32).
// ============================================================================
__global__ void k_pack_q8_nibble(
    const int8_t* __restrict__ q8_codes,  // [V, D]
    const __half* __restrict__ q8_scales, // [V, D/32]
    int32_t V,
    int32_t D,
    uint8_t* __restrict__ out_hi,         // [V, D/2]
    __half*  __restrict__ out_scales,     // [V, D/32]
    uint8_t* __restrict__ out_lo,         // [V, D/2]
    float*   __restrict__ out_r_tilde,    // [V]
    float*   __restrict__ out_w_hat_n,    // [V]
    int32_t* __restrict__ out_nonfinite   // [1]
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= V) return;
    const int lane = threadIdx.x & 31;
    const int nb   = D >> 5;

    const int8_t* qr = q8_codes  + (size_t) row * D;
    const __half* sr = q8_scales + (size_t) row * nb;
    uint8_t* hir     = out_hi     + (size_t) row * (D >> 1);
    uint8_t* lor     = out_lo     + (size_t) row * (D >> 1);
    __half*  osr     = out_scales + (size_t) row * nb;

    double row_res2  = 0.0;
    double row_w2    = 0.0;
    double row_what2 = 0.0;
    int    row_nf    = 0;

    for (int b = 0; b < nb; ++b) {
        const __half d_h = sr[b];
        const float  d_f = __half2float(d_h);
        if (!isfinite(d_f) || fabsf(d_f) > (E4H_MAX_SAFE_W_ABS / 128.0f)) row_nf = 1;
        if (lane == 0) osr[b] = d_h;

        const int32_t q = (int32_t) qr[(b << 5) + lane];
        const uint32_t u = (uint32_t) (q + 128);
        const uint32_t h = (u >> 4) & 0xFu;
        const uint32_t l = u & 0xFu;

        const uint32_t h_hi = __shfl_down_sync(0xFFFFFFFFu, h, 16);
        const uint32_t l_hi = __shfl_down_sync(0xFFFFFFFFu, l, 16);
        if (lane < 16) {
            hir[(b << 4) + lane] = (uint8_t) (h | (h_hi << 4));
            lor[(b << 4) + lane] = (uint8_t) (l | (l_hi << 4));
        }

        // Exact decomposition: q = (16*h - 120.5) + (l - 7.5)
        const double dw    = (double) d_f * (double) q;
        const double dwhat = (double) d_f * (16.0 * (double) h - 120.5);
        const double dres  = (double) d_f * ((double) l - 7.5);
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
        const float rt = nextafter_up_f32((float) ((1.0 + 1e-3) * sqrt(row_res2) + 5e-5 * sqrt(row_w2) + 1e-6));
        const float wn = nextafter_up_f32((float) ((1.0 + 1e-3) * sqrt(row_what2) + 1e-6));
        out_r_tilde[row] = rt;
        out_w_hat_n[row] = wn;
        if (row_nf || !isfinite(rt) || !isfinite(wn)) atomicExch(out_nonfinite, 1);
    }
}

// ============================================================================
// Exact Q8_0(g=32) baseline (direct or reconstructed from Plane A + Plane B).
// ============================================================================
template <bool RECONSTRUCT>
__global__ void k_q8_exact_block_reduce_k1(
    const int8_t*  __restrict__ q8_codes,
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const __half*  __restrict__ scales,
    const float*   __restrict__ x,
    int32_t V,
    int32_t D,
    int32_t M,
    uint64_t* __restrict__ block_top,
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    if (row_filter != nullptr && row_filter[m] == 0) return;

    extern __shared__ float smem_x[];
    const float* xm = x + (size_t) m * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) smem_x[j] = xm[j];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const int nb      = D >> 5;
    const int rows_per_block = nwarps * 4;
    uint64_t best_key = 0ull;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            float dot;
            if constexpr (RECONSTRUCT) {
                dot = q8_row_dot_warp_reconstruct(
                    hi_plane + (size_t) row * (D >> 1),
                    lo_plane + (size_t) row * (D >> 1),
                    scales   + (size_t) row * nb, smem_x, D, lane);
            } else {
                dot = q8_row_dot_warp_direct(
                    q8_codes + (size_t) row * D,
                    scales   + (size_t) row * nb, smem_x, D, lane);
            }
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

template <bool RECONSTRUCT>
__global__ void k_q8_exact_finish_k1(
    const int8_t*  __restrict__ q8_codes,
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const __half*  __restrict__ scales,
    const float*   __restrict__ x,
    const uint64_t* __restrict__ block_top,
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
    if (threadIdx.x < 32) {
        const int32_t win_id = unpack_id(s_best[0]);
        const int nb = D >> 5;
        float win_val;
        if constexpr (RECONSTRUCT) {
            win_val = q8_row_dot_warp_reconstruct(
                hi_plane + (size_t) win_id * (D >> 1),
                lo_plane + (size_t) win_id * (D >> 1),
                scales   + (size_t) win_id * nb,
                x + (size_t) m * D, D, threadIdx.x);
        } else {
            win_val = q8_row_dot_warp_direct(
                q8_codes + (size_t) win_id * D,
                scales   + (size_t) win_id * nb,
                x + (size_t) m * D, D, threadIdx.x);
        }
        if (threadIdx.x == 0) {
            out_vals[m] = win_val;
            out_ids[m]  = win_id;
        }
    }
}

template <bool RECONSTRUCT>
__global__ void k_q8_exact_full_logits(
    const int8_t*  __restrict__ q8_codes,
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const __half*  __restrict__ scales,
    const float*   __restrict__ x,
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
    for (int j = threadIdx.x; j < D; j += blockDim.x) smem_x[j] = xm[j];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const int nb      = D >> 5;
    const int rows_per_block = nwarps * 4;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            float dot;
            if constexpr (RECONSTRUCT) {
                dot = q8_row_dot_warp_reconstruct(
                    hi_plane + (size_t) row * (D >> 1),
                    lo_plane + (size_t) row * (D >> 1),
                    scales   + (size_t) row * nb, smem_x, D, lane);
            } else {
                dot = q8_row_dot_warp_direct(
                    q8_codes + (size_t) row * D,
                    scales   + (size_t) row * nb, smem_x, D, lane);
            }
            if (lane == 0) out_logits[(size_t) m * V + row] = dot;
        }
    }
}

// ============================================================================
// Stage 1: Q8_0(g=32) Plane-A-only 4-bit __dp4a screening (reads ONLY 18B/block!).
// Plane B (low nibbles, 16B/block) is completely untouched.
// ============================================================================
template <int M_FIXED, bool L1_NO_RES_NORM, bool WRITE_LB = false>
__global__ void k_q8_nibble_screen_dp4a(
    const uint8_t* __restrict__ hi_plane,   // [V, D/2]
    const __half*  __restrict__ scales,     // [V, D/32]
    const float*   __restrict__ r_tilde,    // [V] (used if !L1_NO_RES_NORM)
    const float*   __restrict__ w_hat_norm, // [V]
    const int8_t*  __restrict__ xq,         // [M, D]
    const float*   __restrict__ xd,         // [M, D/32]
    const int32_t* __restrict__ xs,         // [M, D/32]
    const float*   __restrict__ h_norm,     // [M]
    const float*   __restrict__ h_err,      // [M]
    const float*   __restrict__ h_blk_l1,   // [M, D/32] (used if L1_NO_RES_NORM)
    int32_t V,
    int32_t D,
    int32_t M_actual,
    int32_t use_exact_leader,
    float*    __restrict__ u_buf,           // [M, V]
    float*    __restrict__ l_buf,           // [M, V] or nullptr when !WRITE_LB
    uint64_t* __restrict__ block_top,       // [M, gridDim.x]
    uint64_t* __restrict__ block_lb         // [M, gridDim.x]
) {
    const int nb = D >> 5;
    extern __shared__ uint8_t smem_raw[];
    int8_t*  xq_s = reinterpret_cast<int8_t*>(smem_raw);
    float*   xd_s = reinterpret_cast<float*>(xq_s + (size_t) M_FIXED * D);
    int32_t* xs_s = reinterpret_cast<int32_t*>(xd_s + (size_t) M_FIXED * nb);
    float*   l1_s = reinterpret_cast<float*>(xs_s + (size_t) M_FIXED * nb);

    for (int idx = threadIdx.x; idx < M_actual * D; idx += blockDim.x) xq_s[idx] = xq[idx];
    for (int idx = threadIdx.x; idx < M_actual * nb; idx += blockDim.x) {
        xd_s[idx] = xd[idx];
        xs_s[idx] = xs[idx];
        if constexpr (L1_NO_RES_NORM) l1_s[idx] = h_blk_l1[idx];
    }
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
        float l1_acc[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) { acc[m] = 0.0f; l1_acc[m] = 0.0f; }

        if (valid) {
            const uint4* hi4   = reinterpret_cast<const uint4*>(hi_plane + (size_t) row * (D >> 1));
            const __half* sc_r = scales + (size_t) row * nb;

            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 wpack = __ldg(&hi4[b]);
                const float dw = __half2float(__ldg(&sc_r[b]));
                const float adw = fabsf(dw);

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
                    // Midpoint weight is (16*h - 120.5) * dw -> dot = (16*s - 120.5*xs) * (dw * dx)
                    const float blk_dot = (16.0f * (float) s - 120.5f * (float) xs_s[(size_t) m * nb + b]) *
                                          (dw * xd_s[(size_t) m * nb + b]);
                    acc[m] += blk_dot;
                    if constexpr (L1_NO_RES_NORM) {
                        l1_acc[m] = fmaf(adw, l1_s[(size_t) m * nb + b], l1_acc[m]);
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (m >= M_actual) break;
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 4);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 2);
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], 1);
            if constexpr (L1_NO_RES_NORM) {
                l1_acc[m] += __shfl_down_sync(0xFFFFFFFFu, l1_acc[m], 4);
                l1_acc[m] += __shfl_down_sync(0xFFFFFFFFu, l1_acc[m], 2);
                l1_acc[m] += __shfl_down_sync(0xFFFFFFFFu, l1_acc[m], 1);
            }
        }

        if (valid && sub_lane == 0) {
            const float rt = L1_NO_RES_NORM ? 0.0f : __ldg(&r_tilde[row]);
            const float wn = __ldg(&w_hat_norm[row]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (m >= M_actual) break;
                const float mid = acc[m];
                float delta;
                if constexpr (L1_NO_RES_NORM) {
                    // Sound L1 + activation quantization bound: 7.51 * sum_b |d_b|*||x_b||_1 + ||w_hat||_2*||x - x_hat||_2 + 1e-5
                    // Exact kernel reduction depth is n <= 40 at D <= 8192 (128 * gamma_40 = 3.05e-4 << 0.01).
                    delta = fmaf(7.51f, l1_acc[m], wn * he[m] + 1e-5f);
                } else {
                    delta = fmaf(rt, hn[m], wn * he[m]);
                }
                const float ub = mid + delta;
                const float lb = mid - delta;
                const bool ok  = isfinite(ub) && isfinite(lb);
                u_buf[(size_t) m * V + row] = ok ? ub : NAN;
                if constexpr (WRITE_LB) {
                    l_buf[(size_t) m * V + row] = ok ? lb : NAN;
                }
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

// ============================================================================
// Stage 1.5: Exact-Leader evaluation for Q8_0 (reconstructs leader row from Plane A+B)
// ============================================================================
__global__ void k_q8_exact_leader_seed(
    const uint8_t*  __restrict__ hi_plane,
    const uint8_t*  __restrict__ lo_plane,
    const __half*   __restrict__ scales,
    const float*    __restrict__ x,
    const uint64_t* __restrict__ block_top,
    const uint64_t* __restrict__ block_lb,
    const int32_t*  __restrict__ x_nf,
    int32_t num_blocks,
    int32_t D,
    int32_t M,
    int32_t K,
    int32_t use_exact_leader,
    float*   __restrict__ out_thresh,
    int32_t* __restrict__ out_overflow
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
    const int nb      = D >> 5;
    const float* xm   = x + (size_t) m * D;

    __shared__ float s_exact[64];
    for (int r = warp_id; r < K; r += nwarps) {
        const int32_t id = s_chosen[r];
        const float val = q8_row_dot_warp_reconstruct(
            hi_plane + (size_t) id * (D >> 1),
            lo_plane + (size_t) id * (D >> 1),
            scales   + (size_t) id * nb, xm, D, lane);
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

// Stage 2: Exact Q8_0 candidate replay from Plane A + Plane B
__global__ void k_q8_verify_cands(
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const __half*  __restrict__ scales,
    const float*   __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_counts,
    const int32_t* __restrict__ overflow,
    int32_t D,
    int32_t M,
    int32_t max_cand,
    float* __restrict__ cand_vals
) {
    const int m = blockIdx.y;
    if (m >= M || overflow[m] != 0) return;
    const int n = cand_counts[m];
    if (n <= 0 || n > max_cand) return;

    const int warp_global  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int stride_warps = gridDim.x * (blockDim.x >> 5);
    const int lane         = threadIdx.x & 31;
    const int nb           = D >> 5;
    const float* xm        = x + (size_t) m * D;
    const int32_t* cids    = cand_ids  + (size_t) m * max_cand;
    float* cvals           = cand_vals + (size_t) m * max_cand;

    for (int p = warp_global; p < n; p += stride_warps) {
        const int32_t row = cids[p];
        const float dot = q8_row_dot_warp_reconstruct(
            hi_plane + (size_t) row * (D >> 1),
            lo_plane + (size_t) row * (D >> 1),
            scales   + (size_t) row * nb, xm, D, lane);
        if (lane == 0) cvals[p] = dot;
    }
}

__global__ void k_q8_finalize_stats(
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

} // namespace e4h

extern "C" {

cudaError_t e4h_pack_q8_nibble(const int8_t* d_q8_codes, const __half* d_q8_scales,
                               int32_t V, int32_t D,
                               e4h_q8_nibble_weights_t* out_w, cudaStream_t stream) {
    if (!d_q8_codes || !d_q8_scales || !out_w || V <= 0 || D <= 0 || (D % 32) != 0) {
        return cudaErrorInvalidValue;
    }
    memset(out_w, 0, sizeof(*out_w));
    out_w->V = V;
    out_w->D = D;

    cudaError_t err;
    int32_t* d_nf = nullptr;
    #define ALLOC(ptr, sz) do { err = cudaMalloc((void**)&(ptr), (size_t)(sz)); if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_q8_nibble(out_w); return err; } } while(0)
    ALLOC(out_w->d_hi,         (size_t) V * (D / 2));
    ALLOC(out_w->d_scales,     (size_t) V * (D / 32) * sizeof(__half));
    ALLOC(out_w->d_lo,         (size_t) V * (D / 2));
    ALLOC(out_w->d_r_tilde,    (size_t) V * sizeof(float));
    ALLOC(out_w->d_w_hat_norm, (size_t) V * sizeof(float));
    ALLOC(d_nf, sizeof(int32_t));
    #undef ALLOC

    err = cudaMemsetAsync(d_nf, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_q8_nibble(out_w); return err; }
    const int grid = (V + 7) / 8;
    e4h::k_pack_q8_nibble<<<grid, 256, 0, stream>>>(
        d_q8_codes, d_q8_scales, V, D,
        out_w->d_hi, out_w->d_scales, out_w->d_lo,
        out_w->d_r_tilde, out_w->d_w_hat_norm, d_nf
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) { cudaFree(d_nf); e4h_free_q8_nibble(out_w); return err; }
    int32_t h_nf = 0;
    err = cudaMemcpyAsync(&h_nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_nf);
    if (err != cudaSuccess) { e4h_free_q8_nibble(out_w); return err; }
    out_w->has_nonfinite = h_nf;
    return cudaSuccess;
}

void e4h_free_q8_nibble(e4h_q8_nibble_weights_t* w) {
    if (!w) return;
    cudaFree(w->d_hi);
    cudaFree(w->d_scales);
    cudaFree(w->d_lo);
    cudaFree(w->d_r_tilde);
    cudaFree(w->d_w_hat_norm);
    memset(w, 0, sizeof(*w));
}

cudaError_t e4h_q8_exact_baseline(const int8_t* d_q8_codes, const __half* d_q8_scales,
                                  const float* d_x, int32_t V, int32_t D, int32_t M, int32_t K,
                                  float* d_out_vals, int32_t* d_out_ids,
                                  e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!d_q8_codes || !d_q8_scales || !d_x || !wb) return cudaErrorInvalidValue;
    const int num_blocks = (V + 31) / 32;
    const size_t smem = (size_t) D * sizeof(float);
    if (K == 1) {
        dim3 grid(num_blocks, M);
        e4h::k_q8_exact_block_reduce_k1<false><<<grid, 256, smem, stream>>>(
            d_q8_codes, nullptr, nullptr, d_q8_scales, d_x, V, D, M, wb->d_block_top, nullptr);
        e4h::k_q8_exact_finish_k1<false><<<M, 256, 0, stream>>>(
            d_q8_codes, nullptr, nullptr, d_q8_scales, d_x, wb->d_block_top, num_blocks, D, M,
            d_out_vals, d_out_ids, nullptr);
    } else {
        dim3 grid(num_blocks, M);
        e4h::k_q8_exact_full_logits<false><<<grid, 256, smem, stream>>>(
            d_q8_codes, nullptr, nullptr, d_q8_scales, d_x, V, D, M, wb->d_u_buf, nullptr);
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t e4h_q8_nibble_forward(const e4h_q8_nibble_weights_t* w, const float* d_x,
                                  int32_t M, int32_t K, e4h_rad_mode_t rad_mode,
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
    const int fb_raw = (V + 31) / 32;
    const int fb_blocks = fb_raw > 140 ? 140 : fb_raw;
    const size_t smem_fb = (size_t) D * sizeof(float);

    if (w->has_nonfinite) {
        if (d_out_survivors) e4h::k_fill_i32<<<(M + 31) / 32, 32, 0, stream>>>(d_out_survivors, -1, M);
        if (d_out_fallbacks) e4h::k_fill_i32<<<(M + 31) / 32, 32, 0, stream>>>(d_out_fallbacks,  1, M);
        if (K == 1) {
            dim3 grid(fb_blocks, M);
            e4h::k_q8_exact_block_reduce_k1<true><<<grid, 256, smem_fb, stream>>>(
                nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_block_top, nullptr);
            e4h::k_q8_exact_finish_k1<true><<<M, 256, 0, stream>>>(
                nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, wb->d_block_top, fb_blocks, D, M,
                d_out_vals, d_out_ids, nullptr);
        } else {
            dim3 grid(fb_blocks, M);
            e4h::k_q8_exact_full_logits<true><<<grid, 256, smem_fb, stream>>>(
                nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_u_buf, nullptr);
            e4h::k_logits_topk<<<M, 256, 0, stream>>>(
                wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, nullptr);
        }
        return cudaGetLastError();
    }

    E4H_CUDA_CHECK_RET(cudaMemsetAsync(wb->d_cand_counts, 0, (size_t) M * sizeof(int32_t), stream));
    E4H_CUDA_CHECK_RET(cudaMemsetAsync(wb->d_overflow,    0, (size_t) M * sizeof(int32_t), stream));

    e4h::k_prep_activations<<<M, 256, 0, stream>>>(
        d_x, nullptr, M, D,
        wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm,
        (rad_mode == E4H_RAD_L1_NO_RES_NORM) ? wb->d_h_block_l1 : nullptr,
        wb->d_xq, wb->d_xd, wb->d_xs, wb->d_x_nonfinite
    );

    const int num_blocks = (V + 127) / 128;
    const int nb = D / 32;
    const bool is_l1 = (rad_mode == E4H_RAD_L1_NO_RES_NORM);
    const size_t row_smem = (size_t) D + (size_t) nb * (sizeof(float) + sizeof(int32_t) + (is_l1 ? sizeof(float) : 0));
    const int max_m_tile = (row_smem * 8 <= 45056) ? 8 : ((row_smem * 4 <= 45056) ? 4 : 1);

    for (int m0 = 0; m0 < M; m0 += max_m_tile) {
        const int mc = (M - m0 < max_m_tile) ? (M - m0) : max_m_tile;
        auto launch = [&](auto m_tag, auto l1_tag) {
            constexpr int MF = decltype(m_tag)::value;
            constexpr bool L1 = decltype(l1_tag)::value;
            const size_t smem = (size_t) MF * row_smem;
            e4h::k_q8_nibble_screen_dp4a<MF, L1, false><<<num_blocks, 256, smem, stream>>>(
                w->d_hi, w->d_scales, w->d_r_tilde, w->d_w_hat_norm,
                wb->d_xq + (size_t) m0 * D, wb->d_xd + (size_t) m0 * nb, wb->d_xs + (size_t) m0 * nb,
                wb->d_h_norm + m0, wb->d_h_err_norm + m0, wb->d_h_block_l1 + (size_t) m0 * nb,
                V, D, mc, use_exact_leader,
                wb->d_u_buf + (size_t) m0 * V, nullptr,
                wb->d_block_top + (size_t) m0 * num_blocks,
                wb->d_block_lb + (size_t) m0 * num_blocks
            );
        };

        if (is_l1) {
            if (mc == 1)      launch(std::integral_constant<int, 1>{}, std::true_type{});
            else if (mc <= 4) launch(std::integral_constant<int, 4>{}, std::true_type{});
            else              launch(std::integral_constant<int, 8>{}, std::true_type{});
        } else {
            if (mc == 1)      launch(std::integral_constant<int, 1>{}, std::false_type{});
            else if (mc <= 4) launch(std::integral_constant<int, 4>{}, std::false_type{});
            else              launch(std::integral_constant<int, 8>{}, std::false_type{});
        }
    }

    e4h::k_q8_exact_leader_seed<<<M, 256, 0, stream>>>(
        w->d_hi, w->d_lo, w->d_scales, d_x, wb->d_block_top, wb->d_block_lb, wb->d_x_nonfinite,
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

    e4h::k_q8_finalize_stats<<<(M + 31) / 32, 32, 0, stream>>>(
        wb->d_cand_counts, wb->d_overflow, M, K, wb->max_cand, d_out_survivors, d_out_fallbacks
    );

    {
        dim3 vgrid(64, M);
        e4h::k_q8_verify_cands<<<vgrid, 256, 0, stream>>>(
            w->d_hi, w->d_lo, w->d_scales, d_x,
            wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
            D, M, wb->max_cand, wb->d_u_buf
        );
    }

    e4h::k_select_topk_from_cands<<<M, 256, 0, stream>>>(
        wb->d_u_buf, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
        M, K, wb->max_cand, d_out_vals, d_out_ids
    );

    // Zero-host-sync device fallback on overflow rows
    if (K == 1) {
        dim3 grid(fb_blocks, M);
        e4h::k_q8_exact_block_reduce_k1<true><<<grid, 256, smem_fb, stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_block_top, wb->d_overflow);
        e4h::k_q8_exact_finish_k1<true><<<M, 256, 0, stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, wb->d_block_top, fb_blocks, D, M,
            d_out_vals, d_out_ids, wb->d_overflow);
    } else {
        dim3 grid(fb_blocks, M);
        e4h::k_q8_exact_full_logits<true><<<grid, 256, smem_fb, stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_u_buf, wb->d_overflow);
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, wb->d_overflow);
    }

    return cudaGetLastError();
}

cudaError_t e4h_q8_nibble_audit_bounds(const e4h_q8_nibble_weights_t* w, const float* d_x,
                                       int32_t N_queries, e4h_rad_mode_t rad_mode,
                                       e4h_bounds_audit_t* out_audit,
                                       e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!w || !d_x || !out_audit || !wb || N_queries <= 0 || w->V > wb->V_cap || w->D > wb->D_cap) {
        return cudaErrorInvalidValue;
    }
    e4h::audit_bounds_init(out_audit);
    if (w->has_nonfinite) {
        out_audit->fallback_queries = N_queries;
        return cudaSuccess;
    }

    const int32_t V = w->V;
    const int32_t D = w->D;
    const int nb = D / 32;
    const bool is_l1 = (rad_mode == E4H_RAD_L1_NO_RES_NORM);
    const int num_blocks = (V + 127) / 128;
    const int ref_blocks = (V + 31) / 32;
    const size_t row_smem = (size_t) D + (size_t) nb * (sizeof(float) + sizeof(int32_t) + (is_l1 ? sizeof(float) : 0));

    float *d_lb = nullptr, *d_ref = nullptr;
    cudaError_t err = cudaMalloc(&d_lb, (size_t) V * sizeof(float));
    if (err != cudaSuccess) return err;
    err = cudaMalloc(&d_ref, (size_t) V * sizeof(float));
    if (err != cudaSuccess) { cudaFree(d_lb); return err; }

    std::vector<float> h_lb(V), h_ub(V), h_ref(V);
    int32_t h_nf = 0;

    for (int32_t q = 0; q < N_queries; ++q) {
        const float* xq_ptr = d_x + (size_t) q * D;
        e4h::k_prep_activations<<<1, 256, 0, stream>>>(
            xq_ptr, nullptr, 1, D,
            wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm,
            is_l1 ? wb->d_h_block_l1 : nullptr,
            wb->d_xq, wb->d_xd, wb->d_xs, wb->d_x_nonfinite
        );
        err = cudaMemcpyAsync(&h_nf, wb->d_x_nonfinite, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { cudaFree(d_lb); cudaFree(d_ref); return err; }
        if (h_nf != 0) {
            out_audit->fallback_queries++;
            continue;
        }

        if (is_l1) {
            e4h::k_q8_nibble_screen_dp4a<1, true, true><<<num_blocks, 256, row_smem, stream>>>(
                w->d_hi, w->d_scales, w->d_r_tilde, w->d_w_hat_norm,
                wb->d_xq, wb->d_xd, wb->d_xs,
                wb->d_h_norm, wb->d_h_err_norm, wb->d_h_block_l1,
                V, D, 1, 1,
                wb->d_u_buf, d_lb, wb->d_block_top, wb->d_block_lb
            );
        } else {
            e4h::k_q8_nibble_screen_dp4a<1, false, true><<<num_blocks, 256, row_smem, stream>>>(
                w->d_hi, w->d_scales, w->d_r_tilde, w->d_w_hat_norm,
                wb->d_xq, wb->d_xd, wb->d_xs,
                wb->d_h_norm, wb->d_h_err_norm, wb->d_h_block_l1,
                V, D, 1, 1,
                wb->d_u_buf, d_lb, wb->d_block_top, wb->d_block_lb
            );
        }

        dim3 rgrid(ref_blocks, 1);
        e4h::k_q8_exact_full_logits<true><<<rgrid, 256, (size_t) D * sizeof(float), stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, xq_ptr, V, D, 1, d_ref, nullptr
        );
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_lb.data(), d_lb, (size_t) V * 4, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_ub.data(), wb->d_u_buf, (size_t) V * 4, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaMemcpyAsync(h_ref.data(), d_ref, (size_t) V * 4, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { cudaFree(d_lb); cudaFree(d_ref); return err; }

        e4h::audit_bounds_accum_query(out_audit, q, V, h_lb.data(), h_ub.data(), h_ref.data());
    }

    cudaFree(d_lb);
    cudaFree(d_ref);
    return cudaSuccess;
}

} // extern "C"

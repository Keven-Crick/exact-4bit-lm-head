// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// path3_i8_peel.cu: Path 3 — Per-Row INT8 -> 4+4 lossless nibble-split + Peel-k + exact_leader
//
// Implements Theorem 2 (Persistent Outlier-Channel Peeling) on per-row INT8 heads without
// group scales, plus honest cuBLAS INT8 Tensor Core GEMM baseline for M=1..17 crossover.

#include "common.cuh"
#include <string.h>
#include <type_traits>

namespace e4h {

// ============================================================================
// Deterministic Per-Row INT8 exact row dot product (1 warp per row).
// Exact target: s_i = scale[i] * sum_{j=0}^{D-1} (float)q[i,j] * x[j]
// Both direct (baseline) and reconstructed (Stage 2 + fallback) execute the
// EXACT same lane stride and warp sum -> 0 ULP bit-identical!
// ============================================================================
__device__ __forceinline__ float i8_row_dot_warp_direct(
    const int8_t* __restrict__ q_row,
    float scale,
    const float*  __restrict__ x_row,
    int32_t D,
    int lane
) {
    // Coalesced 16-byte loads: 16 int8s per lane -> 512 bytes per warp per step (95%+ DRAM SOL!)
    const int n_vec = D >> 4; // D / 16
    const uint4* q4 = reinterpret_cast<const uint4*>(q_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    float acc = 0.0f;
    for (int v = lane; v < n_vec; v += 32) {
        const uint4 wv = __ldg(&q4[v]);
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
    return scale * warp_sum_f32(acc);
}

__device__ __forceinline__ float i8_row_dot_warp_reconstruct(
    const uint8_t* __restrict__ hi_row,
    const uint8_t* __restrict__ lo_row,
    float scale,
    const float*   __restrict__ x_row,
    int32_t D,
    int lane
) {
    // Identical lane stride and FMA order as i8_row_dot_warp_direct -> 0 ULP bit-identical!
    // Block b (32 weights): elements [0..15] are in lo4 of hi/lo[b*16..b*16+15],
    // elements [16..31] are in hi4 of hi/lo[b*16..b*16+15].
    const int n_vec = D >> 4; // D / 16 (each vector v corresponds to half of block v>>1)
    const uint4* hi4 = reinterpret_cast<const uint4*>(hi_row);
    const uint4* lo4 = reinterpret_cast<const uint4*>(lo_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    float acc = 0.0f;
    for (int v = lane; v < n_vec; v += 32) {
        const int b     = v >> 1;
        const int shift = (v & 1) << 2; // 0 for elems 0..15, 4 for elems 16..31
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
        acc = fmaf(rec(0),  xa.x, acc); acc = fmaf(rec(1),  xa.y, acc);
        acc = fmaf(rec(2),  xa.z, acc); acc = fmaf(rec(3),  xa.w, acc);
        acc = fmaf(rec(4),  xb.x, acc); acc = fmaf(rec(5),  xb.y, acc);
        acc = fmaf(rec(6),  xb.z, acc); acc = fmaf(rec(7),  xb.w, acc);
        acc = fmaf(rec(8),  xc.x, acc); acc = fmaf(rec(9),  xc.y, acc);
        acc = fmaf(rec(10), xc.z, acc); acc = fmaf(rec(11), xc.w, acc);
        acc = fmaf(rec(12), xd.x, acc); acc = fmaf(rec(13), xd.y, acc);
        acc = fmaf(rec(14), xd.z, acc); acc = fmaf(rec(15), xd.w, acc);
    }
    return scale * warp_sum_f32(acc);
}

// ============================================================================
// Offline packer: Per-Row INT8 -> 4+4 nibble planes + Peel-k low-nibble slab
// + FP64-derived exact residual norm over non-peeled channels R.
// ============================================================================
__global__ void k_pack_i8_peel(
    const int8_t*  __restrict__ i8_codes,    // [V, D]
    const float*   __restrict__ scales,      // [V]
    const int32_t* __restrict__ peel_idx,    // [peel_k] or nullptr
    const uint8_t* __restrict__ peel_mask,   // [D]
    int32_t V,
    int32_t D,
    int32_t peel_k,
    uint8_t* __restrict__ out_hi,            // [V, D/2]
    uint8_t* __restrict__ out_lo,            // [V, D/2]
    uint8_t* __restrict__ out_peel_lo,       // [V, peel_k/2] or nullptr
    float*   __restrict__ out_scales,        // [V]
    float*   __restrict__ out_r_rest_tilde,  // [V]
    float*   __restrict__ out_w_hat_n,       // [V]
    float*   __restrict__ out_w_mag_n,       // [V] pre-cancellation magnitude norm (||w||+||w_hi||+||w_lo_P||)
    int32_t* __restrict__ out_nonfinite      // [1]
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= V) return;
    const int lane = threadIdx.x & 31;
    const int nb   = D >> 5;

    const float sc = scales[row];
    int row_nf = (isfinite(sc) && fabsf(sc) <= (E4H_MAX_SAFE_W_ABS / 128.0f)) ? 0 : 1;
    if (lane == 0) out_scales[row] = sc;

    const int8_t* qr = i8_codes + (size_t) row * D;
    uint8_t* hir     = out_hi   + (size_t) row * (D >> 1);
    uint8_t* lor     = out_lo   + (size_t) row * (D >> 1);

    double res_rest2 = 0.0;
    double w2        = 0.0;
    double what_hi2  = 0.0;
    double wlo_p2    = 0.0;

    for (int b = 0; b < nb; ++b) {
        const int j = (b << 5) + lane;
        const int32_t q  = (int32_t) qr[j];
        const uint32_t u = (uint32_t) (q + 128);
        const uint32_t h = (u >> 4) & 0xFu;
        const uint32_t l = u & 0xFu;

        const uint32_t h_hi = __shfl_down_sync(0xFFFFFFFFu, h, 16);
        const uint32_t l_hi = __shfl_down_sync(0xFFFFFFFFu, l, 16);
        if (lane < 16) {
            hir[(b << 4) + lane] = (uint8_t) (h | (h_hi << 4));
            lor[(b << 4) + lane] = (uint8_t) (l | (l_hi << 4));
        }

        const double dsc   = (double) sc;
        const double dw    = dsc * (double) q;
        const double dwhat = dsc * (16.0 * (double) h - 120.5);
        const double dlo   = dsc * ((double) l - 7.5);
        w2       += dw * dw;
        what_hi2 += dwhat * dwhat;
        if (peel_mask[j] == 0) {
            res_rest2 += dlo * dlo;
        } else {
            wlo_p2 += dlo * dlo;
        }
    }

    // Pack contiguous peel_lo slab [V, peel_k/2] (2 low nibbles per byte: even in lo4, odd in hi4)
    if (peel_k > 0 && out_peel_lo != nullptr) {
        uint8_t* pr = out_peel_lo + (size_t) row * (peel_k >> 1);
        for (int p = lane; p < (peel_k >> 1); p += 32) {
            const int j0 = peel_idx[p * 2];
            const int j1 = peel_idx[p * 2 + 1];
            const uint32_t l0 = ((uint32_t)((int32_t) qr[j0] + 128)) & 0xFu;
            const uint32_t l1 = ((uint32_t)((int32_t) qr[j1] + 128)) & 0xFu;
            pr[p] = (uint8_t) (l0 | (l1 << 4));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        res_rest2 += __shfl_down_sync(0xFFFFFFFFu, res_rest2, off);
        w2        += __shfl_down_sync(0xFFFFFFFFu, w2, off);
        what_hi2  += __shfl_down_sync(0xFFFFFFFFu, what_hi2, off);
        wlo_p2    += __shfl_down_sync(0xFFFFFFFFu, wlo_p2, off);
    }

    if (lane == 0) {
        // Sound residual over R (only multiplied by ||x_R||_2)
        const float rt = nextafter_up_f32((float) ((1.0 + 1e-3) * sqrt(res_rest2) + 1e-6));
        const float wn = nextafter_up_f32((float) ((1.0 + 1e-3) * sqrt(what_hi2) + 1e-6));
        // Full-domain pre-cancellation magnitude norm (multiplied by FULL ||x||_2 * 2e-4!)
        // Strictly bounds reference + high + peeled-low FP32 cancellation & rounding across all D <= 8192!
        const double mag_sum = sqrt(w2) + sqrt(what_hi2) + sqrt(wlo_p2);
        const float wm = nextafter_up_f32((float) (2.0e-4 * mag_sum + 1e-6));
        out_r_rest_tilde[row] = rt;
        out_w_hat_n[row]      = wn;
        out_w_mag_n[row]      = wm;
        if (row_nf || !isfinite(rt) || !isfinite(wn) || !isfinite(wm)) atomicExch(out_nonfinite, 1);
    }
}

// ============================================================================
// Exact Per-Row INT8 baseline (direct or reconstructed from Plane A+B).
// ============================================================================
template <bool RECONSTRUCT>
__global__ void k_i8_exact_block_reduce_k1(
    const int8_t*  __restrict__ q_codes,
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const float*   __restrict__ scales,
    const float*   __restrict__ x,
    int32_t V, int32_t D, int32_t M,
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
    const int rows_per_block = nwarps * 4;
    uint64_t best_key = 0ull;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float sc = __ldg(&scales[row]);
            float dot;
            if constexpr (RECONSTRUCT) {
                dot = i8_row_dot_warp_reconstruct(
                    hi_plane + (size_t) row * (D >> 1),
                    lo_plane + (size_t) row * (D >> 1), sc, smem_x, D, lane);
            } else {
                dot = i8_row_dot_warp_direct(q_codes + (size_t) row * D, sc, smem_x, D, lane);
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

// Batch-optimized same-contract Per-Row INT8 exact baseline (reads each weight row ONCE across M_FIXED tokens,
// executing the exact 0-ULP bit-identical per-lane FMA order & warp sum as i8_row_dot_warp_direct!).
template <int M_FIXED>
__global__ void k_i8_exact_block_reduce_k1_batched(
    const int8_t*  __restrict__ q_codes,
    const float*   __restrict__ scales,
    const float*   __restrict__ x,        // [M_actual, D]
    int32_t V, int32_t D, int32_t M_actual,
    uint64_t* __restrict__ block_top      // [M_actual, gridDim.x]
) {
    extern __shared__ float smem_x[];     // [M_FIXED, D]
    for (int idx = threadIdx.x; idx < M_actual * D; idx += blockDim.x) smem_x[idx] = x[idx];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;
    const int n_vec   = D >> 4;
    const int rows_per_block = nwarps * 4;

    uint64_t best_key[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) best_key[m] = 0ull;

    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float sc = __ldg(&scales[row]);
            const uint4* q4 = reinterpret_cast<const uint4*>(q_codes + (size_t) row * D);
            float acc[M_FIXED];
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

            for (int v = lane; v < n_vec; v += 32) {
                const uint4 wv = __ldg(&q4[v]);
                const int8_t* qb = reinterpret_cast<const int8_t*>(&wv);
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    if (m >= M_actual) break;
                    const float4* x4 = reinterpret_cast<const float4*>(smem_x + (size_t) m * D);
                    const float4 xa = x4[(v << 2) + 0];
                    const float4 xb = x4[(v << 2) + 1];
                    const float4 xc = x4[(v << 2) + 2];
                    const float4 xd = x4[(v << 2) + 3];
                    acc[m] = fmaf((float) qb[0],  xa.x, acc[m]); acc[m] = fmaf((float) qb[1],  xa.y, acc[m]);
                    acc[m] = fmaf((float) qb[2],  xa.z, acc[m]); acc[m] = fmaf((float) qb[3],  xa.w, acc[m]);
                    acc[m] = fmaf((float) qb[4],  xb.x, acc[m]); acc[m] = fmaf((float) qb[5],  xb.y, acc[m]);
                    acc[m] = fmaf((float) qb[6],  xb.z, acc[m]); acc[m] = fmaf((float) qb[7],  xb.w, acc[m]);
                    acc[m] = fmaf((float) qb[8],  xc.x, acc[m]); acc[m] = fmaf((float) qb[9],  xc.y, acc[m]);
                    acc[m] = fmaf((float) qb[10], xc.z, acc[m]); acc[m] = fmaf((float) qb[11], xc.w, acc[m]);
                    acc[m] = fmaf((float) qb[12], xd.x, acc[m]); acc[m] = fmaf((float) qb[13], xd.y, acc[m]);
                    acc[m] = fmaf((float) qb[14], xd.z, acc[m]); acc[m] = fmaf((float) qb[15], xd.w, acc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (m >= M_actual) break;
                const float dot = sc * warp_sum_f32(acc[m]);
                if (lane == 0) {
                    const uint64_t key = pack_score_id(dot, row);
                    if (key > best_key[m]) best_key[m] = key;
                }
            }
        }
    }

    __shared__ uint64_t s_top[M_FIXED][8];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) s_top[m][warp_id] = best_key[m];
    }
    __syncthreads();
    if (threadIdx.x < M_actual) {
        const int m = threadIdx.x;
        uint64_t bmax = 0ull;
        for (int w = 0; w < nwarps; ++w) if (s_top[m][w] > bmax) bmax = s_top[m][w];
        block_top[(size_t) m * gridDim.x + blockIdx.x] = bmax;
    }
}

template <bool RECONSTRUCT>
__global__ void k_i8_exact_finish_k1(
    const int8_t*  __restrict__ q_codes,
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const float*   __restrict__ scales,
    const float*   __restrict__ x,
    const uint64_t* __restrict__ block_top,
    int32_t num_blocks, int32_t D, int32_t M,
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
        const float sc = scales[win_id];
        float win_val;
        if constexpr (RECONSTRUCT) {
            win_val = i8_row_dot_warp_reconstruct(
                hi_plane + (size_t) win_id * (D >> 1),
                lo_plane + (size_t) win_id * (D >> 1), sc,
                x + (size_t) m * D, D, threadIdx.x);
        } else {
            win_val = i8_row_dot_warp_direct(
                q_codes + (size_t) win_id * D, sc,
                x + (size_t) m * D, D, threadIdx.x);
        }
        if (threadIdx.x == 0) { out_vals[m] = win_val; out_ids[m] = win_id; }
    }
}

template <bool RECONSTRUCT>
__global__ void k_i8_exact_full_logits(
    const int8_t*  __restrict__ q_codes,
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const float*   __restrict__ scales,
    const float*   __restrict__ x,
    int32_t V, int32_t D, int32_t M,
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
    const int rows_per_block = nwarps * 4;
    for (int base_row = blockIdx.x * rows_per_block; base_row < V; base_row += gridDim.x * rows_per_block) {
        for (int r = warp_id; r < rows_per_block; r += nwarps) {
            const int row = base_row + r;
            if (row >= V) break;
            const float sc = __ldg(&scales[row]);
            float dot;
            if constexpr (RECONSTRUCT) {
                dot = i8_row_dot_warp_reconstruct(
                    hi_plane + (size_t) row * (D >> 1),
                    lo_plane + (size_t) row * (D >> 1), sc, smem_x, D, lane);
            } else {
                dot = i8_row_dot_warp_direct(q_codes + (size_t) row * D, sc, smem_x, D, lane);
            }
            if (lane == 0) out_logits[(size_t) m * V + row] = dot;
        }
    }
}

// ============================================================================
// Stage 1: Per-Row INT8 4-bit hi-plane __dp4a + Peel-k low-nibble exact correction!
// Theorem 2: Exact residual bound = r_rest_tilde[row] * ||x_R||_2 + w_hat_norm[row] * ||x - x_hat||_2
// ============================================================================
template <int M_FIXED, bool WRITE_LB = false>
__global__ void k_i8_peel_screen_dp4a(
    const uint8_t* __restrict__ hi_plane,     // [V, D/2]
    const uint8_t* __restrict__ peel_lo,      // [V, peel_k/2] or nullptr
    const int32_t* __restrict__ peel_idx,     // [peel_k] or nullptr
    const float*   __restrict__ scales,       // [V]
    const float*   __restrict__ r_rest_tilde, // [V]
    const float*   __restrict__ w_hat_norm,   // [V]
    const float*   __restrict__ w_mag_norm,   // [V] full-domain FP32 pre-cancellation slack
    const float*   __restrict__ x_fp32,       // [M, D] (only peel_k elements read!)
    const int8_t*  __restrict__ xq,           // [M, D]
    const float*   __restrict__ xd,           // [M, D/32]
    const int32_t* __restrict__ xs,           // [M, D/32]
    const float*   __restrict__ h_norm_rest,  // [M] sound upper bound on ||x_R||_2
    const float*   __restrict__ h_norm_full,  // [M] sound upper bound on FULL ||x||_2
    const float*   __restrict__ h_err,        // [M] sound upper bound on ||x - x_hat||_2
    int32_t V,
    int32_t D,
    int32_t peel_k,
    int32_t M_actual,
    int32_t use_exact_leader,
    float*    __restrict__ u_buf,             // [M, V]
    float*    __restrict__ l_buf,             // [M, V] or nullptr when !WRITE_LB
    uint64_t* __restrict__ block_top,         // [M, gridDim.x]
    uint64_t* __restrict__ block_lb           // [M, gridDim.x]
) {
    const int nb = D >> 5;
    extern __shared__ uint8_t smem_raw[];
    int8_t*  xq_s = reinterpret_cast<int8_t*>(smem_raw);
    float*   xd_s = reinterpret_cast<float*>(xq_s + (size_t) M_FIXED * D);
    int32_t* xs_s = reinterpret_cast<int32_t*>(xd_s + (size_t) M_FIXED * nb);
    float*   xp_s = reinterpret_cast<float*>(xs_s + (size_t) M_FIXED * nb); // [M_FIXED, peel_k]

    for (int idx = threadIdx.x; idx < M_actual * D; idx += blockDim.x) xq_s[idx] = xq[idx];
    for (int idx = threadIdx.x; idx < M_actual * nb; idx += blockDim.x) {
        xd_s[idx] = xd[idx];
        xs_s[idx] = xs[idx];
    }
    if (peel_k > 0) {
        for (int idx = threadIdx.x; idx < M_actual * peel_k; idx += blockDim.x) {
            const int m = idx / peel_k;
            const int p = idx % peel_k;
            xp_s[idx] = x_fp32[(size_t) m * D + peel_idx[p]];
        }
    }
    __syncthreads();

    float hn[M_FIXED], hf[M_FIXED], he[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        hn[m] = (m < M_actual) ? h_norm_rest[m] : 0.0f;
        hf[m] = (m < M_actual) ? h_norm_full[m] : 0.0f;
        he[m] = (m < M_actual) ? h_err[m]       : 0.0f;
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
            const uint4* hi4 = reinterpret_cast<const uint4*>(hi_plane + (size_t) row * (D >> 1));

            // 1) Full-row high-nibble __dp4a pass (50% of weight bytes)
            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 wpack = __ldg(&hi4[b]);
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
                    acc[m] = fmaf(16.0f * (float) s - 120.5f * (float) xs_s[(size_t) m * nb + b],
                                  xd_s[(size_t) m * nb + b], acc[m]);
                }
            }

            // 2) Exact low-nibble correction on the peel_k persistent outlier channels (just peel_k/2 bytes!)
            if (peel_k > 0) {
                const uint8_t* pr = peel_lo + (size_t) row * (peel_k >> 1);
                for (int pb = sub_lane; pb < (peel_k >> 1); pb += 8) {
                    const uint8_t byte = __ldg(&pr[pb]);
                    const float dl0 = (float)((int)(byte & 0xFu)) - 7.5f;
                    const float dl1 = (float)((int)(byte >> 4))   - 7.5f;
                    #pragma unroll
                    for (int m = 0; m < M_FIXED; ++m) {
                        if (m >= M_actual) break;
                        const float* xpm = xp_s + (size_t) m * peel_k;
                        acc[m] = fmaf(dl0, xpm[pb * 2],     acc[m]);
                        acc[m] = fmaf(dl1, xpm[pb * 2 + 1], acc[m]);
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
        }

        if (valid && sub_lane == 0) {
            const float sc = __ldg(&scales[row]);
            const float rt = __ldg(&r_rest_tilde[row]);
            const float wn = __ldg(&w_hat_norm[row]);
            const float wm = __ldg(&w_mag_norm[row]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (m >= M_actual) break;
                const float mid   = sc * acc[m];
                // Full-domain sound radius: r_R*||x_R|| + ||w_hi||*||x-x_hat|| + 2e-4*(||w||+||w_hi||+||w_lo_P||)*||x||_full
                const float delta = fmaf(rt, hn[m], fmaf(wn, he[m], wm * hf[m]));
                const float ub    = mid + delta;
                const float lb    = mid - delta;
                const bool ok     = isfinite(ub) && isfinite(lb);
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

// Stage 1.5: Exact-Leader seed for Per-Row INT8
__global__ void k_i8_exact_leader_seed(
    const uint8_t*  __restrict__ hi_plane,
    const uint8_t*  __restrict__ lo_plane,
    const float*    __restrict__ scales,
    const float*    __restrict__ x,
    const uint64_t* __restrict__ block_top,
    const uint64_t* __restrict__ block_lb,
    const int32_t*  __restrict__ x_nf,
    int32_t num_blocks, int32_t D, int32_t M, int32_t K,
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
    const float* xm   = x + (size_t) m * D;

    __shared__ float s_exact[64];
    for (int r = warp_id; r < K; r += nwarps) {
        const int32_t id = s_chosen[r];
        const float val = i8_row_dot_warp_reconstruct(
            hi_plane + (size_t) id * (D >> 1),
            lo_plane + (size_t) id * (D >> 1),
            scales[id], xm, D, lane);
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

// Stage 2: Exact Per-Row INT8 candidate verify
__global__ void k_i8_verify_cands(
    const uint8_t* __restrict__ hi_plane,
    const uint8_t* __restrict__ lo_plane,
    const float*   __restrict__ scales,
    const float*   __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_counts,
    const int32_t* __restrict__ overflow,
    int32_t D, int32_t M, int32_t max_cand,
    float* __restrict__ cand_vals
) {
    const int m = blockIdx.y;
    if (m >= M || overflow[m] != 0) return;
    const int n = cand_counts[m];
    if (n <= 0 || n > max_cand) return;

    const int warp_global  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int stride_warps = gridDim.x * (blockDim.x >> 5);
    const int lane         = threadIdx.x & 31;
    const float* xm        = x + (size_t) m * D;
    const int32_t* cids    = cand_ids  + (size_t) m * max_cand;
    float* cvals           = cand_vals + (size_t) m * max_cand;

    for (int p = warp_global; p < n; p += stride_warps) {
        const int32_t row = cids[p];
        const float dot = i8_row_dot_warp_reconstruct(
            hi_plane + (size_t) row * (D >> 1),
            lo_plane + (size_t) row * (D >> 1),
            scales[row], xm, D, lane);
        if (lane == 0) cvals[p] = dot;
    }
}

__global__ void k_i8_finalize_stats(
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

// Dequantize cuBLAS INT32 outputs into scaled FP32 logits for honest INT8 TC crossover
__global__ void k_scale_i32_to_f32(
    const int32_t* __restrict__ in_i32,    // [M, V]
    const float*   __restrict__ w_scales,  // [V]
    const float*   __restrict__ x_scales,  // [M]
    int32_t V, int32_t M,
    float* __restrict__ out_f32
) {
    const int m = blockIdx.y;
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || v >= V) return;
    out_f32[(size_t) m * V + v] = (float) in_i32[(size_t) m * V + v] * w_scales[v] * x_scales[m];
}

} // namespace e4h

extern "C" {

cudaError_t e4h_pack_i8_peel(const int8_t* d_i8_codes, const float* d_scales,
                             int32_t V, int32_t D,
                             const int32_t* h_peel_idx, int32_t peel_k,
                             e4h_i8_peel_weights_t* out_w, cudaStream_t stream) {
    if (!d_i8_codes || !d_scales || !out_w || V <= 0 || D <= 0 || (D % 32) != 0 ||
        peel_k < 0 || (peel_k % 2) != 0 || peel_k > D || (peel_k > 0 && !h_peel_idx)) {
        return cudaErrorInvalidValue;
    }
    memset(out_w, 0, sizeof(*out_w));
    out_w->V      = V;
    out_w->D      = D;
    out_w->peel_k = peel_k;

    uint8_t* h_mask = (uint8_t*) calloc((size_t) D, 1);
    if (!h_mask) return cudaErrorMemoryAllocation;
    for (int i = 0; i < peel_k; ++i) {
        int idx = h_peel_idx[i];
        if (idx < 0 || idx >= D || h_mask[idx] != 0) { free(h_mask); return cudaErrorInvalidValue; } // reject duplicates!
        h_mask[idx] = 1;
    }

    cudaError_t err;
    int32_t* d_nf = nullptr;
    #define ALLOC(ptr, sz) do { err = cudaMalloc((void**)&(ptr), (size_t)(sz)); if (err != cudaSuccess) { free(h_mask); cudaFree(d_nf); e4h_free_i8_peel(out_w); return err; } } while(0)
    ALLOC(out_w->d_hi,           (size_t) V * (D / 2));
    ALLOC(out_w->d_lo,           (size_t) V * (D / 2));
    if (peel_k > 0) {
        ALLOC(out_w->d_peel_lo,  (size_t) V * (peel_k / 2));
        ALLOC(out_w->d_peel_idx, (size_t) peel_k * sizeof(int32_t));
    }
    ALLOC(out_w->d_peel_mask,    (size_t) D);
    ALLOC(out_w->d_scales,       (size_t) V * sizeof(float));
    ALLOC(out_w->d_r_rest_tilde, (size_t) V * sizeof(float));
    ALLOC(out_w->d_w_hat_norm,   (size_t) V * sizeof(float));
    ALLOC(out_w->d_w_mag_norm,   (size_t) V * sizeof(float));
    ALLOC(d_nf, sizeof(int32_t));
    #undef ALLOC

    err = cudaMemcpyAsync(out_w->d_peel_mask, h_mask, (size_t) D, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess && peel_k > 0) {
        err = cudaMemcpyAsync(out_w->d_peel_idx, h_peel_idx, (size_t) peel_k * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream);
    }
    if (err == cudaSuccess) err = cudaMemsetAsync(d_nf, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) { free(h_mask); cudaFree(d_nf); e4h_free_i8_peel(out_w); return err; }

    const int grid = (V + 7) / 8;
    e4h::k_pack_i8_peel<<<grid, 256, 0, stream>>>(
        d_i8_codes, d_scales, out_w->d_peel_idx, out_w->d_peel_mask,
        V, D, peel_k, out_w->d_hi, out_w->d_lo, out_w->d_peel_lo,
        out_w->d_scales, out_w->d_r_rest_tilde, out_w->d_w_hat_norm, out_w->d_w_mag_norm, d_nf
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) { free(h_mask); cudaFree(d_nf); e4h_free_i8_peel(out_w); return err; }

    int32_t h_nf = 0;
    err = cudaMemcpyAsync(&h_nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_nf);
    free(h_mask);
    if (err != cudaSuccess) { e4h_free_i8_peel(out_w); return err; }
    out_w->has_nonfinite = h_nf;
    return cudaSuccess;
}

void e4h_free_i8_peel(e4h_i8_peel_weights_t* w) {
    if (!w) return;
    cudaFree(w->d_hi);
    cudaFree(w->d_lo);
    cudaFree(w->d_peel_lo);
    cudaFree(w->d_peel_idx);
    cudaFree(w->d_peel_mask);
    cudaFree(w->d_scales);
    cudaFree(w->d_r_rest_tilde);
    cudaFree(w->d_w_hat_norm);
    cudaFree(w->d_w_mag_norm);
    memset(w, 0, sizeof(*w));
}

cudaError_t e4h_i8_exact_baseline(const int8_t* d_i8_codes, const float* d_scales,
                                  const float* d_x, int32_t V, int32_t D, int32_t M, int32_t K,
                                  float* d_out_vals, int32_t* d_out_ids,
                                  e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!d_i8_codes || !d_scales || !d_x || !wb ||
        V <= 0 || D <= 0 || (D % 32) != 0 || M <= 0 || M > wb->M_cap || K <= 0 || K > 64) {
        return cudaErrorInvalidValue;
    }
    const int num_blocks = (V + 31) / 32;
    const size_t row_smem = (size_t) D * sizeof(float);
    if (K == 1) {
        if (M == 1 || row_smem * 2 > 45056) {
            dim3 grid(num_blocks, M);
            e4h::k_i8_exact_block_reduce_k1<false><<<grid, 256, row_smem, stream>>>(
                d_i8_codes, nullptr, nullptr, d_scales, d_x, V, D, M, wb->d_block_top, nullptr);
        } else {
            // Batch-optimized same-contract INT8 baseline: reads weights ONCE per tile (0-ULP identical!)
            const int max_m_tile = (row_smem * 4 <= 45056) ? 4 : 2;
            for (int m0 = 0; m0 < M; m0 += max_m_tile) {
                const int mc = (M - m0 < max_m_tile) ? (M - m0) : max_m_tile;
                if (mc == 1) {
                    dim3 grid(num_blocks, 1);
                    e4h::k_i8_exact_block_reduce_k1<false><<<grid, 256, row_smem, stream>>>(
                        d_i8_codes, nullptr, nullptr, d_scales, d_x + (size_t) m0 * D, V, D, 1,
                        wb->d_block_top + (size_t) m0 * num_blocks, nullptr);
                } else if (mc <= 2) {
                    e4h::k_i8_exact_block_reduce_k1_batched<2><<<num_blocks, 256, 2 * row_smem, stream>>>(
                        d_i8_codes, d_scales, d_x + (size_t) m0 * D, V, D, mc,
                        wb->d_block_top + (size_t) m0 * num_blocks);
                } else {
                    e4h::k_i8_exact_block_reduce_k1_batched<4><<<num_blocks, 256, 4 * row_smem, stream>>>(
                        d_i8_codes, d_scales, d_x + (size_t) m0 * D, V, D, mc,
                        wb->d_block_top + (size_t) m0 * num_blocks);
                }
            }
        }
        e4h::k_i8_exact_finish_k1<false><<<M, 256, 0, stream>>>(
            d_i8_codes, nullptr, nullptr, d_scales, d_x, wb->d_block_top, num_blocks, D, M,
            d_out_vals, d_out_ids, nullptr);
    } else {
        dim3 grid(num_blocks, M);
        e4h::k_i8_exact_full_logits<false><<<grid, 256, row_smem, stream>>>(
            d_i8_codes, nullptr, nullptr, d_scales, d_x, V, D, M, wb->d_u_buf, nullptr);
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t e4h_i8_cublas_tc_baseline(cublasHandle_t handle, const int8_t* d_i8_codes,
                                      const float* d_scales, const int8_t* d_x_i8,
                                      const float* d_x_scales, int32_t V, int32_t D,
                                      int32_t M, int32_t K,
                                      float* d_out_vals, int32_t* d_out_ids,
                                      e4h_work_buffer_t* wb, cudaStream_t stream) {
    if (!handle || !d_i8_codes || !d_scales || !d_x_i8 || !d_x_scales || !wb) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = e4h_work_buffer_ensure_cublas(wb);
    if (err != cudaSuccess) return err;

    cublasSetStream(handle, stream);
    const int32_t alpha = 1, beta = 0;
    // INT8 Tensor Core GEMM: C_i32[V, M] = W_i8[V, D] * X_i8[D, M]
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        V, M, D,
        &alpha,
        d_i8_codes, CUDA_R_8I, D,
        d_x_i8,     CUDA_R_8I, D,
        &beta,
        wb->d_cublas_i32, CUDA_R_32I, V,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;

    dim3 sgrid((V + 255) / 256, M);
    e4h::k_scale_i32_to_f32<<<sgrid, 256, 0, stream>>>(
        wb->d_cublas_i32, d_scales, d_x_scales, V, M, wb->d_cublas_logits
    );
    e4h::k_logits_topk<<<M, 256, 0, stream>>>(
        wb->d_cublas_logits, V, M, K, d_out_vals, d_out_ids, nullptr
    );
    return cudaGetLastError();
}

cudaError_t e4h_i8_peel_forward(const e4h_i8_peel_weights_t* w, const float* d_x,
                                int32_t M, int32_t K, int32_t use_exact_leader,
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
            e4h::k_i8_exact_block_reduce_k1<true><<<grid, 256, smem_fb, stream>>>(
                nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_block_top, nullptr);
            e4h::k_i8_exact_finish_k1<true><<<M, 256, 0, stream>>>(
                nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, wb->d_block_top, fb_blocks, D, M,
                d_out_vals, d_out_ids, nullptr);
        } else {
            dim3 grid(fb_blocks, M);
            e4h::k_i8_exact_full_logits<true><<<grid, 256, smem_fb, stream>>>(
                nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_u_buf, nullptr);
            e4h::k_logits_topk<<<M, 256, 0, stream>>>(
                wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, nullptr);
        }
        return cudaGetLastError();
    }

    E4H_CUDA_CHECK_RET(cudaMemsetAsync(wb->d_cand_counts, 0, (size_t) M * sizeof(int32_t), stream));
    E4H_CUDA_CHECK_RET(cudaMemsetAsync(wb->d_overflow,    0, (size_t) M * sizeof(int32_t), stream));

    // Stage 0: Compute ||x_R||_2 AND full ||x||_2 + Q8_1 quantization + no-overflow domain check
    e4h::k_prep_activations<<<M, 256, 0, stream>>>(
        d_x, w->d_peel_mask, M, D,
        wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm, nullptr,
        wb->d_xq, wb->d_xd, wb->d_xs, wb->d_x_nonfinite
    );

    const int num_blocks = (V + 127) / 128;
    const int nb = D / 32;
    const size_t row_smem = (size_t) D + (size_t) nb * (sizeof(float) + sizeof(int32_t)) +
                            (size_t) w->peel_k * sizeof(float);
    const int max_m_tile = (row_smem * 8 <= 45056) ? 8 : ((row_smem * 4 <= 45056) ? 4 : 1);

    for (int m0 = 0; m0 < M; m0 += max_m_tile) {
        const int mc = (M - m0 < max_m_tile) ? (M - m0) : max_m_tile;
        auto launch = [&](auto m_tag) {
            constexpr int MF = decltype(m_tag)::value;
            const size_t smem = (size_t) MF * row_smem;
            e4h::k_i8_peel_screen_dp4a<MF, false><<<num_blocks, 256, smem, stream>>>(
                w->d_hi, w->d_peel_lo, w->d_peel_idx, w->d_scales, w->d_r_rest_tilde,
                w->d_w_hat_norm, w->d_w_mag_norm,
                d_x + (size_t) m0 * D, wb->d_xq + (size_t) m0 * D,
                wb->d_xd + (size_t) m0 * nb, wb->d_xs + (size_t) m0 * nb,
                wb->d_h_norm + m0, wb->d_h_norm_full + m0, wb->d_h_err_norm + m0,
                V, D, w->peel_k, mc, use_exact_leader,
                wb->d_u_buf + (size_t) m0 * V, nullptr,
                wb->d_block_top + (size_t) m0 * num_blocks,
                wb->d_block_lb + (size_t) m0 * num_blocks
            );
        };
        if (mc == 1)      launch(std::integral_constant<int, 1>{});
        else if (mc <= 4) launch(std::integral_constant<int, 4>{});
        else              launch(std::integral_constant<int, 8>{});
    }

    e4h::k_i8_exact_leader_seed<<<M, 256, 0, stream>>>(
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

    e4h::k_i8_finalize_stats<<<(M + 31) / 32, 32, 0, stream>>>(
        wb->d_cand_counts, wb->d_overflow, M, K, wb->max_cand, d_out_survivors, d_out_fallbacks
    );

    {
        dim3 vgrid(64, M);
        e4h::k_i8_verify_cands<<<vgrid, 256, 0, stream>>>(
            w->d_hi, w->d_lo, w->d_scales, d_x,
            wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
            D, M, wb->max_cand, wb->d_u_buf
        );
    }

    e4h::k_select_topk_from_cands<<<M, 256, 0, stream>>>(
        wb->d_u_buf, wb->d_cand_ids, wb->d_cand_counts, wb->d_overflow,
        M, K, wb->max_cand, d_out_vals, d_out_ids
    );

    if (K == 1) {
        dim3 grid(fb_blocks, M);
        e4h::k_i8_exact_block_reduce_k1<true><<<grid, 256, smem_fb, stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_block_top, wb->d_overflow);
        e4h::k_i8_exact_finish_k1<true><<<M, 256, 0, stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, wb->d_block_top, fb_blocks, D, M,
            d_out_vals, d_out_ids, wb->d_overflow);
    } else {
        dim3 grid(fb_blocks, M);
        e4h::k_i8_exact_full_logits<true><<<grid, 256, smem_fb, stream>>>(
            nullptr, w->d_hi, w->d_lo, w->d_scales, d_x, V, D, M, wb->d_u_buf, wb->d_overflow);
        e4h::k_logits_topk<<<M, 256, 0, stream>>>(
            wb->d_u_buf, V, M, K, d_out_vals, d_out_ids, wb->d_overflow);
    }

    return cudaGetLastError();
}

cudaError_t e4h_i8_peel_audit_bounds(const e4h_i8_peel_weights_t* w, const float* d_x,
                                     int32_t N_queries,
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
    const int num_blocks = (V + 127) / 128;
    const int ref_blocks = (V + 31) / 32;
    const size_t row_smem = (size_t) D + (size_t) nb * (sizeof(float) + sizeof(int32_t)) +
                            (size_t) w->peel_k * sizeof(float);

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
            xq_ptr, w->d_peel_mask, 1, D,
            wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm, nullptr,
            wb->d_xq, wb->d_xd, wb->d_xs, wb->d_x_nonfinite
        );
        err = cudaMemcpyAsync(&h_nf, wb->d_x_nonfinite, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) { cudaFree(d_lb); cudaFree(d_ref); return err; }
        if (h_nf != 0) {
            out_audit->fallback_queries++;
            continue;
        }

        e4h::k_i8_peel_screen_dp4a<1, true><<<num_blocks, 256, row_smem, stream>>>(
            w->d_hi, w->d_peel_lo, w->d_peel_idx, w->d_scales, w->d_r_rest_tilde,
            w->d_w_hat_norm, w->d_w_mag_norm,
            xq_ptr, wb->d_xq, wb->d_xd, wb->d_xs,
            wb->d_h_norm, wb->d_h_norm_full, wb->d_h_err_norm,
            V, D, w->peel_k, 1, 1,
            wb->d_u_buf, d_lb, wb->d_block_top, wb->d_block_lb
        );

        dim3 rgrid(ref_blocks, 1);
        e4h::k_i8_exact_full_logits<true><<<rgrid, 256, (size_t) D * sizeof(float), stream>>>(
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

// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// common.cuh: Shared IEEE-754 order-preserving tie-breaking keys, Higham rounding
// slack helpers, Q8_1 activation preparation, and warp/block reductions.

#pragma once

#include "exact_4bit_head.h"
#include <math.h>
#include <float.h>
#include <limits>
#include <vector>

#define E4H_CUDA_CHECK_RET(call) do { \
    cudaError_t _e4h_err = (call); \
    if (_e4h_err != cudaSuccess) return _e4h_err; \
} while (0)

namespace e4h {

// Deterministic total order on (score, row_id) with lowest-index tie-breaking.
// NaN scores are handled deterministically: under standard total order for argmax/top-k,
// any NaN sorts below all finite values (and ties broken by lowest index), matching our
// exact reference comparator identically across baseline, Stage 2, and fallback.
struct ScoreId {
    float   val;
    int32_t id;
};

__device__ __host__ __forceinline__ bool better_score_id(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) return !na; // finite/inf beats NaN deterministically
    if (na && nb) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

// Bijective float -> uint32 order-preserving key (NaNs map to 0; -0.0 canonicalized to +0.0 so
// packed keys agree identically with better_score_id numeric equality on signed zeros!).
__device__ __forceinline__ uint32_t float_to_ord_u32(float v) {
    if (isnan(v)) return 0u;
    if (v == 0.0f) v = 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t bits = __float_as_uint(v);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    uint32_t ord  = bits ^ mask;
    return ord == 0u ? 1u : ord;
}

// Pack (score, id) into uint64 so unsigned max selects higher score, then LOWER row id.
__device__ __forceinline__ uint64_t pack_score_id(float v, int32_t id) {
    uint64_t hi = (uint64_t) float_to_ord_u32(v);
    uint64_t lo = (uint64_t) (0xFFFFFFFFu - (uint32_t) id);
    return (hi << 32) | lo;
}

__device__ __forceinline__ int32_t unpack_id(uint64_t key) {
    return (int32_t) (0xFFFFFFFFu - (uint32_t) (key & 0xFFFFFFFFull));
}

__device__ __forceinline__ float nextafter_up_f32(float x) {
    if (!isfinite(x)) return x;
    return nextafterf(x, INFINITY);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        if (other > v) v = other;
    }
    return v;
}

static __global__ void k_fill_i32(int32_t* dst, int32_t val, int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// Conservative no-overflow domain bound on |x_j|:
// With max weight magnitude <= 1e4 and D <= 8192, unscaled block sums (<= 128 * 32 * 1e24 < 1e29)
// and full inner products stay strictly finite (< FLT_MAX = 3.4e38) with zero intermediate +/-Inf.
static constexpr float E4H_MAX_SAFE_X_ABS = 1.0e20f;
static constexpr float E4H_MAX_SAFE_W_ABS = 1.0e4f;

// Prepare activation vectors x [M, D]:
// - Detect any non-finite element OR extreme magnitude exceeding no-overflow domain -> d_x_nonfinite[m] = 1
// - Compute sound upper bounds on ||x_R||_2 AND full ||x||_2 (needed for Peel-k pre-cancellation slack!)
// - Quantize x_m to Q8_1 (group size 32): int8 qx[D], fp32 scale dx[D/32], int32 sum sx[D/32]
// - Compute sound upper bound on ||x_m - x_hat_m||_2 for Q8_1 __dp4a error term
// - Compute per-block L1 norm sum_{t=0..31} |x_{m,b,t}| for Q8_0 L1 bound
static __global__ void k_prep_activations(
    const float* __restrict__ x,          // [M, D]
    const uint8_t* __restrict__ peel_mask,// [D] or nullptr
    int32_t M,
    int32_t D,
    float*   __restrict__ out_h_norm,     // [M] sound upper bound on ||x_R||_2
    float*   __restrict__ out_h_norm_full,// [M] sound upper bound on full ||x||_2
    float*   __restrict__ out_h_err,      // [M] sound upper bound on ||x - x_hat||_2
    float*   __restrict__ out_blk_l1,     // [M, D/32]
    int8_t*  __restrict__ out_xq,         // [M, D]
    float*   __restrict__ out_xd,         // [M, D/32]
    int32_t* __restrict__ out_xs,         // [M, D/32]
    int32_t* __restrict__ out_nonfinite   // [M]
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* xm = x + (size_t) m * D;
    const int nb = D >> 5; // D / 32

    __shared__ double s_norm2[8];
    __shared__ double s_full2[8];
    __shared__ double s_err2[8];
    __shared__ int32_t s_nf;
    if (threadIdx.x == 0) s_nf = 0;
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nwarps  = blockDim.x >> 5;

    double my_norm2 = 0.0;
    double my_full2 = 0.0;
    double my_err2  = 0.0;
    int    my_nf    = 0;

    // Each warp processes blocks b = warp_id, warp_id + nwarps, ...
    for (int b = warp_id; b < nb; b += nwarps) {
        const int j = (b << 5) + lane;
        const float v = xm[j];
        const float av = fabsf(v);
        if (!isfinite(v) || av > E4H_MAX_SAFE_X_ABS) my_nf = 1;

        // Warp-wide max |v| and L1 sum within this 32-element group
        float amax = av;
        float l1   = av;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float omax = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
            if (omax > amax) amax = omax;
            l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, off);
        }

        const float sc = amax / 127.0f;
        int32_t qv = 0;
        if (sc > 0.0f && isfinite(v)) {
            int32_t r = __float2int_rn(v / sc);
            if (r > 127) r = 127;
            if (r < -127) r = -127;
            qv = r;
        }
        out_xq[(size_t) m * D + j] = (int8_t) qv;

        // Block sum of quantized x (needed for shifting unsigned nibbles u = q + 8)
        int32_t qsum = qv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        }
        if (lane == 0) {
            out_xd[(size_t) m * nb + b] = sc;
            out_xs[(size_t) m * nb + b] = qsum;
            if (out_blk_l1) out_blk_l1[(size_t) m * nb + b] = l1;
        }

        const bool is_peeled = (peel_mask != nullptr) && (peel_mask[j] != 0);
        const double dv = (double) v;
        my_full2 += dv * dv;
        if (!is_peeled) {
            my_norm2 += dv * dv;
        }
        const double de = dv - (double) sc * (double) qv;
        my_err2 += de * de;
    }

    // Reduce double norms & err2 within each warp
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_norm2 += __shfl_down_sync(0xFFFFFFFFu, my_norm2, off);
        my_full2 += __shfl_down_sync(0xFFFFFFFFu, my_full2, off);
        my_err2  += __shfl_down_sync(0xFFFFFFFFu, my_err2, off);
        my_nf    |= __shfl_down_sync(0xFFFFFFFFu, my_nf, off);
    }
    if (lane == 0) {
        s_norm2[warp_id] = my_norm2;
        s_full2[warp_id] = my_full2;
        s_err2[warp_id]  = my_err2;
        if (my_nf) atomicOr(&s_nf, 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double tot_n2 = 0.0, tot_f2 = 0.0, tot_e2 = 0.0;
        for (int w = 0; w < nwarps; ++w) {
            tot_n2 += s_norm2[w];
            tot_f2 += s_full2[w];
            tot_e2 += s_err2[w];
        }
        float hn = nextafter_up_f32((float) (sqrt(tot_n2) * (1.0 + 1e-4) + 1e-6));
        float hf = nextafter_up_f32((float) (sqrt(tot_f2) * (1.0 + 1e-4) + 1e-6));
        float he = nextafter_up_f32((float) (sqrt(tot_e2) * (1.0 + 1e-3) + 1e-6));
        if (s_nf || !isfinite(hn) || !isfinite(hf) || !isfinite(he)) {
            out_nonfinite[m] = 1;
            out_h_norm[m] = 0.0f;
            if (out_h_norm_full) out_h_norm_full[m] = 0.0f;
            out_h_err[m]  = 0.0f;
        } else {
            out_nonfinite[m] = 0;
            out_h_norm[m] = hn;
            if (out_h_norm_full) out_h_norm_full[m] = hf;
            out_h_err[m]  = he;
        }
    }
}

// Generic Stage-D warp-aggregated candidate filter:
// Scans U_buf[m, 0..V-1], keeps row i whenever !(U[i] < tau) (conservatively keeps NaNs!).
// Race-free under the CUDA C++ memory model: overflow[m] is STRICTLY READ-ONLY during this
// kernel across all thread blocks. Candidate writes are bounded to dst < max_cand while
// cand_counts[m] accumulates the exact total survivor count via atomicAdd. A NaN threshold
// exits immediately leaving cand_counts[m] == 0 (< K). The post-filter finalize kernel marks
// overflow[m] = 1 for any count outside [K, max_cand] (zero host sync).
static __global__ void k_filter_candidates(
    const float*   __restrict__ u_buf,     // [M, V]
    const float*   __restrict__ thresh,    // [M]
    const int32_t* __restrict__ x_nf,      // [M]
    int32_t V,
    int32_t M,
    int32_t max_cand,
    int32_t*       __restrict__ cand_ids,    // [M, max_cand]
    int32_t*       __restrict__ cand_counts, // [M]
    const int32_t* __restrict__ overflow     // [M] READ-ONLY during filtering!
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    if (x_nf[m] != 0 || overflow[m] != 0) return;

    const float tau = thresh[m];
    // If tau is NaN, do not emit candidates: cand_counts[m] stays 0 < K, so finalize sets overflow[m] = 1.
    if (isnan(tau)) return;

    const float* um = u_buf + (size_t) m * V;
    int32_t* cids   = cand_ids + (size_t) m * max_cand;

    const int lane   = threadIdx.x & 31;
    const int stride = gridDim.x * blockDim.x;

    // Lockstep warp-aligned grid-stride loop (all 32 lanes participate in __ballot_sync)
    for (int blk_base = blockIdx.x * blockDim.x; blk_base < V; blk_base += stride) {
        const int idx = blk_base + threadIdx.x;
        const bool keep = (idx < V) && !(um[idx] < tau); // NaN evaluates to true (conservative)
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int cnt = __popc(mask);
            int pos = 0;
            if (lane == 0) {
                pos = atomicAdd(&cand_counts[m], cnt);
            }
            pos = __shfl_sync(0xFFFFFFFFu, pos, 0);
            if (keep) {
                const int rank = __popc(mask & ((1u << lane) - 1u));
                const int dst  = pos + rank;
                if (dst < max_cand) {
                    cids[dst] = idx;
                }
            }
        }
    }
}

// Host helper for live CUDA actual-bounds audit: compares actual GPU-emitted [L_i, U_i] against
// exact CUDA reference logits s_i across all V rows for query q_id.
static inline void audit_bounds_init(e4h_bounds_audit_t* a) {
    a->total_rows_checked  = 0;
    a->violations_lower    = 0;
    a->violations_upper    = 0;
    a->fallback_queries    = 0;
    a->min_lower_slack     = std::numeric_limits<double>::infinity();
    a->min_upper_slack     = std::numeric_limits<double>::infinity();
    a->min_rel_lower_slack = std::numeric_limits<double>::infinity();
    a->min_rel_upper_slack = std::numeric_limits<double>::infinity();
    a->min_lower_query_id  = -1;
    a->min_lower_row_id    = -1;
    a->min_upper_query_id  = -1;
    a->min_upper_row_id    = -1;
}

static inline void audit_bounds_accum_query(
    e4h_bounds_audit_t* a,
    int32_t query_id,
    int32_t V,
    const float* h_lb,
    const float* h_ub,
    const float* h_ref
) {
    for (int32_t row = 0; row < V; ++row) {
        const float l = h_lb[row];
        const float u = h_ub[row];
        const float s = h_ref[row];
        a->total_rows_checked++;
        // Non-finite bound conservatively kept as NaN in filter; if reference is finite while bound is NaN,
        // that triggers conservative retention, not a false discard — still track finite comparison strictly.
        if (!isfinite(s)) continue;
        if (!isfinite(l) || !isfinite(u)) continue;
        const double dl = (double) s - (double) l;
        const double du = (double) u - (double) s;
        const double width = (double) u - (double) l;
        const double denom = (width > 1e-30) ? width : 1e-30;
        if (l > s) a->violations_lower++;
        if (u < s) a->violations_upper++;
        if (dl < a->min_lower_slack) {
            a->min_lower_slack    = dl;
            a->min_lower_query_id = query_id;
            a->min_lower_row_id   = row;
        }
        if (du < a->min_upper_slack) {
            a->min_upper_slack    = du;
            a->min_upper_query_id = query_id;
            a->min_upper_row_id   = row;
        }
        const double rdl = dl / denom;
        const double rdu = du / denom;
        if (rdl < a->min_rel_lower_slack) a->min_rel_lower_slack = rdl;
        if (rdu < a->min_rel_upper_slack) a->min_rel_upper_slack = rdu;
    }
}

// Reduce an array of float logits [M, V] to deterministic top-K (used for cuBLAS baselines).
// Single-CTA per batch row (256 threads), exact lowest-index tie-breaking.
static __global__ void k_logits_topk(
    const float* __restrict__ logits, // [M, V]
    int32_t V,
    int32_t M,
    int32_t K,
    float*   __restrict__ out_vals,   // [M, K]
    int32_t* __restrict__ out_ids,    // [M, K]
    const int32_t* __restrict__ row_filter
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (row_filter != nullptr && row_filter[m] == 0) return;
    const float* lm = logits + (size_t) m * V;

    // Maintain local top-K in registers for small K (K <= 64); for K == 1 fast path
    if (K == 1) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float v = lm[i];
            if (better_score_id(v, i, best_v, best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        __shared__ float   sv[256];
        __shared__ int32_t si[256];
        sv[threadIdx.x] = best_v;
        si[threadIdx.x] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                if (better_score_id(sv[threadIdx.x + s], si[threadIdx.x + s],
                                    sv[threadIdx.x],     si[threadIdx.x])) {
                    sv[threadIdx.x] = sv[threadIdx.x + s];
                    si[threadIdx.x] = si[threadIdx.x + s];
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            out_vals[m] = sv[0];
            out_ids[m]  = si[0];
        }
        return;
    }

    // General K <= 64: iterative exact selection (only used in baseline/verification, K <= 64)
    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t chosen[64];

    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            bool skip = false;
            for (int p = 0; p < r; ++p) {
                if (chosen[p] == i) { skip = true; break; }
            }
            if (skip) continue;
            float v = lm[i];
            if (better_score_id(v, i, best_v, best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        sv[threadIdx.x] = best_v;
        si[threadIdx.x] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                if (better_score_id(sv[threadIdx.x + s], si[threadIdx.x + s],
                                    sv[threadIdx.x],     si[threadIdx.x])) {
                    sv[threadIdx.x] = sv[threadIdx.x + s];
                    si[threadIdx.x] = si[threadIdx.x + s];
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            chosen[r] = si[0];
            out_vals[(size_t) m * K + r] = sv[0];
            out_ids[(size_t) m * K + r]  = si[0];
        }
        __syncthreads();
    }
}

// Helper: Select top-K distinct winners from a compact candidate list (vals[n], ids[n]).
// Single block (256 threads) per batch row; guaranteed exact lowest-index tie-breaking.
static __global__ void k_select_topk_from_cands(
    const float*   __restrict__ cand_vals,  // [M, max_cand]
    const int32_t* __restrict__ cand_ids,   // [M, max_cand]
    const int32_t* __restrict__ cand_counts,// [M]
    const int32_t* __restrict__ overflow,   // [M]
    int32_t M,
    int32_t K,
    int32_t max_cand,
    float*   __restrict__ out_vals,         // [M, K]
    int32_t* __restrict__ out_ids           // [M, K]
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (overflow[m] != 0) return;

    const int n = cand_counts[m];
    if (n < K || n > max_cand) return;

    const float*   cv = cand_vals + (size_t) m * max_cand;
    const int32_t* ci = cand_ids  + (size_t) m * max_cand;

    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t chosen_pos[64];

    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        int32_t best_p = -1;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            bool skip = false;
            for (int prev = 0; prev < r; ++prev) {
                if (chosen_pos[prev] == p) { skip = true; break; }
            }
            if (skip) continue;
            float v = cv[p];
            int32_t id = ci[p];
            if (better_score_id(v, id, best_v, best_i)) {
                best_v = v;
                best_i = id;
                best_p = p;
            }
        }
        sv[threadIdx.x] = best_v;
        si[threadIdx.x] = best_i;
        __shared__ int32_t sp[256];
        sp[threadIdx.x] = best_p;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                if (better_score_id(sv[threadIdx.x + s], si[threadIdx.x + s],
                                    sv[threadIdx.x],     si[threadIdx.x])) {
                    sv[threadIdx.x] = sv[threadIdx.x + s];
                    si[threadIdx.x] = si[threadIdx.x + s];
                    sp[threadIdx.x] = sp[threadIdx.x + s];
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            chosen_pos[r] = sp[0];
            out_vals[(size_t) m * K + r] = sv[0];
            out_ids[(size_t) m * K + r]  = si[0];
        }
        __syncthreads();
    }
}

} // namespace e4h

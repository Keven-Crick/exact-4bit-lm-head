// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// exact_4bit_head.h: Public C ABI for bit-exact 4-bit certified LM-head screening.
//
// Design invariants:
// 1. Zero mutable state in packed weight structs: all scratch lives in a caller-owned
//    per-call e4h_work_buffer_t, guaranteeing thread- and stream-safety across concurrent contexts.
// 2. Zero full-vocabulary [M, V] logit writes on the screened fast path.
// 3. Deterministic lowest-index tie-breaking under IEEE-754 ordering, with sound fallback
//    on non-finite inputs, non-finite weight scales, or candidate-buffer overflow.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Screening kernel variants
typedef enum {
    E4H_Q4_DP4A = 0,  // Stage 1 uses Q8_1(g=32) quantized x + __dp4a with sound x-error term
    E4H_Q4_FP32 = 1   // Stage 1 uses FP32 x directly (zero x-quantization error)
} e4h_q4_mode_t;

typedef enum {
    E4H_RAD_CS = 0,           // Tighter FP64-derived per-row Euclidean residual norm (+0.19% meta)
    E4H_RAD_L1_ZERO_META = 1  // Strictly 0 extra metadata bytes via block-wise L1 residual bound
} e4h_rad_mode_t;

// Caller-owned per-call workspace (reusable across calls on a single stream; no shared weight races).
typedef struct {
    int32_t V_cap;
    int32_t D_cap;
    int32_t M_cap;
    int32_t max_cand;

    float*    d_u_buf;         // [M_cap, V_cap] Stage-1 upper bounds (L2-resident for B=1)
    float*    d_h_norm;        // [M_cap] sound upper bound on ||x||_2 (or ||x_R||_2 when peeled)
    float*    d_h_norm_full;   // [M_cap] sound upper bound on full ||x||_2 (for full-domain FP32 slack)
    float*    d_h_err_norm;    // [M_cap] sound upper bound on ||x - x_hat||_2 for Q8_1 dp4a
    float*    d_h_block_l1;    // [M_cap, D_cap/32] per-block L1 norm of x for zero-meta Q8_0 L1 bound
    int8_t*   d_xq;            // [M_cap, D_cap] Q8_1 quantized x codes
    float*    d_xd;            // [M_cap, D_cap/32] Q8_1 block scales
    int32_t*  d_xs;            // [M_cap, D_cap/32] Q8_1 block sums (for unsigned nibble offset)
    int32_t*  d_x_nonfinite;   // [M_cap] non-finite flag per batch row

    // Leader tracking & thresholds (packed uint64 order keys for atomic/block reductions)
    uint64_t* d_block_top;     // [M_cap, max_blocks] per-CTA best (mid, id)
    uint64_t* d_block_lb;      // [M_cap, max_blocks] per-CTA best lower bound L_i for safe T = max(T_0, s_j)
    int32_t*  d_leader_ids;    // [M_cap, 64] top-K midpoint leaders (or max-lb seed)
    float*    d_thresh;        // [M_cap] sound pruning threshold tau_i

    // Candidate lists & overflow guards
    int32_t*  d_cand_ids;      // [M_cap, max_cand]
    int32_t*  d_cand_counts;   // [M_cap]
    int32_t*  d_overflow;      // [M_cap]
    int32_t*  d_union_ids;     // [max_cand] union candidate list for M > 1 batch screen
    int32_t*  d_union_count;   // [1]
    uint8_t*  d_union_seen;    // [V_cap] byte bitmap for deduplicating union survivors

    // Scratch for cuBLAS baselines (allocated lazily only when cuBLAS baseline is called)
    float*    d_cublas_logits; // [M_cap, V_cap]
    int32_t*  d_cublas_i32;    // [M_cap, V_cap]
    int32_t   cublas_allocated;
} e4h_work_buffer_t;

// Path 1: BF16 weights + Q4_0(g=32) screening proxy
typedef struct {
    int32_t        V;
    int32_t        D;
    const __nv_bfloat16* d_w_bf16;   // [V, D] original exact BF16 weights (not owned)
    uint8_t*       d_q4_nibbles;     // [V, D/2] packed 4-bit unsigned nibbles (q + 8), 2 per byte
    __half*        d_q4_scales;      // [V, D/32] fp16 group scales
    float*         d_r_tilde;        // [V] sound Higham-inflated Euclidean residual radius
    float*         d_w_hat_norm;     // [V] sound upper bound on ||w_hat||_2 for dp4a x-error
    int32_t        has_nonfinite;    // 1 if any weight or scale is non-finite -> exact fallback
} e4h_bf16_q4_weights_t;

// Path 2: Q8_0(g=32) lossless 4+4 nibble-split (0 extra weight bytes: 16B hi + 2B d + 16B lo = 34B/blk)
typedef struct {
    int32_t  V;
    int32_t  D;
    uint8_t* d_hi;              // [V, D/2] Plane A high nibbles
    __half*  d_scales;          // [V, D/32] Plane A fp16 group scales
    uint8_t* d_lo;              // [V, D/2] Plane B low nibbles (untouched on Stage 1)
    float*   d_r_tilde;         // [V] optional CS radius (+0.19%); unused in E4H_RAD_L1_ZERO_META
    float*   d_w_hat_norm;      // [V] sound upper bound on ||w_hat||_2
    int32_t  has_nonfinite;     // 1 if any fp16 scale is non-finite -> exact fallback
} e4h_q8_nibble_weights_t;

// Path 3: Per-Row INT8 lossless 4+4 nibble-split + Persistent Outlier-Channel Peeling (Peel-k)
typedef struct {
    int32_t   V;
    int32_t   D;
    int32_t   peel_k;           // Number of peeled outlier channels (0, 32, or 64)
    uint8_t*  d_hi;             // [V, D/2] high nibbles for all D channels
    uint8_t*  d_lo;             // [V, D/2] low nibbles for all D channels
    uint8_t*  d_peel_lo;        // [V, peel_k/2] contiguous low nibbles for peeled channels (NULL if peel_k==0)
    int32_t*  d_peel_idx;       // [peel_k] channel indices in [0, D) selected on held-out calibration
    uint8_t*  d_peel_mask;      // [D] 1 if channel is peeled, 0 otherwise
    float*    d_scales;         // [V] per-row fp32 scales
    float*    d_r_rest_tilde;   // [V] sound residual norm over non-peeled channels R
    float*    d_w_hat_norm;     // [V] sound upper bound on ||w_hat_hi||_2 for dp4a x-error
    float*    d_w_mag_norm;     // [V] sound pre-cancellation magnitude norm (||w||+||w_hi||+||w_lo_P||) for FP32 slack
    int32_t   has_nonfinite;    // 1 if any row scale is non-finite or exceeds no-overflow domain -> exact fallback
} e4h_i8_peel_weights_t;

// Workspace lifecycle
cudaError_t e4h_work_buffer_create(e4h_work_buffer_t* wb, int32_t V_cap, int32_t D_cap,
                                   int32_t M_cap, int32_t max_cand);
cudaError_t e4h_work_buffer_ensure_cublas(e4h_work_buffer_t* wb);
void        e4h_work_buffer_destroy(e4h_work_buffer_t* wb);

// Path 1 API (BF16 -> Q4_0(g=32) + exact_leader)
cudaError_t e4h_pack_bf16_q4(const __nv_bfloat16* d_w_bf16, int32_t V, int32_t D,
                             e4h_bf16_q4_weights_t* out_w, cudaStream_t stream);
void        e4h_free_bf16_q4(e4h_bf16_q4_weights_t* w);

cudaError_t e4h_bf16_exact_baseline(const __nv_bfloat16* d_w_bf16, const float* d_x,
                                    int32_t V, int32_t D, int32_t M, int32_t K,
                                    float* d_out_vals, int32_t* d_out_ids,
                                    e4h_work_buffer_t* wb, cudaStream_t stream);

cudaError_t e4h_bf16_cublas_baseline(cublasHandle_t handle, const __nv_bfloat16* d_w_bf16,
                                     const __nv_bfloat16* d_x_bf16, int32_t V, int32_t D,
                                     int32_t M, int32_t K, float* d_out_vals, int32_t* d_out_ids,
                                     e4h_work_buffer_t* wb, cudaStream_t stream);

cudaError_t e4h_bf16_q4_forward(const e4h_bf16_q4_weights_t* w, const float* d_x,
                                int32_t M, int32_t K, e4h_q4_mode_t mode,
                                int32_t use_exact_leader,
                                float* d_out_vals, int32_t* d_out_ids,
                                int32_t* d_out_survivors, int32_t* d_out_fallbacks,
                                e4h_work_buffer_t* wb, cudaStream_t stream);

// Path 2 API (Q8_0(g=32) -> 4+4 lossless nibble-split + exact_leader)
cudaError_t e4h_pack_q8_nibble(const int8_t* d_q8_codes, const __half* d_q8_scales,
                               int32_t V, int32_t D,
                               e4h_q8_nibble_weights_t* out_w, cudaStream_t stream);
void        e4h_free_q8_nibble(e4h_q8_nibble_weights_t* w);

cudaError_t e4h_q8_exact_baseline(const int8_t* d_q8_codes, const __half* d_q8_scales,
                                  const float* d_x, int32_t V, int32_t D, int32_t M, int32_t K,
                                  float* d_out_vals, int32_t* d_out_ids,
                                  e4h_work_buffer_t* wb, cudaStream_t stream);

cudaError_t e4h_q8_nibble_forward(const e4h_q8_nibble_weights_t* w, const float* d_x,
                                  int32_t M, int32_t K, e4h_rad_mode_t rad_mode,
                                  int32_t use_exact_leader,
                                  float* d_out_vals, int32_t* d_out_ids,
                                  int32_t* d_out_survivors, int32_t* d_out_fallbacks,
                                  e4h_work_buffer_t* wb, cudaStream_t stream);

// Path 3 API (Per-Row INT8 -> 4+4 lossless nibble-split + Peel-k + exact_leader)
cudaError_t e4h_pack_i8_peel(const int8_t* d_i8_codes, const float* d_scales,
                             int32_t V, int32_t D,
                             const int32_t* h_peel_idx, int32_t peel_k,
                             e4h_i8_peel_weights_t* out_w, cudaStream_t stream);
void        e4h_free_i8_peel(e4h_i8_peel_weights_t* w);

cudaError_t e4h_i8_exact_baseline(const int8_t* d_i8_codes, const float* d_scales,
                                  const float* d_x, int32_t V, int32_t D, int32_t M, int32_t K,
                                  float* d_out_vals, int32_t* d_out_ids,
                                  e4h_work_buffer_t* wb, cudaStream_t stream);

cudaError_t e4h_i8_cublas_tc_baseline(cublasHandle_t handle, const int8_t* d_i8_codes,
                                      const float* d_scales, const int8_t* d_x_i8,
                                      const float* d_x_scales, int32_t V, int32_t D,
                                      int32_t M, int32_t K,
                                      float* d_out_vals, int32_t* d_out_ids,
                                      e4h_work_buffer_t* wb, cudaStream_t stream);

cudaError_t e4h_i8_peel_forward(const e4h_i8_peel_weights_t* w, const float* d_x,
                                int32_t M, int32_t K, int32_t use_exact_leader,
                                float* d_out_vals, int32_t* d_out_ids,
                                int32_t* d_out_survivors, int32_t* d_out_fallbacks,
                                e4h_work_buffer_t* wb, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

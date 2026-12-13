// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// exact_4bit_head.h: Public C ABI for bit-exact 4-bit certified LM-head screening.
//
// Design invariants:
// 1. Zero mutable state in packed weight structs: all scratch lives in a caller-owned
//    per-call e4h_work_buffer_t, guaranteeing thread- and stream-safety across concurrent contexts.
// 2. Zero full-vocabulary [M, V] logit writes on the screened fast path.
// 3. Deterministic lowest-index tie-breaking under IEEE-754 ordering, with race-free read-only
//    overflow guarding during multi-block candidate filtering and sound fallback on non-finite
//    inputs, out-of-domain magnitudes, non-finite weight scales, or candidate-buffer overflow.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Screening kernel activation precision modes
typedef enum {
    E4H_Q4_DP4A = 0,  // Stage 1 uses Q8_1(g=32) quantized x + __dp4a with sound x-error term
    E4H_Q4_FP32 = 1   // Stage 1 uses FP32 x directly (zero x-quantization error; M == 1 only)
} e4h_q4_mode_t;

// Group-32 4-bit proxy encoder variants for Path 1 (both share identical Q4_0-style nibble layout)
typedef enum {
    E4H_ENC_ABSMAX_DIV7 = 0, // Group-32 symmetric INT4 proxy: d = fp16(max|w|/7), q in [-8, 7]
    E4H_ENC_GGML_Q4_0   = 1  // ggml reference Q4_0 encoder: d = fp16(signed_max_abs / -8.0f), u = clamp(trunc(w/d+8.5),0,15)
} e4h_q4_encoder_t;

// Path 2 radius modes (both share 0.00% extra weight-plane bytes: 16B hi + 2B fp16 scale + 16B lo = 34B/blk;
// total persistent packing allocates 8V norm bytes (+0.33%-0.37%), of which L1 mode reads only w_hat_norm (+0.16%-0.18%))
typedef enum {
    E4H_RAD_CS             = 0, // Tighter FP64-derived per-row Euclidean residual norm r_tilde + w_hat_norm
    E4H_RAD_L1_NO_RES_NORM = 1  // Block-wise L1 residual bound (skips r_tilde reads; still reads w_hat_norm for DP4A x-error)
} e4h_rad_mode_t;

// Backwards-compatible alias for earlier callers
#ifndef E4H_RAD_L1_ZERO_META
#define E4H_RAD_L1_ZERO_META E4H_RAD_L1_NO_RES_NORM
#endif

// Live CUDA actual-bounds audit summary (compares actual GPU Stage-1 L_i, U_i against exact dense CUDA kernel)
typedef struct {
    int64_t total_rows_checked;
    int64_t violations_lower;     // rows where finite GPU L_i > exact CUDA s_i
    int64_t violations_upper;     // rows where finite GPU U_i < exact CUDA s_i
    int64_t fallback_queries;     // queries flagged nonfinite / out-of-domain by Stage 0 or pack
    double  min_lower_slack;      // min(s_i - L_i) across all checked finite rows
    double  min_upper_slack;      // min(U_i - s_i) across all checked finite rows
    double  min_rel_lower_slack;  // min((s_i - L_i) / max(U_i - L_i, 1e-30))
    double  min_rel_upper_slack;  // min((U_i - s_i) / max(U_i - L_i, 1e-30))
    int32_t min_lower_query_id;
    int32_t min_lower_row_id;
    int32_t min_upper_query_id;
    int32_t min_upper_row_id;
} e4h_bounds_audit_t;

// Caller-owned per-call workspace (reusable across calls on a single stream; no shared weight races).
typedef struct {
    int32_t V_cap;
    int32_t D_cap;
    int32_t M_cap;
    int32_t max_cand;

    float*    d_u_buf;         // [M_cap, V_cap] Stage-1 upper bounds (4*M_cap*V_cap bytes)
    float*    d_h_norm;        // [M_cap] sound upper bound on ||x||_2 (or ||x_R||_2 when peeled)
    float*    d_h_norm_full;   // [M_cap] sound upper bound on full ||x||_2 (for full-domain FP32 slack)
    float*    d_h_err_norm;    // [M_cap] sound upper bound on ||x - x_hat||_2 for Q8_1 dp4a
    float*    d_h_block_l1;    // [M_cap, D_cap/32] per-block L1 norm of x for Q8_0 L1 bound
    int8_t*   d_xq;            // [M_cap, D_cap] Q8_1 quantized x codes
    float*    d_xd;            // [M_cap, D_cap/32] Q8_1 block scales
    int32_t*  d_xs;            // [M_cap, D_cap/32] Q8_1 block sums (for unsigned nibble offset)
    int32_t*  d_x_nonfinite;   // [M_cap] non-finite / out-of-domain flag per batch row

    // Leader tracking & thresholds (packed uint64 order keys for block reductions)
    uint64_t* d_block_top;     // [M_cap, max_blocks] per-CTA best (mid, id)
    uint64_t* d_block_lb;      // [M_cap, max_blocks] per-CTA best lower bound L_i for safe T = max(T_0, s_j)
    int32_t*  d_leader_ids;    // [M_cap, 64] top-K midpoint leaders
    float*    d_thresh;        // [M_cap] sound pruning threshold tau_i

    // Candidate lists & overflow guards
    int32_t*  d_cand_ids;      // [M_cap, max_cand]
    int32_t*  d_cand_counts;   // [M_cap] exact pre-fallback survivor count per row
    int32_t*  d_overflow;      // [M_cap] 1 if fallback triggered, 0 otherwise
    int32_t*  d_union_ids;     // [max_cand] reserved for optional union batching
    int32_t*  d_union_count;   // [1]
    uint8_t*  d_union_seen;    // [V_cap]

    // Scratch for cuBLAS baselines (allocated lazily only when cuBLAS baseline is called)
    float*    d_cublas_logits; // [M_cap, V_cap]
    int32_t*  d_cublas_i32;    // [M_cap, V_cap]
    int32_t   cublas_allocated;
} e4h_work_buffer_t;

// Path 1: BF16 weights + group-32 symmetric INT4 screening proxy (Q4_0-style layout)
typedef struct {
    int32_t        V;
    int32_t        D;
    e4h_q4_encoder_t encoder;        // E4H_ENC_ABSMAX_DIV7 or E4H_ENC_GGML_Q4_0
    const __nv_bfloat16* d_w_bf16;   // [V, D] original exact BF16 weights (not owned)
    uint8_t*       d_q4_nibbles;     // [V, D/2] packed 4-bit unsigned nibbles (q + 8), 2 per byte
    __half*        d_q4_scales;      // [V, D/32] fp16 group scales
    float*         d_r_tilde;        // [V] sound Higham-inflated Euclidean residual radius
    float*         d_w_hat_norm;     // [V] sound upper bound on ||w_hat||_2 for dp4a x-error
    int32_t        has_nonfinite;    // 1 if any weight or scale is non-finite/OOD -> exact fallback
} e4h_bf16_q4_weights_t;

// Matched SpecPilot-style INT8 certified screening proxy for BF16 weights (per-row symmetric INT8)
typedef struct {
    int32_t        V;
    int32_t        D;
    const __nv_bfloat16* d_w_bf16;   // [V, D] original exact BF16 weights (not owned)
    int8_t*        d_i8_codes;       // [V, D] per-row symmetric INT8 codes in [-127, 127]
    float*         d_i8_scales;      // [V] per-row fp32 scales (amax / 127)
    float*         d_r_tilde;        // [V] sound Higham-inflated Euclidean residual radius
    float*         d_w_hat_norm;     // [V] sound upper bound on ||w_hat||_2 for dp4a x-error
    int32_t        has_nonfinite;    // 1 if any weight or scale is non-finite/OOD -> exact fallback
} e4h_bf16_i8_weights_t;

// Path 2: Q8_0(g=32) lossless 4+4 nibble-split (0.00% extra weight-plane bytes: 16B hi + 2B d + 16B lo = 34B/blk)
typedef struct {
    int32_t  V;
    int32_t  D;
    uint8_t* d_hi;              // [V, D/2] Plane A high nibbles
    __half*  d_scales;          // [V, D/32] Plane A fp16 group scales
    uint8_t* d_lo;              // [V, D/2] Plane B low nibbles (untouched on Stage 1)
    float*   d_r_tilde;         // [V] CS residual norm (+0.18-0.19%); skipped in E4H_RAD_L1_NO_RES_NORM
    float*   d_w_hat_norm;      // [V] sound upper bound on ||w_hat||_2 (+0.16-0.18%; used by both modes)
    int32_t  has_nonfinite;     // 1 if any fp16 scale is non-finite/OOD -> exact fallback
} e4h_q8_nibble_weights_t;

// Path 3: Per-Row INT8 lossless 4+4 nibble-split + Persistent Outlier-Channel Peeling (Peel-k)
// Persistent overhead over V*(D+4): (k/2)*V peel_lo + 12*V norms + D mask + 4*k idx = (k/2 + 12)*V + D + 4*k bytes.
// For Peel-64: 44*V + D + 256 bytes (2.1447% Qwen4 248K x 2048; 1.9070% Inkling 200K x 2304).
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

// Build metadata
const char* e4h_build_flags(void);
int32_t     e4h_cuda_compiler_version(void);

// Workspace lifecycle & inspection
cudaError_t e4h_work_buffer_create(e4h_work_buffer_t* wb, int32_t V_cap, int32_t D_cap,
                                   int32_t M_cap, int32_t max_cand);
cudaError_t e4h_work_buffer_ensure_cublas(e4h_work_buffer_t* wb);
size_t      e4h_work_buffer_bytes(const e4h_work_buffer_t* wb);
cudaError_t e4h_work_buffer_read_raw_counts(const e4h_work_buffer_t* wb, int32_t M,
                                            int32_t* h_counts, cudaStream_t stream);
void        e4h_work_buffer_destroy(e4h_work_buffer_t* wb);

// Path 1 API (BF16 -> group-32 symmetric INT4 proxy + exact_leader)
cudaError_t e4h_pack_bf16_q4(const __nv_bfloat16* d_w_bf16, int32_t V, int32_t D,
                             e4h_bf16_q4_weights_t* out_w, cudaStream_t stream);
cudaError_t e4h_pack_bf16_q4_ex(const __nv_bfloat16* d_w_bf16, int32_t V, int32_t D,
                                e4h_q4_encoder_t encoder,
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

cudaError_t e4h_bf16_q4_audit_bounds(const e4h_bf16_q4_weights_t* w, const float* d_x,
                                     int32_t N_queries, e4h_q4_mode_t mode,
                                     e4h_bounds_audit_t* out_audit,
                                     e4h_work_buffer_t* wb, cudaStream_t stream);

// Matched SpecPilot-style INT8 certified BF16 screen API
cudaError_t e4h_pack_bf16_i8(const __nv_bfloat16* d_w_bf16, int32_t V, int32_t D,
                             e4h_bf16_i8_weights_t* out_w, cudaStream_t stream);
void        e4h_free_bf16_i8(e4h_bf16_i8_weights_t* w);
cudaError_t e4h_bf16_i8_forward(const e4h_bf16_i8_weights_t* w, const float* d_x,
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

cudaError_t e4h_q8_nibble_audit_bounds(const e4h_q8_nibble_weights_t* w, const float* d_x,
                                       int32_t N_queries, e4h_rad_mode_t rad_mode,
                                       e4h_bounds_audit_t* out_audit,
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

cudaError_t e4h_i8_peel_audit_bounds(const e4h_i8_peel_weights_t* w, const float* d_x,
                                     int32_t N_queries,
                                     e4h_bounds_audit_t* out_audit,
                                     e4h_work_buffer_t* wb, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

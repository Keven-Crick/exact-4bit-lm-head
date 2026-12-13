// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// workspace.cu: Per-call work buffer lifecycle & build metadata (zero shared mutable state in weight structs).

#include "exact_4bit_head.h"
#include <string.h>

#ifndef E4H_BUILD_FLAGS_STR
#define E4H_BUILD_FLAGS_STR "-O3 -std=c++17 -ftz=false --fmad=true"
#endif

extern "C" {

const char* e4h_build_flags(void) {
    return E4H_BUILD_FLAGS_STR;
}

int32_t e4h_cuda_compiler_version(void) {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
    return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
    return CUDART_VERSION;
#endif
}

size_t e4h_work_buffer_bytes(const e4h_work_buffer_t* wb) {
    if (!wb || wb->V_cap <= 0 || wb->D_cap <= 0 || wb->M_cap <= 0 || wb->max_cand <= 0) return 0;
    const size_t M = (size_t) wb->M_cap;
    const size_t V = (size_t) wb->V_cap;
    const size_t D = (size_t) wb->D_cap;
    const size_t nb = D / 32;
    const size_t max_blocks = (V + 31) / 32;
    const size_t mc = (size_t) wb->max_cand;

    size_t tot = 0;
    tot += M * V * sizeof(float);           // d_u_buf
    tot += M * sizeof(float) * 3;           // d_h_norm, d_h_norm_full, d_h_err_norm
    tot += M * nb * sizeof(float);          // d_h_block_l1
    tot += M * D * sizeof(int8_t);          // d_xq
    tot += M * nb * sizeof(float);          // d_xd
    tot += M * nb * sizeof(int32_t);        // d_xs
    tot += M * sizeof(int32_t);             // d_x_nonfinite
    tot += M * max_blocks * sizeof(uint64_t) * 2; // d_block_top, d_block_lb
    tot += M * 64 * sizeof(int32_t);        // d_leader_ids
    tot += M * sizeof(float);               // d_thresh
    tot += M * mc * sizeof(int32_t);        // d_cand_ids
    tot += M * sizeof(int32_t) * 2;         // d_cand_counts, d_overflow
    tot += mc * sizeof(int32_t);            // d_union_ids
    tot += sizeof(int32_t);                 // d_union_count
    tot += V * sizeof(uint8_t);             // d_union_seen
    if (wb->cublas_allocated) {
        tot += M * V * (sizeof(float) + sizeof(int32_t));
    }
    return tot;
}

cudaError_t e4h_work_buffer_read_raw_counts(const e4h_work_buffer_t* wb, int32_t M,
                                            int32_t* h_counts, cudaStream_t stream) {
    if (!wb || !h_counts || M <= 0 || M > wb->M_cap) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemcpyAsync(h_counts, wb->d_cand_counts,
                                      (size_t) M * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    return cudaStreamSynchronize(stream);
}

cudaError_t e4h_work_buffer_create(e4h_work_buffer_t* wb, int32_t V_cap, int32_t D_cap,
                                   int32_t M_cap, int32_t max_cand) {
    if (!wb || V_cap <= 0 || D_cap <= 0 || (D_cap % 32) != 0 || M_cap <= 0 || max_cand <= 0) {
        return cudaErrorInvalidValue;
    }
    memset(wb, 0, sizeof(*wb));
    wb->V_cap    = V_cap;
    wb->D_cap    = D_cap;
    wb->M_cap    = M_cap;
    wb->max_cand = max_cand;

    const int32_t nb         = D_cap / 32;
    const int32_t max_blocks = (V_cap + 31) / 32; // conservative upper bound on per-CTA slots

    cudaError_t err = cudaSuccess;
    #define ALLOC(ptr, bytes) do { \
        err = cudaMalloc((void**)&(ptr), (size_t)(bytes)); \
        if (err != cudaSuccess) { e4h_work_buffer_destroy(wb); return err; } \
    } while (0)

    ALLOC(wb->d_u_buf,       (size_t) M_cap * V_cap * sizeof(float));
    ALLOC(wb->d_h_norm,      (size_t) M_cap * sizeof(float));
    ALLOC(wb->d_h_norm_full, (size_t) M_cap * sizeof(float));
    ALLOC(wb->d_h_err_norm,  (size_t) M_cap * sizeof(float));
    ALLOC(wb->d_h_block_l1,  (size_t) M_cap * nb * sizeof(float));
    ALLOC(wb->d_xq,          (size_t) M_cap * D_cap * sizeof(int8_t));
    ALLOC(wb->d_xd,          (size_t) M_cap * nb * sizeof(float));
    ALLOC(wb->d_xs,          (size_t) M_cap * nb * sizeof(int32_t));
    ALLOC(wb->d_x_nonfinite, (size_t) M_cap * sizeof(int32_t));

    ALLOC(wb->d_block_top,   (size_t) M_cap * max_blocks * sizeof(uint64_t));
    ALLOC(wb->d_block_lb,    (size_t) M_cap * max_blocks * sizeof(uint64_t));
    ALLOC(wb->d_leader_ids,  (size_t) M_cap * 64 * sizeof(int32_t));
    ALLOC(wb->d_thresh,      (size_t) M_cap * sizeof(float));

    ALLOC(wb->d_cand_ids,    (size_t) M_cap * max_cand * sizeof(int32_t));
    ALLOC(wb->d_cand_counts, (size_t) M_cap * sizeof(int32_t));
    ALLOC(wb->d_overflow,    (size_t) M_cap * sizeof(int32_t));
    ALLOC(wb->d_union_ids,   (size_t) max_cand * sizeof(int32_t));
    ALLOC(wb->d_union_count, sizeof(int32_t));
    ALLOC(wb->d_union_seen,  (size_t) V_cap * sizeof(uint8_t));

    #undef ALLOC
    return cudaSuccess;
}

cudaError_t e4h_work_buffer_ensure_cublas(e4h_work_buffer_t* wb) {
    if (!wb) return cudaErrorInvalidValue;
    if (wb->cublas_allocated) return cudaSuccess;
    cudaError_t err = cudaMalloc((void**)&wb->d_cublas_logits,
                                 (size_t) wb->M_cap * wb->V_cap * sizeof(float));
    if (err != cudaSuccess) return err;
    err = cudaMalloc((void**)&wb->d_cublas_i32,
                     (size_t) wb->M_cap * wb->V_cap * sizeof(int32_t));
    if (err != cudaSuccess) {
        cudaFree(wb->d_cublas_logits);
        wb->d_cublas_logits = nullptr;
        return err;
    }
    wb->cublas_allocated = 1;
    return cudaSuccess;
}

void e4h_work_buffer_destroy(e4h_work_buffer_t* wb) {
    if (!wb) return;
    cudaFree(wb->d_u_buf);
    cudaFree(wb->d_h_norm);
    cudaFree(wb->d_h_norm_full);
    cudaFree(wb->d_h_err_norm);
    cudaFree(wb->d_h_block_l1);
    cudaFree(wb->d_xq);
    cudaFree(wb->d_xd);
    cudaFree(wb->d_xs);
    cudaFree(wb->d_x_nonfinite);
    cudaFree(wb->d_block_top);
    cudaFree(wb->d_block_lb);
    cudaFree(wb->d_leader_ids);
    cudaFree(wb->d_thresh);
    cudaFree(wb->d_cand_ids);
    cudaFree(wb->d_cand_counts);
    cudaFree(wb->d_overflow);
    cudaFree(wb->d_union_ids);
    cudaFree(wb->d_union_count);
    cudaFree(wb->d_union_seen);
    cudaFree(wb->d_cublas_logits);
    cudaFree(wb->d_cublas_i32);
    memset(wb, 0, sizeof(*wb));
}

} // extern "C"

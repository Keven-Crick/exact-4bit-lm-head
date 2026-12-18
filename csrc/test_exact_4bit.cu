// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// test_exact_4bit.cu: Comprehensive unit, stress, and adversarial hardening test suite.
// Covers:
//   - Race-free filter boundary stress: exact survivor counts cap-1, cap, cap+1 across multi-blocks
//   - All-tie nonzero rows & x=0 all-tie worst cases (K=1, 10, 64)
//   - Nonfinite queries (NaN, +Inf, -Inf) and nonfinite weights/scales
//   - K > num_seed_blocks forced fallback
//   - Mixed batch with normal + overflowing rows simultaneously (checking fb, surv, IDs, score bits)
//   - K=1, 10, 64 across all 3 paths; non-multiples-of-128 V (127, 129, 8197, 10007)
//   - Dual concurrent streams with separate workspaces across all paths
//   - BF16-rounded tie test ((1,0) vs (1,2^-10) zero-padded to 32) documenting FP32 vs BF16 semantics
//   - Dispatch hygiene (E4H_Q4_FP32 rejects M > 1), ggml Q4_0 vs absmax/7 encoder parity
//   - Matched SpecPilot-style INT8 certified BF16 screen (max(lb) & exact_leader)
//   - Live CUDA actual-bounds audit across all 3 paths (0 interval violations)
//   - Adversarial regressions: Peel-32/64 FP32 cancellation, finite extreme overflow, signed-zero ties
//   - Explicit timing of flooded/overflowing queries including full-scan cost

#include "exact_4bit_head.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static float rand_norm(uint32_t& s) {
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) sum += (float)(xorshift32(s) & 0xFFFFu) / 65536.0f - 0.5f;
    return sum * 1.41421356f;
}

static bool float_bits_eq(float a, float b) {
    if (isnan(a) && isnan(b)) return true;
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

static int compare_topk(const char* label, int M, int K,
                        const std::vector<float>& ref_v, const std::vector<int32_t>& ref_i,
                        const std::vector<float>& got_v, const std::vector<int32_t>& got_i) {
    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int idx = m * K + k;
            if (ref_i[idx] != got_i[idx] || !float_bits_eq(ref_v[idx], got_v[idx])) {
                if (mismatches < 5) {
                    fprintf(stderr, "[FAIL] %s m=%d k=%d: ref=(id=%d, val=%.8g) got=(id=%d, val=%.8g)\n",
                            label, m, k, ref_i[idx], ref_v[idx], got_i[idx], got_v[idx]);
                }
                mismatches++;
            }
        }
    }
    return mismatches;
}

// ============================================================================
// Suite 1: Filter Concurrency & Boundary Stress (cap-1, cap, cap+1 multi-block,
//          mixed normal+overflowing batch, all-tie nonzero, K > num_seed_blocks,
//          K=64, non-128 V, BF16-rounded tie, dispatch hygiene, flooded latency)
// ============================================================================
static int test_filter_and_boundary_stress() {
    printf("--- Filter Concurrency & Boundary Stress Suite ---\n");
    int fails = 0;

    // 1. Exact candidate counts: cap-1, cap, cap+1 across MULTIPLE thread blocks!
    // Construct BF16 weights with V = 8192 (32 filter blocks), D = 64, max_cand = 1024.
    // Exact rows [0..target-1] have identical high positive weight (score = +10.0),
    // all remaining rows [target..V-1] have negative weight (score = -10.0).
    // With small radius delta << 10, EXACTLY `target` rows have U_i >= tau!
    {
        const int V = 8192, D = 64, cap = 1024;
        std::vector<float> hx(D, 0.0f);
        hx[0] = 10.0f;
        float* d_x = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, D * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * sizeof(float), cudaMemcpyHostToDevice));

        __nv_bfloat16* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, (size_t) V * D * sizeof(__nv_bfloat16)));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 4, cap));

        float *d_rv, *d_gv; int32_t *d_ri, *d_gi, *d_sv, *d_fb;
        CHECK_CUDA(cudaMalloc(&d_rv, 4 * 64 * 4)); CHECK_CUDA(cudaMalloc(&d_gv, 4 * 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_ri, 4 * 64 * 4)); CHECK_CUDA(cudaMalloc(&d_gi, 4 * 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_sv, 4 * 4));      CHECK_CUDA(cudaMalloc(&d_fb, 4 * 4));

        for (int target : {cap - 1, cap, cap + 1}) {
            std::vector<__nv_bfloat16> hw((size_t) V * D, __float2bfloat16(0.0f));
            for (int r = 0; r < V; ++r) {
                // Place surviving rows scattered across all blocks (stride) so multi-block atomics contend!
                int pos = (r * 7) % V;
                bool is_high = (r < target);
                hw[(size_t) pos * D + 0] = __float2bfloat16(is_high ? 1.0f : -1.0f);
            }
            CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            e4h_bf16_q4_weights_t qw;
            CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));

            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, 1, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, 1, E4H_Q4_FP32, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rv(1), gv(1);
            std::vector<int32_t> ri(1), gi(1), sv(1), fb(1), raw_cnt(1);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_rv, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_gv, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ri, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_gi, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sv.data(), d_sv, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(e4h_work_buffer_read_raw_counts(&wb, 1, raw_cnt.data(), 0));

            int expected_fb = (target > cap) ? 1 : 0;
            int expected_sv = (target > cap) ? -1 : target;
            int mm = compare_topk("Multi-block cap boundary", 1, 1, rv, ri, gv, gi);
            if (fb[0] != expected_fb || sv[0] != expected_sv || raw_cnt[0] != target) {
                fprintf(stderr, "[FAIL] target=%d cap=%d: fb=%d (exp %d) sv=%d (exp %d) raw=%d (exp %d)\n",
                        target, cap, fb[0], expected_fb, sv[0], expected_sv, raw_cnt[0], target);
                mm++;
            }
            printf("  [%s] Multi-block count=%4d (cap=%d)    surv=%5d raw=%4d fb=%d mm=%d\n",
                   mm == 0 ? "PASS" : "FAIL", target, cap, sv[0], raw_cnt[0], fb[0], mm);
            fails += mm;
            e4h_free_bf16_q4(&qw);
        }

        // 2. Mixed batch M=4: rows 0 & 2 normal peaked (fb=0), rows 1 & 3 flooded (fb=1)!
        {
            uint32_t rng = 99991u;
            std::vector<__nv_bfloat16> hw((size_t) V * D);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(rand_norm(rng) * 0.05f);
            // Make row 13 match channel 0..31 strongly, row 500 match channel 32..63 strongly
            for (int j = 0; j < 32; ++j) hw[(size_t) 13 * D + j] = __float2bfloat16(1.0f);
            for (int j = 32; j < 64; ++j) hw[(size_t) 500 * D + j] = __float2bfloat16(1.0f);
            CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            e4h_bf16_q4_weights_t qw;
            CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));

            std::vector<float> hx4(4 * D, 0.0f);
            for (int j = 0; j < 32; ++j)  hx4[0 * D + j] = 8.0f;  // row 0: peaked -> fb=0
            // row 1: x=0 -> all-tie V=8192 > cap=1024 -> fb=1
            for (int j = 32; j < 64; ++j) hx4[2 * D + j] = 8.0f;  // row 2: peaked -> fb=0
            hx4[3 * D + 5] = NAN;                                  // row 3: NaN -> fb=1

            float* d_x4 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x4, hx4.size() * 4));
            CHECK_CUDA(cudaMemcpy(d_x4, hx4.data(), hx4.size() * 4, cudaMemcpyHostToDevice));

            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x4, V, D, 4, 1, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x4, 4, 1, E4H_Q4_DP4A, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rv(4), gv(4);
            std::vector<int32_t> ri(4), gi(4), sv(4), fb(4);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_rv, 16, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_gv, 16, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ri, 16, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_gi, 16, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sv.data(), d_sv, 16, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, 16, cudaMemcpyDeviceToHost));

            int mm = compare_topk("Mixed normal+overflow M=4", 4, 1, rv, ri, gv, gi);
            if (fb[0] != 0 || fb[1] != 1 || fb[2] != 0 || fb[3] != 1 || sv[1] != -1 || sv[3] != -1) {
                fprintf(stderr, "[FAIL] Mixed batch fb={%d,%d,%d,%d} sv={%d,%d,%d,%d}\n",
                        fb[0], fb[1], fb[2], fb[3], sv[0], sv[1], sv[2], sv[3]);
                mm++;
            }
            printf("  [%s] Mixed normal+overflow batch M=4      fb={%d,%d,%d,%d} sv={%d,%d,%d,%d} mm=%d\n",
                   mm == 0 ? "PASS" : "FAIL", fb[0], fb[1], fb[2], fb[3], sv[0], sv[1], sv[2], sv[3], mm);
            fails += mm;

            // Dispatch hygiene: E4H_Q4_FP32 MUST reject M > 1!
            cudaError_t fp32_m4_err = e4h_bf16_q4_forward(&qw, d_x4, 4, 1, E4H_Q4_FP32, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0);
            int mm_disp = (fp32_m4_err == cudaErrorInvalidValue) ? 0 : 1;
            printf("  [%s] Dispatch hygiene FP32 M=4 rejected   err=%d mm=%d\n",
                   mm_disp == 0 ? "PASS" : "FAIL", (int) fp32_m4_err, mm_disp);
            fails += mm_disp;

            // Explicit flooded query timing (full-scan + fallback cost!)
            std::vector<float> hx_zero(D, 0.0f);
            CHECK_CUDA(cudaMemcpy(d_x, hx_zero.data(), D * 4, cudaMemcpyHostToDevice));
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, 1, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, 1, E4H_Q4_DP4A, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());
            float ms_dense = 0, ms_flood = 0;
            CHECK_CUDA(cudaEventRecord(e0));
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, 1, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            CHECK_CUDA(cudaEventElapsedTime(&ms_dense, e0, e1));
            CHECK_CUDA(cudaEventRecord(e0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, 1, E4H_Q4_DP4A, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            CHECK_CUDA(cudaEventElapsedTime(&ms_flood, e0, e1));
            printf("  [PASS] Flooded query full-scan timing       dense=%.4fms flood=%.4fms (ratio=%.2fx)\n",
                   ms_dense, ms_flood, ms_dense > 0 ? ms_flood / ms_dense : 0.0f);
            CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));

            cudaFree(d_x4);
            e4h_free_bf16_q4(&qw);
        }

        // 3. All-tie NONZERO row (every row identical with nonzero x -> K=1, 10, 64)
        {
            std::vector<__nv_bfloat16> hw((size_t) V * D);
            for (int r = 0; r < V; ++r) {
                for (int j = 0; j < D; ++j) hw[(size_t) r * D + j] = __float2bfloat16((j % 2 == 0) ? 0.5f : -0.25f);
            }
            std::vector<float> hx_nz(D, 1.5f);
            CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x, hx_nz.data(), D * 4, cudaMemcpyHostToDevice));
            e4h_bf16_q4_weights_t qw;
            CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));
            for (int K : {1, 10, 64}) {
                CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, K, d_rv, d_ri, &wb, 0));
                CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, K, E4H_Q4_DP4A, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<float> rv(K), gv(K); std::vector<int32_t> ri(K), gi(K);
                CHECK_CUDA(cudaMemcpy(rv.data(), d_rv, K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gv.data(), d_gv, K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ri.data(), d_ri, K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gi.data(), d_gi, K * 4, cudaMemcpyDeviceToHost));
                int mm = compare_topk("All-tie nonzero", 1, K, rv, ri, gv, gi);
                for (int k = 0; k < K; ++k) if (gi[k] != k) mm++;
                printf("  [%s] All-tie nonzero rows K=%-2d            id0=%d id_last=%d mm=%d\n",
                       mm == 0 ? "PASS" : "FAIL", K, gi[0], gi[K - 1], mm);
                fails += mm;
            }
            e4h_free_bf16_q4(&qw);
        }

        cudaFree(d_w); cudaFree(d_x);
        cudaFree(d_rv); cudaFree(d_gv); cudaFree(d_ri); cudaFree(d_gi); cudaFree(d_sv); cudaFree(d_fb);
        e4h_work_buffer_destroy(&wb);
    }

    // 4. K > num_seed_blocks (V = 200 -> 2 seed blocks; test K = 10 & K = 64 -> clean fallback!)
    //    AND non-multiples-of-128 V = 127 & V = 129!
    for (int V : {127, 129, 200}) {
        const int D = 64;
        uint32_t rng = 54321u + (uint32_t) V;
        std::vector<__nv_bfloat16> hw((size_t) V * D);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(rand_norm(rng) * 0.1f);
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = rand_norm(rng);

        __nv_bfloat16* d_w; float *d_x, *d_rv, *d_gv; int32_t *d_ri, *d_gi, *d_sv, *d_fb;
        CHECK_CUDA(cudaMalloc(&d_w, hw.size() * 2)); CHECK_CUDA(cudaMalloc(&d_x, D * 4));
        CHECK_CUDA(cudaMalloc(&d_rv, 64 * 4)); CHECK_CUDA(cudaMalloc(&d_gv, 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_ri, 64 * 4)); CHECK_CUDA(cudaMalloc(&d_gi, 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_sv, 4));      CHECK_CUDA(cudaMalloc(&d_fb, 4));
        CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));

        e4h_bf16_q4_weights_t qw;
        CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, V));

        for (int K : {1, 10, 64}) {
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, K, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, K, E4H_Q4_DP4A, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> rv(K), gv(K); std::vector<int32_t> ri(K), gi(K), fb(1);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_rv, K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_gv, K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ri, K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_gi, K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, 4, cudaMemcpyDeviceToHost));
            int mm = compare_topk("K>num_seed_blocks / non-128 V", 1, K, rv, ri, gv, gi);
            int num_blocks = (V + 127) / 128;
            if (K > num_blocks && fb[0] != 1) mm++;
            printf("  [%s] V=%-3d (blocks=%d) K=%-2d                 fb=%d mm=%d\n",
                   mm == 0 ? "PASS" : "FAIL", V, num_blocks, K, fb[0], mm);
            fails += mm;
        }
        e4h_free_bf16_q4(&qw); e4h_work_buffer_destroy(&wb);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_rv); cudaFree(d_gv);
        cudaFree(d_ri); cudaFree(d_gi); cudaFree(d_sv); cudaFree(d_fb);
    }

    // 5. BF16-rounded tie test: weight rows (1, 0, ...) and (1, 2^-10, ...) zero-padded to D=32,
    //    activation x = (1, 1, 0, ...).
    //    Exact FP32 scores: row 0 = 1.0, row 1 = 1.0 + 2^-10 -> row 1 wins under FP32 contract!
    //    Rounding both scores to BF16 first yields 1.0 == 1.0 -> tie -> row 0 wins under BF16-output contract!
    {
        const int V = 2, D = 32;
        std::vector<__nv_bfloat16> hw(V * D, __float2bfloat16(0.0f));
        hw[0 * D + 0] = __float2bfloat16(1.0f);
        hw[0 * D + 1] = __float2bfloat16(0.0f);
        hw[1 * D + 0] = __float2bfloat16(1.0f);
        hw[1 * D + 1] = __float2bfloat16(ldexpf(1.0f, -10));
        std::vector<float> hx(D, 0.0f);
        hx[0] = 1.0f; hx[1] = 1.0f;

        __nv_bfloat16* d_w; float *d_x, *d_rv, *d_gv; int32_t *d_ri, *d_gi, *d_sv, *d_fb;
        CHECK_CUDA(cudaMalloc(&d_w, hw.size() * 2)); CHECK_CUDA(cudaMalloc(&d_x, D * 4));
        CHECK_CUDA(cudaMalloc(&d_rv, 4)); CHECK_CUDA(cudaMalloc(&d_gv, 4));
        CHECK_CUDA(cudaMalloc(&d_ri, 4)); CHECK_CUDA(cudaMalloc(&d_gi, 4));
        CHECK_CUDA(cudaMalloc(&d_sv, 4)); CHECK_CUDA(cudaMalloc(&d_fb, 4));
        CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));

        e4h_bf16_q4_weights_t qw;
        CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, 2));

        CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, 1, d_rv, d_ri, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, 1, E4H_Q4_FP32, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        float h_rv, h_gv; int32_t h_ri, h_gi;
        CHECK_CUDA(cudaMemcpy(&h_rv, d_rv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gv, d_gv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ri, d_ri, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gi, d_gi, 4, cudaMemcpyDeviceToHost));

        // Verify BF16 rounding actually collapses row 0 & row 1 to a tie while FP32 gives row 1
        float s0_bf16 = __bfloat162float(__float2bfloat16(1.0f));
        float s1_bf16 = __bfloat162float(__float2bfloat16(1.0f + ldexpf(1.0f, -10)));
        int mm = (h_ri == 1 && h_gi == 1 && float_bits_eq(h_rv, h_gv) && s0_bf16 == s1_bf16) ? 0 : 1;
        printf("  [%s] BF16-rounded tie ((1,0) vs (1,2^-10)) fp32_win=%d (%.7f) bf16_tie=(%.1f==%.1f) mm=%d\n",
               mm == 0 ? "PASS" : "FAIL", h_gi, h_gv, s0_bf16, s1_bf16, mm);
        fails += mm;

        e4h_free_bf16_q4(&qw); e4h_work_buffer_destroy(&wb);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_rv); cudaFree(d_gv);
        cudaFree(d_ri); cudaFree(d_gi); cudaFree(d_sv); cudaFree(d_fb);
    }

    return fails;
}

static int test_path1_suite() {
    printf("--- Path 1: BF16 -> group-32 INT4 (absmax/7 & ggml Q4_0) + SpecPilot INT8 ---\n");
    int fails = 0;
    uint32_t rng = 12345u;

    const int V = 10007; // non-multiple-of-128 vocab
    const int D = 512;
    const int M_max = 8;

    std::vector<__nv_bfloat16> h_w((size_t) V * D);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = __float2bfloat16(rand_norm(rng) * 0.05f);
    }
    for (int j = 0; j < D; ++j) h_w[(size_t) 42 * D + j] = h_w[(size_t) 7 * D + j];
    for (int j = 0; j < D; ++j) {
        h_w[(size_t) 101 * D + j] = h_w[(size_t) 100 * D + j];
        h_w[(size_t) 102 * D + j] = h_w[(size_t) 100 * D + j];
    }

    __nv_bfloat16* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    e4h_bf16_q4_weights_t qw, qw_ggml;
    e4h_bf16_i8_weights_t iw;
    CHECK_CUDA(e4h_pack_bf16_q4_ex(d_w, V, D, E4H_ENC_ABSMAX_DIV7, &qw, 0));
    CHECK_CUDA(e4h_pack_bf16_q4_ex(d_w, V, D, E4H_ENC_GGML_Q4_0, &qw_ggml, 0));
    CHECK_CUDA(e4h_pack_bf16_i8(d_w, V, D, &iw, 0));
    if (qw.has_nonfinite != 0 || qw_ggml.has_nonfinite != 0 || iw.has_nonfinite != 0) {
        fprintf(stderr, "Unexpected nonfinite on clean BF16\n"); fails++;
    }

    e4h_work_buffer_t wb, wb2;
    CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, M_max, 8192));
    CHECK_CUDA(e4h_work_buffer_create(&wb2, V, D, M_max, 8192));

    float *d_x, *d_ref_v, *d_got_v;
    int32_t *d_ref_i, *d_got_i, *d_surv, *d_fb;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) M_max * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_v, (size_t) M_max * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_got_v, (size_t) M_max * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_i, (size_t) M_max * 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_got_i, (size_t) M_max * 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_surv,  (size_t) M_max * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_fb,    (size_t) M_max * sizeof(int32_t)));

    auto run_case = [&](const char* name, const e4h_bf16_q4_weights_t* wptr, const std::vector<float>& hx,
                        int M, int K, e4h_q4_mode_t mode, int exact_leader, int expected_id0 = -1) {
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_forward(wptr, d_x, M, K, mode, exact_leader,
                                       d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> rv(M * K), gv(M * K);
        std::vector<int32_t> ri(M * K), gi(M * K), surv(M), fb(M);
        CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(surv.data(), d_surv, M * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, M * 4, cudaMemcpyDeviceToHost));

        int mm = compare_topk(name, M, K, rv, ri, gv, gi);
        if (expected_id0 >= 0 && gi[0] != expected_id0) {
            fprintf(stderr, "[FAIL] %s expected id0=%d got %d\n", name, expected_id0, gi[0]);
            mm++;
        }
        printf("  [%s] %-38s M=%d K=%2d surv0=%5d fb0=%d mismatches=%d\n",
               mm == 0 ? "PASS" : "FAIL", name, M, K, surv[0], fb[0], mm);
        fails += mm;
    };

    {
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = __bfloat162float(h_w[(size_t) 7 * D + j]) * 8.0f;
        run_case("Path1 absmax/7 tie K=1 dp4a",  &qw,      hx, 1, 1,  E4H_Q4_DP4A, 1, 7);
        run_case("Path1 absmax/7 tie K=1 fp32",  &qw,      hx, 1, 1,  E4H_Q4_FP32, 1, 7);
        run_case("Path1 ggml Q4_0 tie K=1 dp4a", &qw_ggml, hx, 1, 1,  E4H_Q4_DP4A, 1, 7);
        run_case("Path1 ggml Q4_0 tie K=1 fp32", &qw_ggml, hx, 1, 1,  E4H_Q4_FP32, 1, 7);
        run_case("Path1 tie K=10 dp4a",          &qw,      hx, 1, 10, E4H_Q4_DP4A, 1, 7);
        run_case("Path1 tie K=64 dp4a",          &qw,      hx, 1, 64, E4H_Q4_DP4A, 1, 7);

        // Live CUDA actual-bounds audit on both encoders (DP4A & FP32)
        e4h_bounds_audit_t aud_dp4a, aud_fp32, aud_ggml;
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_bf16_q4_audit_bounds(&qw, d_x, 1, E4H_Q4_DP4A, &aud_dp4a, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_audit_bounds(&qw, d_x, 1, E4H_Q4_FP32, &aud_fp32, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_audit_bounds(&qw_ggml, d_x, 1, E4H_Q4_DP4A, &aud_ggml, &wb, 0));
        int mm_a = (aud_dp4a.violations_lower + aud_dp4a.violations_upper +
                    aud_fp32.violations_lower + aud_fp32.violations_upper +
                    aud_ggml.violations_lower + aud_ggml.violations_upper) ? 1 : 0;
        printf("  [%s] Path1 live CUDA bounds audit           dp4a_min_u=%.3e fp32_min_u=%.3e ggml_min_u=%.3e viol=%d\n",
               mm_a == 0 ? "PASS" : "FAIL", aud_dp4a.min_upper_slack, aud_fp32.min_upper_slack, aud_ggml.min_upper_slack, mm_a);
        fails += mm_a;
    }

    // Batch M=4 and M=8 + SpecPilot INT8 screen parity (max(lb) & exact_leader)
    {
        std::vector<float> hx(8 * D);
        for (int m = 0; m < 8; ++m) {
            int target = (m == 0) ? 100 : (m * 997) % V;
            for (int j = 0; j < D; ++j) {
                hx[m * D + j] = __bfloat162float(h_w[(size_t) target * D + j]) * 6.0f + rand_norm(rng) * 0.15f;
            }
        }
        run_case("Path1 batch M=4 K=1 dp4a",  &qw, std::vector<float>(hx.begin(), hx.begin() + 4 * D), 4, 1, E4H_Q4_DP4A, 1);
        run_case("Path1 batch M=8 K=1 dp4a",  &qw, hx, 8, 1,  E4H_Q4_DP4A, 1);
        run_case("Path1 batch M=8 K=10 dp4a", &qw, hx, 8, 10, E4H_Q4_DP4A, 1);
        run_case("Path1 Arm A max(lb) M=1 K=1", &qw, std::vector<float>(hx.begin(), hx.begin() + D), 1, 1, E4H_Q4_DP4A, 0);

        // SpecPilot-style INT8 certified screen (M=1 & M=8, max(lb) & exact_leader)
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        for (int lead : {0, 1}) {
            for (int M : {1, 8}) {
                CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, M, 1, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(e4h_bf16_i8_forward(&iw, d_x, M, 1, E4H_Q4_DP4A, lead, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<float> rv(M), gv(M); std::vector<int32_t> ri(M), gi(M), sv(M), fb(M);
                CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(sv.data(), d_surv, M * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, M * 4, cudaMemcpyDeviceToHost));
                int mm = compare_topk("SpecPilot INT8 screen", M, 1, rv, ri, gv, gi);
                printf("  [%s] SpecPilot-INT8 lead=%d M=%d K= 1         surv0=%5d fb0=%d mismatches=%d\n",
                       mm == 0 ? "PASS" : "FAIL", lead, M, sv[0], fb[0], mm);
                fails += mm;
            }
        }

        // Path 1 dual-stream concurrency with separate workspaces
        cudaStream_t s1, s2;
        CHECK_CUDA(cudaStreamCreate(&s1)); CHECK_CUDA(cudaStreamCreate(&s2));
        float *gv1, *gv2, *rv1, *rv2; int32_t *gi1, *gi2, *ri1, *ri2;
        CHECK_CUDA(cudaMalloc(&gv1, 4)); CHECK_CUDA(cudaMalloc(&gv2, 4));
        CHECK_CUDA(cudaMalloc(&rv1, 4)); CHECK_CUDA(cudaMalloc(&rv2, 4));
        CHECK_CUDA(cudaMalloc(&gi1, 4)); CHECK_CUDA(cudaMalloc(&gi2, 4));
        CHECK_CUDA(cudaMalloc(&ri1, 4)); CHECK_CUDA(cudaMalloc(&ri2, 4));
        CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, 1, 1, E4H_Q4_DP4A, 1, gv1, gi1, nullptr, nullptr, &wb, s1));
        CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x + D, 1, 1, E4H_Q4_DP4A, 1, gv2, gi2, nullptr, nullptr, &wb2, s2));
        CHECK_CUDA(cudaStreamSynchronize(s1)); CHECK_CUDA(cudaStreamSynchronize(s2));
        CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, 1, 1, rv1, ri1, &wb, 0));
        CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x + D, V, D, 1, 1, rv2, ri2, &wb2, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        float hgv1, hgv2, hrv1, hrv2; int32_t hgi1, hgi2, hri1, hri2;
        CHECK_CUDA(cudaMemcpy(&hgv1, gv1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hgv2, gv2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hrv1, rv1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hrv2, rv2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hgi1, gi1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hgi2, gi2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hri1, ri1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hri2, ri2, 4, cudaMemcpyDeviceToHost));
        int mm_s = (hgi1 != hri1 || !float_bits_eq(hgv1, hrv1) || hgi2 != hri2 || !float_bits_eq(hgv2, hrv2)) ? 1 : 0;
        printf("  [%s] Path1 dual-stream concurrency          mismatches=%d\n", mm_s == 0 ? "PASS" : "FAIL", mm_s);
        fails += mm_s;
        cudaFree(gv1); cudaFree(gv2); cudaFree(rv1); cudaFree(rv2);
        cudaFree(gi1); cudaFree(gi2); cudaFree(ri1); cudaFree(ri2);
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }

    // Gate 1: x = 0 all-tie (K=1, 10, 64)
    {
        std::vector<float> hx(D, 0.0f);
        run_case("Gate1 x=0 all-tie K=1",  &qw, hx, 1, 1,  E4H_Q4_DP4A, 1, 0);
        run_case("Gate1 x=0 all-tie K=10", &qw, hx, 1, 10, E4H_Q4_DP4A, 1, 0);
        run_case("Gate1 x=0 all-tie K=64", &qw, hx, 1, 64, E4H_Q4_DP4A, 1, 0);
    }
    // Gate 2: NaN & +/-Inf query x
    {
        std::vector<float> hx(D, 1.0f);
        hx[17] = NAN;
        run_case("Gate2 single-lane NaN x K=1",  &qw, hx, 1, 1,  E4H_Q4_DP4A, 1);
        run_case("Gate2 single-lane NaN x K=10", &qw, hx, 1, 10, E4H_Q4_DP4A, 1);
        hx[17] = INFINITY;
        run_case("Gate2 +Inf x K=1",             &qw, hx, 1, 1,  E4H_Q4_DP4A, 1);
        hx[17] = -INFINITY;
        run_case("Gate2 -Inf x K=1",             &qw, hx, 1, 1,  E4H_Q4_DP4A, 1);
    }
    // Gate 3: Non-finite weight in W_bf16
    {
        std::vector<__nv_bfloat16> h_w_bad = h_w;
        h_w_bad[(size_t) 13 * D + 5] = __float2bfloat16(INFINITY);
        __nv_bfloat16* d_wb = nullptr;
        CHECK_CUDA(cudaMalloc(&d_wb, h_w_bad.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_wb, h_w_bad.data(), h_w_bad.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        e4h_bf16_q4_weights_t qwb;
        CHECK_CUDA(e4h_pack_bf16_q4(d_wb, V, D, &qwb, 0));
        int ok = (qwb.has_nonfinite == 1);
        std::vector<float> hx(D, 0.5f);
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_bf16_exact_baseline(d_wb, d_x, V, D, 1, 1, d_ref_v, d_ref_i, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_forward(&qwb, d_x, 1, 1, E4H_Q4_DP4A, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> rv(1), gv(1); std::vector<int32_t> ri(1), gi(1);
        CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, 4, cudaMemcpyDeviceToHost));
        int mm = compare_topk("Gate3 Inf weight", 1, 1, rv, ri, gv, gi) + (ok ? 0 : 1);
        int32_t fb_out = -1;
        CHECK_CUDA(cudaMemcpy(&fb_out, d_fb, 4, cudaMemcpyDeviceToHost));
        if (fb_out != 1) mm++;
        printf("  [%s] %-38s has_nf=%d fb=%d mismatches=%d\n", mm == 0 ? "PASS" : "FAIL",
               "Gate3 nonfinite weight fallback", qwb.has_nonfinite, fb_out, mm);
        fails += mm;
        e4h_free_bf16_q4(&qwb);
        cudaFree(d_wb);
    }

    e4h_free_bf16_q4(&qw); e4h_free_bf16_q4(&qw_ggml); e4h_free_bf16_i8(&iw);
    e4h_work_buffer_destroy(&wb); e4h_work_buffer_destroy(&wb2);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_ref_v); cudaFree(d_got_v);
    cudaFree(d_ref_i); cudaFree(d_got_i); cudaFree(d_surv); cudaFree(d_fb);
    return fails;
}

static int test_path2_suite() {
    printf("--- Path 2: Q8_0(g=32) -> 4+4 lossless nibble-split + exact_leader ---\n");
    int fails = 0;
    uint32_t rng = 67890u;

    const int V = 8197;
    const int D = 512;
    const int nb = D / 32;
    std::vector<int8_t> h_q((size_t) V * D);
    std::vector<__half> h_s((size_t) V * nb);
    for (int i = 0; i < V; ++i) {
        for (int b = 0; b < nb; ++b) {
            h_s[(size_t) i * nb + b] = __float2half(0.01f + 0.005f * (float)(xorshift32(rng) & 7u));
        }
        for (int j = 0; j < D; ++j) {
            h_q[(size_t) i * D + j] = (int8_t)((int)(xorshift32(rng) % 255u) - 127);
        }
    }
    for (int j = 0; j < D; ++j) h_q[(size_t) 99 * D + j] = h_q[(size_t) 5 * D + j];
    for (int b = 0; b < nb; ++b) h_s[(size_t) 99 * nb + b] = h_s[(size_t) 5 * nb + b];

    int8_t* d_q = nullptr; __half* d_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(__half), cudaMemcpyHostToDevice));

    e4h_q8_nibble_weights_t qw;
    CHECK_CUDA(e4h_pack_q8_nibble(d_q, d_s, V, D, &qw, 0));

    e4h_work_buffer_t wb, wb2;
    CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 8, 8192));
    CHECK_CUDA(e4h_work_buffer_create(&wb2, V, D, 8, 8192));

    float *d_x, *d_ref_v, *d_got_v; int32_t *d_ref_i, *d_got_i, *d_surv, *d_fb;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) 8 * D * 4));
    CHECK_CUDA(cudaMalloc(&d_ref_v, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_got_v, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_ref_i, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_got_i, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_surv,  32));
    CHECK_CUDA(cudaMalloc(&d_fb,    32));

    auto run_case = [&](const char* name, const std::vector<float>& hx, int M, int K,
                        e4h_rad_mode_t rmode, int expected_id0 = -1) {
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, d_x, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
        CHECK_CUDA(e4h_q8_nibble_forward(&qw, d_x, M, K, rmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> rv(M * K), gv(M * K);
        std::vector<int32_t> ri(M * K), gi(M * K), surv(M), fb(M);
        CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(surv.data(), d_surv, M * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, M * 4, cudaMemcpyDeviceToHost));

        int mm = compare_topk(name, M, K, rv, ri, gv, gi);
        if (expected_id0 >= 0 && gi[0] != expected_id0) mm++;
        printf("  [%s] %-38s M=%d K=%2d surv0=%5d fb0=%d mismatches=%d\n",
               mm == 0 ? "PASS" : "FAIL", name, M, K, surv[0], fb[0], mm);
        fails += mm;
    };

    {
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = (float) h_q[(size_t) 5 * D + j] * __half2float(h_s[(size_t) 5 * nb + (j >> 5)]);
        run_case("Path2 tie K=1 CS",           hx, 1, 1,  E4H_RAD_CS, 5);
        run_case("Path2 tie K=1 L1-no-rnorm",  hx, 1, 1,  E4H_RAD_L1_NO_RES_NORM, 5);
        run_case("Path2 K=10 CS",              hx, 1, 10, E4H_RAD_CS, 5);
        run_case("Path2 K=64 CS",              hx, 1, 64, E4H_RAD_CS, 5);

        e4h_bounds_audit_t aud_cs, aud_l1;
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_q8_nibble_audit_bounds(&qw, d_x, 1, E4H_RAD_CS, &aud_cs, &wb, 0));
        CHECK_CUDA(e4h_q8_nibble_audit_bounds(&qw, d_x, 1, E4H_RAD_L1_NO_RES_NORM, &aud_l1, &wb, 0));
        int mm_a = (aud_cs.violations_lower + aud_cs.violations_upper +
                    aud_l1.violations_lower + aud_l1.violations_upper) ? 1 : 0;
        printf("  [%s] Path2 live CUDA bounds audit           cs_min_u=%.3e l1_min_u=%.3e viol=%d\n",
               mm_a == 0 ? "PASS" : "FAIL", aud_cs.min_upper_slack, aud_l1.min_upper_slack, mm_a);
        fails += mm_a;
    }
    {
        std::vector<float> hx(8 * D);
        for (int m = 0; m < 8; ++m) {
            int t = (m * 701 + 11) % V;
            for (int j = 0; j < D; ++j) {
                hx[m * D + j] = (float) h_q[(size_t) t * D + j] * __half2float(h_s[(size_t) t * nb + (j >> 5)]) + rand_norm(rng) * 0.2f;
            }
        }
        run_case("Path2 batch M=8 K=1 CS",  hx, 8, 1,  E4H_RAD_CS);
        run_case("Path2 batch M=8 K=10 CS", hx, 8, 10, E4H_RAD_CS);

        // Path 2 dual-stream concurrency
        cudaStream_t s1, s2;
        CHECK_CUDA(cudaStreamCreate(&s1)); CHECK_CUDA(cudaStreamCreate(&s2));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), 2 * D * 4, cudaMemcpyHostToDevice));
        float *gv1, *gv2, *rv1, *rv2; int32_t *gi1, *gi2, *ri1, *ri2;
        CHECK_CUDA(cudaMalloc(&gv1, 4)); CHECK_CUDA(cudaMalloc(&gv2, 4));
        CHECK_CUDA(cudaMalloc(&rv1, 4)); CHECK_CUDA(cudaMalloc(&rv2, 4));
        CHECK_CUDA(cudaMalloc(&gi1, 4)); CHECK_CUDA(cudaMalloc(&gi2, 4));
        CHECK_CUDA(cudaMalloc(&ri1, 4)); CHECK_CUDA(cudaMalloc(&ri2, 4));
        CHECK_CUDA(e4h_q8_nibble_forward(&qw, d_x, 1, 1, E4H_RAD_CS, 1, gv1, gi1, nullptr, nullptr, &wb, s1));
        CHECK_CUDA(e4h_q8_nibble_forward(&qw, d_x + D, 1, 1, E4H_RAD_L1_NO_RES_NORM, 1, gv2, gi2, nullptr, nullptr, &wb2, s2));
        CHECK_CUDA(cudaStreamSynchronize(s1)); CHECK_CUDA(cudaStreamSynchronize(s2));
        CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, d_x, V, D, 1, 1, rv1, ri1, &wb, 0));
        CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, d_x + D, V, D, 1, 1, rv2, ri2, &wb2, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        float hgv1, hgv2, hrv1, hrv2; int32_t hgi1, hgi2, hri1, hri2;
        CHECK_CUDA(cudaMemcpy(&hgv1, gv1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hgv2, gv2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hrv1, rv1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hrv2, rv2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hgi1, gi1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hgi2, gi2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&hri1, ri1, 4, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(&hri2, ri2, 4, cudaMemcpyDeviceToHost));
        int mm_s = (hgi1 != hri1 || !float_bits_eq(hgv1, hrv1) || hgi2 != hri2 || !float_bits_eq(hgv2, hrv2)) ? 1 : 0;
        printf("  [%s] Path2 dual-stream concurrency          mismatches=%d\n", mm_s == 0 ? "PASS" : "FAIL", mm_s);
        fails += mm_s;
        cudaFree(gv1); cudaFree(gv2); cudaFree(rv1); cudaFree(rv2);
        cudaFree(gi1); cudaFree(gi2); cudaFree(ri1); cudaFree(ri2);
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }
    {
        std::vector<float> hx(D, 0.0f);
        run_case("Path2 Gate1 x=0 all-tie", hx, 1, 1, E4H_RAD_CS, 0);
        hx[33] = NAN;
        run_case("Path2 Gate2 NaN x",       hx, 1, 1, E4H_RAD_CS);
    }
    {
        std::vector<__half> h_s_bad = h_s;
        h_s_bad[7 * nb + 3] = __float2half(INFINITY);
        __half* d_sb = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sb, h_s_bad.size() * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_sb, h_s_bad.data(), h_s_bad.size() * sizeof(__half), cudaMemcpyHostToDevice));
        e4h_q8_nibble_weights_t qwb;
        CHECK_CUDA(e4h_pack_q8_nibble(d_q, d_sb, V, D, &qwb, 0));
        std::vector<float> hx(D, 0.25f);
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_sb, d_x, V, D, 1, 1, d_ref_v, d_ref_i, &wb, 0));
        CHECK_CUDA(e4h_q8_nibble_forward(&qwb, d_x, 1, 1, E4H_RAD_CS, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> rv(1), gv(1); std::vector<int32_t> ri(1), gi(1);
        CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, 4, cudaMemcpyDeviceToHost));
        int mm = compare_topk("Path2 Gate3 Inf scale", 1, 1, rv, ri, gv, gi) + (qwb.has_nonfinite == 1 ? 0 : 1);
        printf("  [%s] %-38s has_nf=%d mismatches=%d\n", mm == 0 ? "PASS" : "FAIL",
               "Path2 Gate3 nonfinite scale fallback", qwb.has_nonfinite, mm);
        fails += mm;
        e4h_free_q8_nibble(&qwb);
        cudaFree(d_sb);
    }

    e4h_free_q8_nibble(&qw);
    e4h_work_buffer_destroy(&wb); e4h_work_buffer_destroy(&wb2);
    cudaFree(d_q); cudaFree(d_s); cudaFree(d_x); cudaFree(d_ref_v); cudaFree(d_got_v);
    cudaFree(d_ref_i); cudaFree(d_got_i); cudaFree(d_surv); cudaFree(d_fb);
    return fails;
}

static int test_path3_suite() {
    printf("--- Path 3: Per-Row INT8 -> 4+4 lossless nibble-split + Peel-64 + exact_leader ---\n");
    int fails = 0;
    uint32_t rng = 13579u;

    const int V = 8197;
    const int D = 512;
    std::vector<int8_t> h_q((size_t) V * D);
    std::vector<float>  h_s(V);
    for (int i = 0; i < V; ++i) {
        h_s[i] = 0.008f + 0.002f * (float)(xorshift32(rng) & 7u);
        for (int j = 0; j < D; ++j) h_q[(size_t) i * D + j] = (int8_t)((int)(xorshift32(rng) % 255u) - 127);
    }
    for (int j = 0; j < D; ++j) h_q[(size_t) 77 * D + j] = h_q[(size_t) 3 * D + j];
    h_s[77] = h_s[3];

    std::vector<int32_t> peel_idx(64);
    for (int p = 0; p < 64; ++p) peel_idx[p] = p * 8;

    int8_t* d_q = nullptr; float* d_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * 4));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * 4, cudaMemcpyHostToDevice));

    e4h_i8_peel_weights_t pw0, pw64;
    CHECK_CUDA(e4h_pack_i8_peel(d_q, d_s, V, D, nullptr, 0, &pw0, 0));
    CHECK_CUDA(e4h_pack_i8_peel(d_q, d_s, V, D, peel_idx.data(), 64, &pw64, 0));

    e4h_work_buffer_t wb1, wb2;
    CHECK_CUDA(e4h_work_buffer_create(&wb1, V, D, 8, 8192));
    CHECK_CUDA(e4h_work_buffer_create(&wb2, V, D, 8, 8192));

    float *d_x, *d_ref_v, *d_got_v; int32_t *d_ref_i, *d_got_i, *d_surv, *d_fb;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) 8 * D * 4));
    CHECK_CUDA(cudaMalloc(&d_ref_v, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_got_v, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_ref_i, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_got_i, (size_t) 8 * 64 * 4));
    CHECK_CUDA(cudaMalloc(&d_surv,  32));
    CHECK_CUDA(cudaMalloc(&d_fb,    32));

    auto run_case = [&](const char* name, const e4h_i8_peel_weights_t* pw,
                        const std::vector<float>& hx, int M, int K, int expected_id0 = -1) {
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, d_x, V, D, M, K, d_ref_v, d_ref_i, &wb1, 0));
        CHECK_CUDA(e4h_i8_peel_forward(pw, d_x, M, K, 1, d_got_v, d_got_i, d_surv, d_fb, &wb2, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> rv(M * K), gv(M * K);
        std::vector<int32_t> ri(M * K), gi(M * K), surv(M), fb(M);
        CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(surv.data(), d_surv, M * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, M * 4, cudaMemcpyDeviceToHost));

        int mm = compare_topk(name, M, K, rv, ri, gv, gi);
        if (expected_id0 >= 0 && gi[0] != expected_id0) mm++;
        printf("  [%s] %-38s M=%d K=%2d surv0=%5d fb0=%d mismatches=%d\n",
               mm == 0 ? "PASS" : "FAIL", name, M, K, surv[0], fb[0], mm);
        fails += mm;
    };

    {
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = (float) h_q[(size_t) 3 * D + j] * 0.02f;
        for (int p : peel_idx) hx[p] = ((h_q[(size_t) 3 * D + p] >= 0) ? 1.0f : -1.0f) * 25.0f;
        run_case("Path3 Peel-0  25-sigma tie K=1",  &pw0,  hx, 1, 1,  3);
        run_case("Path3 Peel-64 25-sigma tie K=1",  &pw64, hx, 1, 1,  3);
        run_case("Path3 Peel-64 25-sigma K=10",     &pw64, hx, 1, 10, 3);
        run_case("Path3 Peel-64 25-sigma K=64",     &pw64, hx, 1, 64, 3);

        // Batch M=4 & M=8 testing batch-optimized same-contract INT8 baseline!
        std::vector<float> hx8(8 * D);
        for (int m = 0; m < 8; ++m) {
            int t = (m * 503 + 3) % V;
            for (int j = 0; j < D; ++j) hx8[m * D + j] = (float) h_q[(size_t) t * D + j] * 0.03f;
        }
        run_case("Path3 Peel-64 batch M=8 K=1",     &pw64, hx8, 8, 1);

        e4h_bounds_audit_t aud_p0, aud_p64;
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_i8_peel_audit_bounds(&pw0,  d_x, 1, &aud_p0,  &wb1, 0));
        CHECK_CUDA(e4h_i8_peel_audit_bounds(&pw64, d_x, 1, &aud_p64, &wb1, 0));
        int mm_a = (aud_p0.violations_lower + aud_p0.violations_upper +
                    aud_p64.violations_lower + aud_p64.violations_upper) ? 1 : 0;
        printf("  [%s] Path3 live CUDA bounds audit           p0_min_u=%.3e p64_min_u=%.3e viol=%d\n",
               mm_a == 0 ? "PASS" : "FAIL", aud_p0.min_upper_slack, aud_p64.min_upper_slack, mm_a);
        fails += mm_a;
    }
    {
        std::vector<float> hx(D, 0.0f);
        run_case("Path3 Gate1 x=0 all-tie", &pw64, hx, 1, 1, 0);
        hx[0] = NAN;
        run_case("Path3 Gate2 NaN in peeled ch", &pw64, hx, 1, 1);
    }
    {
        std::vector<float> h_s_bad = h_s;
        h_s_bad[0] = NAN;
        float* d_sb = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sb, h_s_bad.size() * 4));
        CHECK_CUDA(cudaMemcpy(d_sb, h_s_bad.data(), h_s_bad.size() * 4, cudaMemcpyHostToDevice));
        e4h_i8_peel_weights_t pwb;
        CHECK_CUDA(e4h_pack_i8_peel(d_q, d_sb, V, D, peel_idx.data(), 64, &pwb, 0));
        std::vector<float> hx(D, 0.3f);
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_sb, d_x, V, D, 1, 1, d_ref_v, d_ref_i, &wb1, 0));
        CHECK_CUDA(e4h_i8_peel_forward(&pwb, d_x, 1, 1, 1, d_got_v, d_got_i, d_surv, d_fb, &wb2, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> rv(1), gv(1); std::vector<int32_t> ri(1), gi(1);
        CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, 4, cudaMemcpyDeviceToHost));
        int mm = compare_topk("Path3 Gate3 NaN row-0 scale", 1, 1, rv, ri, gv, gi) + (pwb.has_nonfinite == 1 ? 0 : 1);
        printf("  [%s] %-38s has_nf=%d mismatches=%d\n", mm == 0 ? "PASS" : "FAIL",
               "Path3 Gate3 NaN row-0 scale fallback", pwb.has_nonfinite, mm);
        fails += mm;
        e4h_free_i8_peel(&pwb);
        cudaFree(d_sb);
    }

    // Dual-stream concurrency
    {
        cudaStream_t s1, s2;
        CHECK_CUDA(cudaStreamCreate(&s1));
        CHECK_CUDA(cudaStreamCreate(&s2));
        std::vector<float> hx1(D), hx2(D);
        for (int j = 0; j < D; ++j) {
            hx1[j] = (float) h_q[(size_t) 17 * D + j] * 0.05f;
            hx2[j] = (float) h_q[(size_t) 55 * D + j] * 0.05f;
        }
        float *dx1, *dx2, *gv1, *gv2, *rv1, *rv2;
        int32_t *gi1, *gi2, *ri1, *ri2;
        CHECK_CUDA(cudaMalloc(&dx1, D * 4)); CHECK_CUDA(cudaMalloc(&dx2, D * 4));
        CHECK_CUDA(cudaMalloc(&gv1, 4)); CHECK_CUDA(cudaMalloc(&gv2, 4));
        CHECK_CUDA(cudaMalloc(&rv1, 4)); CHECK_CUDA(cudaMalloc(&rv2, 4));
        CHECK_CUDA(cudaMalloc(&gi1, 4)); CHECK_CUDA(cudaMalloc(&gi2, 4));
        CHECK_CUDA(cudaMalloc(&ri1, 4)); CHECK_CUDA(cudaMalloc(&ri2, 4));
        CHECK_CUDA(cudaMemcpy(dx1, hx1.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx2, hx2.data(), D * 4, cudaMemcpyHostToDevice));

        CHECK_CUDA(e4h_i8_peel_forward(&pw64, dx1, 1, 1, 1, gv1, gi1, nullptr, nullptr, &wb1, s1));
        CHECK_CUDA(e4h_i8_peel_forward(&pw64, dx2, 1, 1, 1, gv2, gi2, nullptr, nullptr, &wb2, s2));
        CHECK_CUDA(cudaStreamSynchronize(s1));
        CHECK_CUDA(cudaStreamSynchronize(s2));

        CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx1, V, D, 1, 1, rv1, ri1, &wb1, 0));
        CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx2, V, D, 1, 1, rv2, ri2, &wb2, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        int32_t h_gi1, h_gi2, h_ri1, h_ri2;
        float h_gv1, h_gv2, h_rv1, h_rv2;
        CHECK_CUDA(cudaMemcpy(&h_gi1, gi1, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gi2, gi2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ri1, ri1, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ri2, ri2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gv1, gv1, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gv2, gv2, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_rv1, rv1, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_rv2, rv2, 4, cudaMemcpyDeviceToHost));
        int mm = (h_gi1 != h_ri1 || !float_bits_eq(h_gv1, h_rv1) ||
                  h_gi2 != h_ri2 || !float_bits_eq(h_gv2, h_rv2)) ? 1 : 0;
        printf("  [%s] %-38s mismatches=%d\n", mm == 0 ? "PASS" : "FAIL",
               "Path3 WorkBuffer 2-stream concurrency", mm);
        fails += mm;

        cudaFree(dx1); cudaFree(dx2); cudaFree(gv1); cudaFree(gv2);
        cudaFree(rv1); cudaFree(rv2); cudaFree(gi1); cudaFree(gi2);
        cudaFree(ri1); cudaFree(ri2);
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }

    e4h_free_i8_peel(&pw0); e4h_free_i8_peel(&pw64);
    e4h_work_buffer_destroy(&wb1); e4h_work_buffer_destroy(&wb2);
    cudaFree(d_q); cudaFree(d_s); cudaFree(d_x); cudaFree(d_ref_v); cudaFree(d_got_v);
    cudaFree(d_ref_i); cudaFree(d_got_i); cudaFree(d_surv); cudaFree(d_fb);
    return fails;
}

static int test_adversarial_regressions() {
    printf("--- Adversarial Regression Suite (A1 Peel Cancellation, A2 Extreme Finite, A4 Signed-Zero/Dup-Peel) ---\n");
    int fails = 0;

    for (int peel_k : {32, 64}) {
        const int D = (peel_k == 32) ? 64 : 96;
        const int V = 2;
        std::vector<int32_t> pidx = {0, 1, 2};
        for (int c = 32; (int)pidx.size() < peel_k; ++c) pidx.push_back(c);

        std::vector<int8_t> hq((size_t) V * D, 0);
        hq[1 * D + 2] = 1;
        std::vector<float> hs = {1.0f, 0.5f};
        std::vector<float> hx(D, 0.0f);
        hx[2]  = 127.0f * ldexpf(1.0f, -20);
        hx[32] = 4064.0f;

        int8_t* dq; float *ds, *dx, *rv, *gv; int32_t *ri, *gi, *sv, *fb;
        CHECK_CUDA(cudaMalloc(&dq, hq.size())); CHECK_CUDA(cudaMalloc(&ds, 8));
        CHECK_CUDA(cudaMalloc(&dx, D * 4)); CHECK_CUDA(cudaMalloc(&rv, 4)); CHECK_CUDA(cudaMalloc(&gv, 4));
        CHECK_CUDA(cudaMalloc(&ri, 4)); CHECK_CUDA(cudaMalloc(&gi, 4));
        CHECK_CUDA(cudaMalloc(&sv, 4)); CHECK_CUDA(cudaMalloc(&fb, 4));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, hs.data(), 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), D * 4, cudaMemcpyHostToDevice));

        e4h_i8_peel_weights_t pw;
        CHECK_CUDA(e4h_pack_i8_peel(dq, ds, V, D, pidx.data(), peel_k, &pw, 0));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, 2));
        CHECK_CUDA(e4h_i8_exact_baseline(dq, ds, dx, V, D, 1, 1, rv, ri, &wb, 0));
        CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, 1, 1, 1, gv, gi, sv, fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        float h_rv, h_gv; int32_t h_ri, h_gi, h_sv, h_fb;
        CHECK_CUDA(cudaMemcpy(&h_rv, rv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gv, gv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ri, ri, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gi, gi, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_sv, sv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_fb, fb, 4, cudaMemcpyDeviceToHost));
        int mm = (h_ri != 1 || h_gi != 1 || !float_bits_eq(h_rv, h_gv)) ? 1 : 0;
        printf("  [%s] A1 Peel-%d FP32 cancellation (D=%d)    ref=%d got=%d surv=%d fb=%d mm=%d\n",
               mm == 0 ? "PASS" : "FAIL", peel_k, D, h_ri, h_gi, h_sv, h_fb, mm);
        fails += mm;

        e4h_free_i8_peel(&pw); e4h_work_buffer_destroy(&wb);
        cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(rv); cudaFree(gv);
        cudaFree(ri); cudaFree(gi); cudaFree(sv); cudaFree(fb);
    }

    // A2-P1: Finite extreme BF16 FP32-x unscaled bsum overflow guard
    {
        const int V = 2, D = 32;
        std::vector<__nv_bfloat16> hw(V * D, __float2bfloat16(0.0f));
        hw[0] = __float2bfloat16(-7.0f / 16.0f);
        hw[1] = __float2bfloat16( 7.0f / 16.0f);
        hw[2] = __float2bfloat16( 7.0f / 16.0f);
        std::vector<float> hx(D, 0.0f);
        hx[0] = hx[1] = hx[2] = ldexpf(1.0f, 126);

        __nv_bfloat16* dw; float *dx, *rv, *gv; int32_t *ri, *gi, *sv, *fb;
        CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2)); CHECK_CUDA(cudaMalloc(&dx, D * 4));
        CHECK_CUDA(cudaMalloc(&rv, 4)); CHECK_CUDA(cudaMalloc(&gv, 4));
        CHECK_CUDA(cudaMalloc(&ri, 4)); CHECK_CUDA(cudaMalloc(&gi, 4));
        CHECK_CUDA(cudaMalloc(&sv, 4)); CHECK_CUDA(cudaMalloc(&fb, 4));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), D * 4, cudaMemcpyHostToDevice));

        e4h_bf16_q4_weights_t qw;
        CHECK_CUDA(e4h_pack_bf16_q4(dw, V, D, &qw, 0));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, 2));
        CHECK_CUDA(e4h_bf16_exact_baseline(dw, dx, V, D, 1, 1, rv, ri, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, 1, 1, E4H_Q4_FP32, 1, gv, gi, sv, fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        float h_rv, h_gv; int32_t h_ri, h_gi, h_fb;
        CHECK_CUDA(cudaMemcpy(&h_rv, rv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gv, gv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ri, ri, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gi, gi, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_fb, fb, 4, cudaMemcpyDeviceToHost));
        int mm = (h_ri != h_gi || !float_bits_eq(h_rv, h_gv) || h_fb != 1) ? 1 : 0;
        printf("  [%s] A2 Path1 finite x=2^126 fallback      ref=%d got=%d fb=%d mm=%d\n",
               mm == 0 ? "PASS" : "FAIL", h_ri, h_gi, h_fb, mm);
        fails += mm;
        e4h_free_bf16_q4(&qw); e4h_work_buffer_destroy(&wb);
        cudaFree(dw); cudaFree(dx); cudaFree(rv); cudaFree(gv); cudaFree(ri); cudaFree(gi); cudaFree(sv); cudaFree(fb);
    }

    // A2-P2: Finite extreme Q8 x=2^123 unscaled reference +Inf guard
    {
        const int V = 2, D = 32;
        std::vector<int8_t> hq(V * D, 0);
        hq[0 * D + 0] = 64;
        hq[1 * D + 0] = 1;
        std::vector<__half> hs = {__float2half(ldexpf(1.0f, -12)), __float2half(0.25f)};
        std::vector<float> hx(D, 0.0f);
        hx[0] = ldexpf(1.0f, 123);

        int8_t* dq; __half* ds; float *dx, *rv, *gv; int32_t *ri, *gi, *sv, *fb;
        CHECK_CUDA(cudaMalloc(&dq, hq.size())); CHECK_CUDA(cudaMalloc(&ds, hs.size() * 2));
        CHECK_CUDA(cudaMalloc(&dx, D * 4)); CHECK_CUDA(cudaMalloc(&rv, 4)); CHECK_CUDA(cudaMalloc(&gv, 4));
        CHECK_CUDA(cudaMalloc(&ri, 4)); CHECK_CUDA(cudaMalloc(&gi, 4));
        CHECK_CUDA(cudaMalloc(&sv, 4)); CHECK_CUDA(cudaMalloc(&fb, 4));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), D * 4, cudaMemcpyHostToDevice));

        e4h_q8_nibble_weights_t qw;
        CHECK_CUDA(e4h_pack_q8_nibble(dq, ds, V, D, &qw, 0));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, 2));
        CHECK_CUDA(e4h_q8_exact_baseline(dq, ds, dx, V, D, 1, 1, rv, ri, &wb, 0));
        CHECK_CUDA(e4h_q8_nibble_forward(&qw, dx, 1, 1, E4H_RAD_CS, 1, gv, gi, sv, fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        float h_rv, h_gv; int32_t h_ri, h_gi, h_fb;
        CHECK_CUDA(cudaMemcpy(&h_rv, rv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gv, gv, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ri, ri, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gi, gi, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_fb, fb, 4, cudaMemcpyDeviceToHost));
        int mm = (h_ri != h_gi || !float_bits_eq(h_rv, h_gv) || h_fb != 1) ? 1 : 0;
        printf("  [%s] A2 Path2 finite x=2^123 fallback      ref=%d got=%d fb=%d mm=%d\n",
               mm == 0 ? "PASS" : "FAIL", h_ri, h_gi, h_fb, mm);
        fails += mm;
        e4h_free_q8_nibble(&qw); e4h_work_buffer_destroy(&wb);
        cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(rv); cudaFree(gv); cudaFree(ri); cudaFree(gi); cudaFree(sv); cudaFree(fb);
    }

    // A4: Signed-zero tie + duplicate peel-index rejection
    {
        const int V = 2, D = 32;
        std::vector<int8_t> hq(V * D, 0);
        std::vector<float> hs = {-1.0f, 1.0f};
        std::vector<float> hx(D, 0.0f);
        int8_t* dq; float *ds, *dx, *rv, *gv; int32_t *ri, *gi, *sv, *fb;
        CHECK_CUDA(cudaMalloc(&dq, hq.size())); CHECK_CUDA(cudaMalloc(&ds, 8));
        CHECK_CUDA(cudaMalloc(&dx, D * 4)); CHECK_CUDA(cudaMalloc(&rv, 4)); CHECK_CUDA(cudaMalloc(&gv, 4));
        CHECK_CUDA(cudaMalloc(&ri, 4)); CHECK_CUDA(cudaMalloc(&gi, 4));
        CHECK_CUDA(cudaMalloc(&sv, 4)); CHECK_CUDA(cudaMalloc(&fb, 4));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, hs.data(), 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), D * 4, cudaMemcpyHostToDevice));

        std::vector<int32_t> dup_idx(32);
        dup_idx[0] = 0; dup_idx[1] = 0;
        for (int i = 2; i < 32; ++i) dup_idx[i] = i - 1;
        e4h_i8_peel_weights_t pw_dup;
        cudaError_t dup_err = e4h_pack_i8_peel(dq, ds, V, D, dup_idx.data(), 32, &pw_dup, 0);
        int mm_dup = (dup_err == cudaErrorInvalidValue) ? 0 : 1;
        printf("  [%s] A4 Duplicate peel-index rejection     err=%d mm=%d\n",
               mm_dup == 0 ? "PASS" : "FAIL", (int)dup_err, mm_dup);
        fails += mm_dup;

        e4h_i8_peel_weights_t pw;
        CHECK_CUDA(e4h_pack_i8_peel(dq, ds, V, D, nullptr, 0, &pw, 0));
        e4h_work_buffer_t wb;
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, 2));
        CHECK_CUDA(e4h_i8_exact_baseline(dq, ds, dx, V, D, 1, 1, rv, ri, &wb, 0));
        CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, 1, 1, 1, gv, gi, sv, fb, &wb, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        int32_t h_ri, h_gi;
        CHECK_CUDA(cudaMemcpy(&h_ri, ri, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_gi, gi, 4, cudaMemcpyDeviceToHost));
        int mm_sz = (h_ri == 0 && h_gi == 0) ? 0 : 1;
        printf("  [%s] A4 Signed-zero (-0 vs +0) tie->id 0   ref=%d got=%d mm=%d\n",
               mm_sz == 0 ? "PASS" : "FAIL", h_ri, h_gi, mm_sz);
        fails += mm_sz;

        e4h_free_i8_peel(&pw); e4h_work_buffer_destroy(&wb);
        cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(rv); cudaFree(gv); cudaFree(ri); cudaFree(gi); cudaFree(sv); cudaFree(fb);
    }

    return fails;
}

// Reproduce V=2 exactly; also audit every ordered placement of +1 and -1
// against every -e_j in one matrix. Check scale sign, not just containment:
// broadcasting lane 0's XOR winner is consistent but not first-index ggml.
static int test_q4_signed_ties() {
    constexpr int D = 32;
    int fails = 0;
    for (int V : {2, D * (D - 1)}) {
        const int nq = V == 2 ? 1 : D;
        std::vector<__nv_bfloat16> hw(V * D, __float2bfloat16(0.f));
        std::vector<float> hx(nq * D, 0.f), expected(V);
        if (V == 2) {
            hw[0] = __float2bfloat16(1.f);
            hw[1] = __float2bfloat16(-1.f);
            hw[D+1] = __float2bfloat16(-0.5f);
            expected[0] = -0.125f; expected[1] = 0.0625f;
            hx[1] = -1.f;
        } else {
            int r = 0;
            for (int i = 0; i < D; ++i) {
                hx[i*D+i] = -1.f;
                for (int j = 0; j < D; ++j) if (i != j) {
                    hw[r*D+i] = __float2bfloat16(1.f);
                    hw[r*D+j] = __float2bfloat16(-1.f);
                    expected[r++] = i < j ? -0.125f : 0.125f;
                }
            }
        }
        __nv_bfloat16* dw = nullptr;
        float *dx = nullptr, *dv = nullptr;
        int32_t *di = nullptr, *df = nullptr;
        CHECK_CUDA(cudaMalloc(&dw, hw.size()*sizeof(*dw)));
        CHECK_CUDA(cudaMalloc(&dx, hx.size()*sizeof(*dx)));
        CHECK_CUDA(cudaMalloc(&dv, sizeof(*dv)));
        CHECK_CUDA(cudaMalloc(&di, sizeof(*di)));
        CHECK_CUDA(cudaMalloc(&df, sizeof(*df)));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size()*sizeof(*dw), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size()*sizeof(*dx), cudaMemcpyHostToDevice));
        e4h_work_buffer_t wb{};
        CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 1, V));
        for (auto enc : {E4H_ENC_GGML_Q4_0, E4H_ENC_ABSMAX_DIV7}) {
            e4h_bf16_q4_weights_t w{};
            CHECK_CUDA(e4h_pack_bf16_q4_ex(dw, V, D, enc, &w, 0));
            int bad_scale = 0;
            if (enc == E4H_ENC_GGML_Q4_0) {
                std::vector<__half> scales(V);
                CHECK_CUDA(cudaMemcpy(scales.data(), w.d_q4_scales, V*sizeof(__half), cudaMemcpyDeviceToHost));
                for (int r = 0; r < V; ++r) bad_scale += __half2float(scales[r]) != expected[r];
            }
            for (auto mode : {E4H_Q4_FP32, E4H_Q4_DP4A}) {
                e4h_bounds_audit_t a{};
                CHECK_CUDA(e4h_bf16_q4_audit_bounds(&w, dx, nq, mode, &a, &wb, 0));
                int bad = w.has_nonfinite || bad_scale || a.total_rows_checked != V*nq ||
                          a.fallback_queries || a.violations_lower || a.violations_upper;
                int32_t id = -1, fb = -1;
                float val = 0.f;
                if (V == 2) {
                    CHECK_CUDA(e4h_bf16_q4_forward(&w, dx, 1, 1, mode, 1, dv, di, nullptr, df, &wb, 0));
                    CHECK_CUDA(cudaMemcpy(&id, di, sizeof(id), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(&val, dv, sizeof(val), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(&fb, df, sizeof(fb), cudaMemcpyDeviceToHost));
                    bad |= id != 0 || val != 1.f || fb != 0;
                }
                printf("[%s] signed-tie V=%d enc=%d mode=%d rows=%lld bad_scale=%d lower=%lld upper=%lld",
                       bad ? "FAIL" : "PASS", V, int(enc), int(mode), (long long)a.total_rows_checked,
                       bad_scale, (long long)a.violations_lower, (long long)a.violations_upper);
                if (V == 2) printf(" id=%d score=%g fallback=%d", id, val, fb);
                printf("\n");
                fails += bad;
            }
            e4h_free_bf16_q4(&w);
        }
        e4h_work_buffer_destroy(&wb);
        CHECK_CUDA(cudaFree(df)); CHECK_CUDA(cudaFree(di)); CHECK_CUDA(cudaFree(dv));
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw));
    }
    return fails;
}

int main(int argc, char** argv) {
    if (argc > 1 && (argc != 2 || strcmp(argv[1], "--q4-ties") != 0)) return 2;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("exact_4bit_test on %s (sm_%d%d) | flags: %s\n",
           prop.name, prop.major, prop.minor, e4h_build_flags());
    int fails = 0;
    fails += test_q4_signed_ties();
    if (argc == 2) return fails == 0 ? 0 : 1;
    fails += test_filter_and_boundary_stress();
    fails += test_path1_suite();
    fails += test_path2_suite();
    fails += test_path3_suite();
    fails += test_adversarial_regressions();
    printf("============================================================\n");
    printf("TOTAL FAILURES: %d\n", fails);
    return fails == 0 ? 0 : 1;
}

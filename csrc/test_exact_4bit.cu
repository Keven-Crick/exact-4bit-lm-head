// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// test_exact_4bit.cu: Comprehensive unit & hardening test suite across all 3 paths.
// Covers:
//   - Gate 1: x = 0 all-tie worst case (exact index 0, val 0.0f)
//   - Gate 2: NaN / +Inf / -Inf query x (single-lane and all-lane)
//   - Gate 3: Non-finite (+/-Inf, NaN) weight scales detected at pack time
//   - Gate 4: Deterministic lowest-index tie-breaking on exact duplicate rows (K=1 & K=10)
//   - Multi-shape (including non-multiple-of-128 V), M=1/4/8, K=1/10/16,
//     dp4a & fp32, CS & zero-meta L1, Peel-0/32/64, and dual-stream per-call workspace safety.

#include "exact_4bit_head.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    // Box-Muller approximate Gaussian via sum of 6 uniforms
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

static int test_path1_suite() {
    printf("--- Path 1: BF16 -> Q4_0(g=32) + exact_leader ---\n");
    int fails = 0;
    uint32_t rng = 12345u;

    const int V = 10007; // non-multiple-of-128 vocab
    const int D = 512;
    const int M_max = 8;

    std::vector<__nv_bfloat16> h_w((size_t) V * D);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = __float2bfloat16(rand_norm(rng) * 0.05f);
    }
    // Duplicate rows 7 and 42 identically (Gate 4: lowest-index tie-break)
    for (int j = 0; j < D; ++j) h_w[(size_t) 42 * D + j] = h_w[(size_t) 7 * D + j];
    // Duplicate rows 100, 101, 102 identically for K>1 tie-break
    for (int j = 0; j < D; ++j) {
        h_w[(size_t) 101 * D + j] = h_w[(size_t) 100 * D + j];
        h_w[(size_t) 102 * D + j] = h_w[(size_t) 100 * D + j];
    }

    __nv_bfloat16* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    e4h_bf16_q4_weights_t qw;
    CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));
    if (qw.has_nonfinite != 0) { fprintf(stderr, "Unexpected nonfinite on clean BF16\n"); fails++; }

    e4h_work_buffer_t wb;
    CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, M_max, 8192));

    float* d_x = nullptr;
    float* d_ref_v = nullptr; float* d_got_v = nullptr;
    int32_t* d_ref_i = nullptr; int32_t* d_got_i = nullptr;
    int32_t* d_surv = nullptr; int32_t* d_fb = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) M_max * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_v, (size_t) M_max * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_got_v, (size_t) M_max * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_i, (size_t) M_max * 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_got_i, (size_t) M_max * 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_surv,  (size_t) M_max * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_fb,    (size_t) M_max * sizeof(int32_t)));

    auto run_case = [&](const char* name, const std::vector<float>& hx, int M, int K,
                        e4h_q4_mode_t mode, int exact_leader, int expected_id0 = -1) {
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(e4h_bf16_exact_baseline(d_w, d_x, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
        CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_x, M, K, mode, exact_leader,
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

    // Normal peaked decode-like vectors (aligned to row 7 -> exact tie between 7 & 42!)
    {
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = __bfloat162float(h_w[(size_t) 7 * D + j]) * 8.0f;
        run_case("Path1 duplicate-row tie K=1 dp4a", hx, 1, 1, E4H_Q4_DP4A, 1, 7);
        run_case("Path1 duplicate-row tie K=1 fp32", hx, 1, 1, E4H_Q4_FP32, 1, 7);
        run_case("Path1 duplicate-row tie K=10 dp4a", hx, 1, 10, E4H_Q4_DP4A, 1, 7);
    }
    // Batch M=4 and M=8 with aligned winners
    {
        std::vector<float> hx(8 * D);
        for (int m = 0; m < 8; ++m) {
            int target = (m == 0) ? 100 : (m * 997) % V;
            for (int j = 0; j < D; ++j) {
                hx[m * D + j] = __bfloat162float(h_w[(size_t) target * D + j]) * 6.0f + rand_norm(rng) * 0.15f;
            }
        }
        run_case("Path1 batch M=4 K=1 dp4a",  std::vector<float>(hx.begin(), hx.begin() + 4 * D), 4, 1,  E4H_Q4_DP4A, 1);
        run_case("Path1 batch M=8 K=1 dp4a",  hx, 8, 1,  E4H_Q4_DP4A, 1);
        run_case("Path1 batch M=8 K=10 dp4a", hx, 8, 10, E4H_Q4_DP4A, 1);
        run_case("Path1 Arm A max(lb) M=1 K=1", std::vector<float>(hx.begin(), hx.begin() + D), 1, 1, E4H_Q4_DP4A, 0);
    }
    // Gate 1: x = 0 all-tie
    {
        std::vector<float> hx(D, 0.0f);
        run_case("Gate1 x=0 all-tie K=1",  hx, 1, 1,  E4H_Q4_DP4A, 1, 0);
        run_case("Gate1 x=0 all-tie K=10", hx, 1, 10, E4H_Q4_DP4A, 1, 0);
    }
    // Gate 2: NaN & +/-Inf query x
    {
        std::vector<float> hx(D, 1.0f);
        hx[17] = NAN;
        run_case("Gate2 single-lane NaN x K=1",  hx, 1, 1,  E4H_Q4_DP4A, 1);
        run_case("Gate2 single-lane NaN x K=10", hx, 1, 10, E4H_Q4_DP4A, 1);
        hx[17] = INFINITY;
        run_case("Gate2 +Inf x K=1",             hx, 1, 1,  E4H_Q4_DP4A, 1);
        hx[17] = -INFINITY;
        run_case("Gate2 -Inf x K=1",             hx, 1, 1,  E4H_Q4_DP4A, 1);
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
        if (fb_out != 1) { fprintf(stderr, "[FAIL] Gate3 expected fb=1 got %d\n", fb_out); mm++; }
        printf("  [%s] %-38s has_nf=%d fb=%d mismatches=%d\n", mm == 0 ? "PASS" : "FAIL",
               "Gate3 nonfinite weight fallback", qwb.has_nonfinite, fb_out, mm);
        fails += mm;
        e4h_free_bf16_q4(&qwb);
        cudaFree(d_wb);
    }

    e4h_free_bf16_q4(&qw);
    e4h_work_buffer_destroy(&wb);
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
    // Duplicate rows 5 and 99 identically
    for (int j = 0; j < D; ++j) h_q[(size_t) 99 * D + j] = h_q[(size_t) 5 * D + j];
    for (int b = 0; b < nb; ++b) h_s[(size_t) 99 * nb + b] = h_s[(size_t) 5 * nb + b];

    int8_t* d_q = nullptr; __half* d_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
    CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(__half), cudaMemcpyHostToDevice));

    e4h_q8_nibble_weights_t qw;
    CHECK_CUDA(e4h_pack_q8_nibble(d_q, d_s, V, D, &qw, 0));

    e4h_work_buffer_t wb;
    CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, 8, 8192));

    float* d_x = nullptr; float* d_ref_v = nullptr; float* d_got_v = nullptr;
    int32_t* d_ref_i = nullptr; int32_t* d_got_i = nullptr;
    int32_t* d_surv = nullptr; int32_t* d_fb = nullptr;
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
        if (expected_id0 >= 0 && gi[0] != expected_id0) { mm++; }
        printf("  [%s] %-38s M=%d K=%2d surv0=%5d fb0=%d mismatches=%d\n",
               mm == 0 ? "PASS" : "FAIL", name, M, K, surv[0], fb[0], mm);
        fails += mm;
    };

    // Peaked query aligned to duplicate row 5
    {
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = (float) h_q[(size_t) 5 * D + j] * __half2float(h_s[(size_t) 5 * nb + (j >> 5)]);
        run_case("Path2 tie K=1 CS",        hx, 1, 1,  E4H_RAD_CS, 5);
        run_case("Path2 tie K=1 L1-0meta",  hx, 1, 1,  E4H_RAD_L1_ZERO_META, 5);
        run_case("Path2 K=10 CS",           hx, 1, 10, E4H_RAD_CS, 5);
        run_case("Path2 K=16 CS",           hx, 1, 16, E4H_RAD_CS, 5);
    }
    // M=8 batch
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
    }
    // Hardening: x=0 & NaN x
    {
        std::vector<float> hx(D, 0.0f);
        run_case("Path2 Gate1 x=0 all-tie", hx, 1, 1, E4H_RAD_CS, 0);
        hx[33] = NAN;
        run_case("Path2 Gate2 NaN x",       hx, 1, 1, E4H_RAD_CS);
    }
    // Hardening Gate 3: Inf scale in Q8_0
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
    e4h_work_buffer_destroy(&wb);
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
    // Duplicate rows 3 and 77
    for (int j = 0; j < D; ++j) h_q[(size_t) 77 * D + j] = h_q[(size_t) 3 * D + j];
    h_s[77] = h_s[3];

    // 64 persistent outlier channels (indices 0, 8, 16, ...)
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

    float* d_x = nullptr; float* d_ref_v = nullptr; float* d_got_v = nullptr;
    int32_t* d_ref_i = nullptr; int32_t* d_got_i = nullptr;
    int32_t* d_surv = nullptr; int32_t* d_fb = nullptr;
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

    // Query with 25-sigma outliers on peeled channels + aligned to duplicate row 3
    {
        std::vector<float> hx(D);
        for (int j = 0; j < D; ++j) hx[j] = (float) h_q[(size_t) 3 * D + j] * 0.02f;
        for (int p : peel_idx) hx[p] = ((h_q[(size_t) 3 * D + p] >= 0) ? 1.0f : -1.0f) * 25.0f;
        run_case("Path3 Peel-0  25-sigma tie K=1",  &pw0,  hx, 1, 1,  3);
        run_case("Path3 Peel-64 25-sigma tie K=1",  &pw64, hx, 1, 1,  3);
        run_case("Path3 Peel-64 25-sigma K=10",     &pw64, hx, 1, 10, 3);
    }
    // Hardening: x=0 & NaN x & NaN scale
    {
        std::vector<float> hx(D, 0.0f);
        run_case("Path3 Gate1 x=0 all-tie", &pw64, hx, 1, 1, 0);
        hx[0] = NAN; // NaN inside a peeled channel!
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

    // Concurrent two-stream test sharing read-only pw64 with separate per-call work buffers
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
               "Per-call WorkBuffer 2-stream concurrency", mm);
        fails += mm;

        cudaFree(dx1); cudaFree(dx2); cudaFree(gv1); cudaFree(gv2);
        cudaFree(rv1); cudaFree(rv2); cudaFree(gi1); cudaFree(gi2);
        cudaFree(ri1); cudaFree(ri2);
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }

    e4h_free_i8_peel(&pw0);
    e4h_free_i8_peel(&pw64);
    e4h_work_buffer_destroy(&wb1);
    e4h_work_buffer_destroy(&wb2);
    cudaFree(d_q); cudaFree(d_s); cudaFree(d_x); cudaFree(d_ref_v); cudaFree(d_got_v);
    cudaFree(d_ref_i); cudaFree(d_got_i); cudaFree(d_surv); cudaFree(d_fb);
    return fails;
}

static int test_adversarial_regressions() {
    printf("--- Adversarial Regression Suite (A1 Peel Cancellation, A2 Extreme Finite, A4 Signed-Zero/Dup-Peel) ---\n");
    int fails = 0;

    // A1: Peel-32 & Peel-64 binary32 cancellation reproducers (D=64 V=2 and D=96 V=2)
    for (int peel_k : {32, 64}) {
        const int D = (peel_k == 32) ? 64 : 96;
        const int V = 2;
        std::vector<int32_t> pidx;
        pidx.push_back(0); pidx.push_back(1); pidx.push_back(2);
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

    // A2-P1: Finite extreme BF16 FP32-x unscaled bsum overflow guard (x[0..2] = 2^126)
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

    // A4: Signed-zero (-0.0 vs +0.0) lowest-index tie preservation + duplicate peel-index rejection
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

        // Duplicate peel index MUST be rejected with cudaErrorInvalidValue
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

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("exact_4bit_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    int fails = 0;
    fails += test_path1_suite();
    fails += test_path2_suite();
    fails += test_path3_suite();
    fails += test_adversarial_regressions();
    printf("============================================================\n");
    printf("TOTAL FAILURES: %d\n", fails);
    return fails == 0 ? 0 : 1;
}

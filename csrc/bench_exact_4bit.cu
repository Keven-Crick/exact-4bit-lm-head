// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// bench_exact_4bit.cu: Interleaved AB/BA CUDA-event benchmark harness with
// bit-exact verification across all real decode hidden states and sanitized JSON output.

#include "exact_4bit_head.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: code %d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while (0)

__global__ void k_flush_l2(uint4* buf, size_t n_vec) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    uint4 z = make_uint4(0, 0, 0, 0);
    for (size_t i = idx; i < n_vec; i += stride) {
        buf[i] = z;
    }
}

static bool load_hidden_states(const std::string& path, int32_t D, std::vector<float>& out, int32_t& N) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open hidden file: %s\n", path.c_str()); return false; }
    f.seekg(0, std::ios::end);
    size_t sz = (size_t) f.tellg();
    f.seekg(0, std::ios::beg);

    size_t data_off = 0;
    if (sz >= 10) {
        unsigned char magic[6];
        f.read((char*)magic, 6);
        if (memcmp(magic, "\x93NUMPY", 6) == 0) {
            unsigned char ver[2];
            f.read((char*)ver, 2);
            uint32_t hlen = 0;
            if (ver[0] == 1) {
                uint16_t h16 = 0;
                f.read((char*)&h16, 2);
                hlen = h16;
                data_off = 10 + hlen;
            } else {
                f.read((char*)&hlen, 4);
                data_off = 12 + hlen;
            }
        }
    }
    f.seekg((std::streamoff) data_off, std::ios::beg);
    size_t nfloats = (sz - data_off) / sizeof(float);
    N = (int32_t)(nfloats / (size_t) D);
    out.resize((size_t) N * D);
    f.read((char*)out.data(), (std::streamsize)(out.size() * sizeof(float)));
    return (bool)f;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double pos = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t) std::floor(pos);
    size_t hi = (size_t) std::ceil(pos);
    double frac = pos - (double)lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static bool float_bits_eq(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

// Quantize BF16 [V, D] on CPU to Q8_0(g=32)
static void quantize_bf16_to_q8_0(const std::vector<__nv_bfloat16>& w_bf16, int32_t V, int32_t D,
                                  std::vector<int8_t>& out_q, std::vector<__half>& out_s) {
    const int nb = D / 32;
    out_q.resize((size_t) V * D);
    out_s.resize((size_t) V * nb);
    for (int i = 0; i < V; ++i) {
        const __nv_bfloat16* wr = w_bf16.data() + (size_t) i * D;
        int8_t* qr = out_q.data() + (size_t) i * D;
        __half* sr = out_s.data() + (size_t) i * nb;
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            float vals[32];
            for (int t = 0; t < 32; ++t) {
                vals[t] = __bfloat162float(wr[b * 32 + t]);
                float av = fabsf(vals[t]);
                if (av > amax) amax = av;
            }
            __half dh = __float2half_rn(amax / 127.0f);
            float df = __half2float(dh);
            sr[b] = dh;
            for (int t = 0; t < 32; ++t) {
                int q = (df > 0.0f) ? (int) lrintf(vals[t] / df) : 0;
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qr[b * 32 + t] = (int8_t) q;
            }
        }
    }
}

// Quantize BF16 [V, D] on CPU to Per-Row INT8
static void quantize_bf16_to_i8_row(const std::vector<__nv_bfloat16>& w_bf16, int32_t V, int32_t D,
                                    std::vector<int8_t>& out_q, std::vector<float>& out_s) {
    out_q.resize((size_t) V * D);
    out_s.resize(V);
    for (int i = 0; i < V; ++i) {
        const __nv_bfloat16* wr = w_bf16.data() + (size_t) i * D;
        int8_t* qr = out_q.data() + (size_t) i * D;
        float amax = 0.0f;
        for (int j = 0; j < D; ++j) {
            float av = fabsf(__bfloat162float(wr[j]));
            if (av > amax) amax = av;
        }
        float sc = amax / 127.0f;
        out_s[i] = sc;
        for (int j = 0; j < D; ++j) {
            int q = (sc > 0.0f) ? (int) lrintf(__bfloat162float(wr[j]) / sc) : 0;
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qr[j] = (int8_t) q;
        }
    }
}

// Held-out zero-leakage persistent outlier-channel selection on calibration split [0, n_calib)
static std::vector<int32_t> select_peel_channels(const std::vector<float>& H, int32_t n_calib,
                                                 int32_t D, int32_t peel_k) {
    std::vector<std::pair<double, int32_t>> energy(D);
    for (int j = 0; j < D; ++j) {
        double s2 = 0.0;
        for (int t = 0; t < n_calib; ++t) {
            double v = (double) H[(size_t) t * D + j];
            s2 += v * v;
        }
        energy[j] = {s2, j};
    }
    std::sort(energy.begin(), energy.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int32_t> idx(peel_k);
    for (int p = 0; p < peel_k; ++p) idx[p] = energy[p].second;
    std::sort(idx.begin(), idx.end());
    return idx;
}

int main(int argc, char** argv) {
    std::string path_mode   = "bf16";      // bf16 | q8 | i8
    std::string w_path      = "";
    std::string w_fmt       = "bf16";      // bf16 | head_i8
    std::string h_path      = "";
    std::string model_label = "unknown";
    std::string out_json    = "";
    int32_t V = 0, D = 0, V_slice = 0;
    int32_t M = 1, K = 1;
    int32_t peel_k = 0;
    int32_t pairs = 24, warmup = 5;
    int32_t flush_l2_mb = 0;
    int32_t device = 0;
    int32_t use_fp32_q4 = 0;
    int32_t use_zero_meta_l1 = 0;
    int32_t compare_cublas = 1;
    int32_t max_cand = 16384;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(""); };
        auto next_i = [&]() { return std::atoi(next_s().c_str()); };
        if      (a == "--help" || a == "-h") {
            printf("Usage: exact_4bit_bench --path bf16|q8|i8 --weights FILE --hidden FILE --V V --D D [options]\n"
                   "  --weights-format bf16|head_i8   --model LABEL   --slice-v N   --M N   --K N\n"
                   "  --peel-k 0|32|64   --pairs N   --warmup N   --flush-l2-mb N   --max-cand N\n"
                   "  --q4-fp32   --q8-l1   --no-cublas   --device ID   --out-json FILE\n");
            return 0;
        }
        else if (a == "--path")           path_mode = next_s();
        else if (a == "--weights")        w_path = next_s();
        else if (a == "--weights-format") w_fmt = next_s();
        else if (a == "--hidden")         h_path = next_s();
        else if (a == "--model")          model_label = next_s();
        else if (a == "--out-json")       out_json = next_s();
        else if (a == "--V")              V = next_i();
        else if (a == "--D")              D = next_i();
        else if (a == "--slice-v")        V_slice = next_i();
        else if (a == "--M")              M = next_i();
        else if (a == "--K")              K = next_i();
        else if (a == "--peel-k")         peel_k = next_i();
        else if (a == "--pairs")          pairs = next_i();
        else if (a == "--warmup")         warmup = next_i();
        else if (a == "--flush-l2-mb")    flush_l2_mb = next_i();
        else if (a == "--device")         device = next_i();
        else if (a == "--q4-fp32")        use_fp32_q4 = 1;
        else if (a == "--q8-l1")          use_zero_meta_l1 = 1;
        else if (a == "--no-cublas")      compare_cublas = 0;
        else if (a == "--max-cand")       max_cand = next_i();
    }

    if (V <= 0 || D <= 0 || w_path.empty() || h_path.empty()) {
        fprintf(stderr, "Usage: exact_4bit_bench --path bf16|q8|i8 --weights FILE --hidden FILE --V V --D D ...\n");
        return 2;
    }
    const int32_t V_full = V;
    if (V_slice > 0 && V_slice < V) V = V_slice;

    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    std::vector<float> H_all;
    int32_t N_all = 0;
    if (!load_hidden_states(h_path, D, H_all, N_all)) return 1;
    if (N_all < M) { fprintf(stderr, "Need at least M=%d hidden states, got %d\n", M, N_all); return 1; }

    // Held-out split when Peel-k > 0: first half calibrates Peel-k, second half evaluates!
    int32_t eval_start = 0;
    int32_t eval_count = N_all;
    std::vector<int32_t> peel_idx;
    if (path_mode == "i8" && peel_k > 0) {
        int32_t n_calib = N_all / 2;
        peel_idx = select_peel_channels(H_all, n_calib, D, peel_k);
        eval_start = n_calib;
        eval_count = N_all - n_calib;
    }
    int32_t n_batches = eval_count / M;
    if (n_batches <= 0) { fprintf(stderr, "Not enough eval hidden states (%d) for M=%d\n", eval_count, M); return 1; }

    // Optional L2 flush buffer
    uint4* d_flush = nullptr;
    size_t flush_vecs = 0;
    if (flush_l2_mb > 0) {
        size_t fbytes = (size_t) flush_l2_mb * (1024ull * 1024ull);
        flush_vecs = fbytes / sizeof(uint4);
        CHECK_CUDA(cudaMalloc(&d_flush, fbytes));
    }
    auto flush_l2 = [&]() {
        if (d_flush) k_flush_l2<<<256, 256>>>(d_flush, flush_vecs);
    };

    // Upload eval hidden states to GPU
    float* d_H = nullptr;
    CHECK_CUDA(cudaMalloc(&d_H, (size_t) eval_count * D * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_H, H_all.data() + (size_t) eval_start * D,
                          (size_t) eval_count * D * sizeof(float), cudaMemcpyHostToDevice));

    e4h_work_buffer_t wb;
    CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, M, max_cand));

    float* d_ref_v = nullptr; float* d_got_v = nullptr; float* d_cub_v = nullptr;
    int32_t* d_ref_i = nullptr; int32_t* d_got_i = nullptr; int32_t* d_cub_i = nullptr;
    int32_t* d_surv = nullptr; int32_t* d_fb = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ref_v, (size_t) M * K * 4));
    CHECK_CUDA(cudaMalloc(&d_got_v, (size_t) M * K * 4));
    CHECK_CUDA(cudaMalloc(&d_cub_v, (size_t) M * K * 4));
    CHECK_CUDA(cudaMalloc(&d_ref_i, (size_t) M * K * 4));
    CHECK_CUDA(cudaMalloc(&d_got_i, (size_t) M * K * 4));
    CHECK_CUDA(cudaMalloc(&d_cub_i, (size_t) M * K * 4));
    CHECK_CUDA(cudaMalloc(&d_surv,  (size_t) M * 4));
    CHECK_CUDA(cudaMalloc(&d_fb,    (size_t) M * 4));

    cublasHandle_t cublas = nullptr;
    if (compare_cublas) CHECK_CUBLAS(cublasCreate(&cublas));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    double base_ms_med = 0, base_ms_p25 = 0, base_ms_p75 = 0;
    double ours_ms_med = 0, ours_ms_p25 = 0, ours_ms_p75 = 0;
    double cub_ms_med  = 0, cub_ms_p25  = 0, cub_ms_p75  = 0;
    double base_bytes  = 0;
    int32_t bit_mismatches = 0;
    int32_t cublas_id_mismatches = 0;
    int32_t total_eval_tokens = n_batches * M;
    int32_t total_fallbacks = 0;
    std::vector<double> surv_list;

    // Load weights & run selected path
    if (path_mode == "bf16") {
        std::vector<__nv_bfloat16> h_w((size_t) V * D);
        std::ifstream wf(w_path, std::ios::binary);
        if (!wf) { fprintf(stderr, "Cannot open weights: %s\n", w_path.c_str()); return 1; }
        wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));

        __nv_bfloat16* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        e4h_bf16_q4_weights_t qw;
        CHECK_CUDA(e4h_pack_bf16_q4(d_w, V, D, &qw, 0));

        // BF16 inputs for cuBLAS baseline
        __nv_bfloat16* d_H_bf16 = nullptr;
        if (compare_cublas) {
            std::vector<__nv_bfloat16> h_x_bf16((size_t) eval_count * D);
            for (size_t i = 0; i < h_x_bf16.size(); ++i) {
                h_x_bf16[i] = __float2bfloat16(H_all[(size_t) eval_start * D + i]);
            }
            CHECK_CUDA(cudaMalloc(&d_H_bf16, h_x_bf16.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_H_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }

        e4h_q4_mode_t qmode = use_fp32_q4 ? E4H_Q4_FP32 : E4H_Q4_DP4A;
        base_bytes = (double) V * D * 2.0;

        // 1) Exactness verification across ALL eval batches
        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
            if (compare_cublas) {
                const __nv_bfloat16* dxb = d_H_bf16 + (size_t) b * M * D;
                CHECK_CUDA(e4h_bf16_cublas_baseline(cublas, d_w, dxb, V, D, M, K, d_cub_v, d_cub_i, &wb, 0));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rv(M * K), gv(M * K);
            std::vector<int32_t> ri(M * K), gi(M * K), ci(M * K), sv(M), fb(M);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sv.data(), d_surv,  M * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb,    M * 4, cudaMemcpyDeviceToHost));
            if (compare_cublas) CHECK_CUDA(cudaMemcpy(ci.data(), d_cub_i, M * K * 4, cudaMemcpyDeviceToHost));

            for (int m = 0; m < M; ++m) {
                if (fb[m] != 0) total_fallbacks++;
                else surv_list.push_back((double) sv[m]);
                for (int k = 0; k < K; ++k) {
                    int idx = m * K + k;
                    if (ri[idx] != gi[idx] || !float_bits_eq(rv[idx], gv[idx])) bit_mismatches++;
                    if (compare_cublas && ci[idx] != gi[idx]) cublas_id_mismatches++;
                }
            }
        }

        // 2) Interleaved AB/BA timing
        for (int w = 0; w < warmup; ++w) {
            const float* dx = d_H + (size_t)(w % n_batches) * M * D;
            e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0);
            e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0);
            if (compare_cublas) {
                const __nv_bfloat16* dxb = d_H_bf16 + (size_t)(w % n_batches) * M * D;
                e4h_bf16_cublas_baseline(cublas, d_w, dxb, V, D, M, K, d_cub_v, d_cub_i, &wb, 0);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_base, t_ours, t_cub;
        // True 6-permutation counterbalanced schedule across (custom, ours, cuBLAS) + stratified batch sampling
        const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            const __nv_bfloat16* dxb = compare_cublas ? (d_H_bf16 + (size_t) b * M * D) : nullptr;
            auto run_base = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_base.push_back((double)ms);
            };
            auto run_ours = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_ours.push_back((double)ms);
            };
            auto run_cub = [&]() {
                if (!compare_cublas) return;
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_cublas_baseline(cublas, d_w, dxb, V, D, M, K, d_cub_v, d_cub_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_cub.push_back((double)ms);
            };
            const int* ord = perms[p % 6];
            for (int s = 0; s < 3; ++s) {
                if (ord[s] == 0) run_base();
                else if (ord[s] == 1) run_ours();
                else run_cub();
            }
        }
        base_ms_med = percentile(t_base, 50); base_ms_p25 = percentile(t_base, 25); base_ms_p75 = percentile(t_base, 75);
        ours_ms_med = percentile(t_ours, 50); ours_ms_p25 = percentile(t_ours, 25); ours_ms_p75 = percentile(t_ours, 75);
        if (compare_cublas) {
            cub_ms_med = percentile(t_cub, 50); cub_ms_p25 = percentile(t_cub, 25); cub_ms_p75 = percentile(t_cub, 75);
        }

        e4h_free_bf16_q4(&qw);
        cudaFree(d_w);
        if (d_H_bf16) cudaFree(d_H_bf16);
    } else if (path_mode == "q8") {
        std::vector<__nv_bfloat16> h_w((size_t) V * D);
        std::ifstream wf(w_path, std::ios::binary);
        if (!wf) { fprintf(stderr, "Cannot open weights: %s\n", w_path.c_str()); return 1; }
        wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));

        std::vector<int8_t> h_q; std::vector<__half> h_s;
        quantize_bf16_to_q8_0(h_w, V, D, h_q, h_s);
        h_w.clear(); h_w.shrink_to_fit();

        int8_t* d_q = nullptr; __half* d_s = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
        CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(__half), cudaMemcpyHostToDevice));

        e4h_q8_nibble_weights_t qw;
        CHECK_CUDA(e4h_pack_q8_nibble(d_q, d_s, V, D, &qw, 0));

        e4h_rad_mode_t rmode = use_zero_meta_l1 ? E4H_RAD_L1_ZERO_META : E4H_RAD_CS;
        base_bytes = (double) V * ((double) D + (double)(D / 32) * 2.0); // 34 B/block

        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_q8_nibble_forward(&qw, dx, M, K, rmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rv(M * K), gv(M * K);
            std::vector<int32_t> ri(M * K), gi(M * K), sv(M), fb(M);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sv.data(), d_surv,  M * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb,    M * 4, cudaMemcpyDeviceToHost));

            for (int m = 0; m < M; ++m) {
                if (fb[m] != 0) total_fallbacks++;
                else surv_list.push_back((double) sv[m]);
                for (int k = 0; k < K; ++k) {
                    int idx = m * K + k;
                    if (ri[idx] != gi[idx] || !float_bits_eq(rv[idx], gv[idx])) bit_mismatches++;
                }
            }
        }

        for (int w = 0; w < warmup; ++w) {
            const float* dx = d_H + (size_t)(w % n_batches) * M * D;
            e4h_q8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0);
            e4h_q8_nibble_forward(&qw, dx, M, K, rmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_base, t_ours;
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            auto run_base = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_base.push_back((double)ms);
            };
            auto run_ours = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_q8_nibble_forward(&qw, dx, M, K, rmode, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_ours.push_back((double)ms);
            };
            if ((p & 1) == 0) { run_base(); run_ours(); }
            else              { run_ours(); run_base(); }
        }
        base_ms_med = percentile(t_base, 50); base_ms_p25 = percentile(t_base, 25); base_ms_p75 = percentile(t_base, 75);
        ours_ms_med = percentile(t_ours, 50); ours_ms_p25 = percentile(t_ours, 25); ours_ms_p75 = percentile(t_ours, 75);

        e4h_free_q8_nibble(&qw);
        cudaFree(d_q); cudaFree(d_s);
    } else if (path_mode == "i8") {
        std::vector<int8_t> h_q((size_t) V * D);
        std::vector<float>  h_s(V);
        if (w_fmt == "head_i8") {
            // Fixed, query-independent prefix [0, V) (zero evaluation-conditioned selection!).
            std::ifstream wf(w_path, std::ios::binary);
            if (!wf) { fprintf(stderr, "Cannot open head_i8: %s\n", w_path.c_str()); return 1; }
            wf.read((char*)h_q.data(), (std::streamsize)((size_t) V * D));
            wf.seekg((std::streamoff)((size_t) V_full * D), std::ios::beg);
            wf.read((char*)h_s.data(), (std::streamsize)((size_t) V * sizeof(float)));
            if (!wf) { fprintf(stderr, "Short read on head_i8: %s\n", w_path.c_str()); return 1; }
        } else {
            std::vector<__nv_bfloat16> h_w((size_t) V * D);
            std::ifstream wf(w_path, std::ios::binary);
            if (!wf) { fprintf(stderr, "Cannot open bf16 weights: %s\n", w_path.c_str()); return 1; }
            wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));
            quantize_bf16_to_i8_row(h_w, V, D, h_q, h_s);
        }

        int8_t* d_q = nullptr; float* d_s = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q, h_q.size()));
        CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * 4));
        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * 4, cudaMemcpyHostToDevice));

        e4h_i8_peel_weights_t pw;
        CHECK_CUDA(e4h_pack_i8_peel(d_q, d_s, V, D, peel_k > 0 ? peel_idx.data() : nullptr, peel_k, &pw, 0));

        // Per-token INT8 quantized x for cuBLAS INT8 Tensor Core crossover comparison
        int8_t* d_H_i8 = nullptr; float* d_H_i8_sc = nullptr;
        if (compare_cublas) {
            std::vector<int8_t> hx_i8((size_t) eval_count * D);
            std::vector<float>  hx_sc(eval_count);
            for (int t = 0; t < eval_count; ++t) {
                const float* xr = H_all.data() + (size_t)(eval_start + t) * D;
                float amax = 0.0f;
                for (int j = 0; j < D; ++j) amax = std::max(amax, fabsf(xr[j]));
                float sc = amax / 127.0f;
                hx_sc[t] = sc;
                for (int j = 0; j < D; ++j) {
                    int q = (sc > 0.0f) ? (int) lrintf(xr[j] / sc) : 0;
                    hx_i8[(size_t) t * D + j] = (int8_t) std::max(-127, std::min(127, q));
                }
            }
            CHECK_CUDA(cudaMalloc(&d_H_i8, hx_i8.size()));
            CHECK_CUDA(cudaMalloc(&d_H_i8_sc, hx_sc.size() * 4));
            CHECK_CUDA(cudaMemcpy(d_H_i8, hx_i8.data(), hx_i8.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_H_i8_sc, hx_sc.data(), hx_sc.size() * 4, cudaMemcpyHostToDevice));
        }

        base_bytes = (double) V * ((double) D + 4.0);

        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, M, K, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rv(M * K), gv(M * K);
            std::vector<int32_t> ri(M * K), gi(M * K), sv(M), fb(M);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sv.data(), d_surv,  M * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb,    M * 4, cudaMemcpyDeviceToHost));

            for (int m = 0; m < M; ++m) {
                if (fb[m] != 0) total_fallbacks++;
                else surv_list.push_back((double) sv[m]);
                for (int k = 0; k < K; ++k) {
                    int idx = m * K + k;
                    if (ri[idx] != gi[idx] || !float_bits_eq(rv[idx], gv[idx])) bit_mismatches++;
                }
            }
        }

        for (int w = 0; w < warmup; ++w) {
            int b = w % n_batches;
            const float* dx = d_H + (size_t) b * M * D;
            e4h_i8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0);
            e4h_i8_peel_forward(&pw, dx, M, K, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0);
            if (compare_cublas) {
                e4h_i8_cublas_tc_baseline(cublas, d_q, d_s, d_H_i8 + (size_t) b * M * D,
                                          d_H_i8_sc + (size_t) b * M, V, D, M, K,
                                          d_cub_v, d_cub_i, &wb, 0);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_base, t_ours, t_cub;
        const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            auto run_base = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_base.push_back((double)ms);
            };
            auto run_ours = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, M, K, 1, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_ours.push_back((double)ms);
            };
            auto run_cub = [&]() {
                if (!compare_cublas) return;
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_cublas_tc_baseline(cublas, d_q, d_s, d_H_i8 + (size_t) b * M * D,
                                                     d_H_i8_sc + (size_t) b * M, V, D, M, K,
                                                     d_cub_v, d_cub_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
                t_cub.push_back((double)ms);
            };
            const int* ord = perms[p % 6];
            for (int s = 0; s < 3; ++s) {
                if (ord[s] == 0) run_base();
                else if (ord[s] == 1) run_ours();
                else run_cub();
            }
        }
        base_ms_med = percentile(t_base, 50); base_ms_p25 = percentile(t_base, 25); base_ms_p75 = percentile(t_base, 75);
        ours_ms_med = percentile(t_ours, 50); ours_ms_p25 = percentile(t_ours, 25); ours_ms_p75 = percentile(t_ours, 75);
        if (compare_cublas) {
            cub_ms_med = percentile(t_cub, 50); cub_ms_p25 = percentile(t_cub, 25); cub_ms_p75 = percentile(t_cub, 75);
        }

        e4h_free_i8_peel(&pw);
        cudaFree(d_q); cudaFree(d_s);
        if (d_H_i8) cudaFree(d_H_i8);
        if (d_H_i8_sc) cudaFree(d_H_i8_sc);
    }

    double base_bw = (base_bytes / 1e9) / (base_ms_med / 1e3);
    double ours_eff_bw = (base_bytes / 1e9) / (ours_ms_med / 1e3);
    double speedup_custom = base_ms_med / ours_ms_med;
    double speedup_cublas = (compare_cublas && cub_ms_med > 0) ? (cub_ms_med / ours_ms_med) : 0.0;
    double cub_bw = (compare_cublas && cub_ms_med > 0) ? ((base_bytes / 1e9) / (cub_ms_med / 1e3)) : 0.0;

    double surv_p50 = percentile(surv_list, 50);
    double surv_p90 = percentile(surv_list, 90);
    double surv_p99 = percentile(surv_list, 99);
    double surv_max = surv_list.empty() ? 0.0 : *std::max_element(surv_list.begin(), surv_list.end());

    // Print summary line
    printf("[%s | %s sm_%d%d] path=%s V=%d D=%d M=%d K=%d peel=%d | base=%.3fms (%.1f GB/s) cublas=%.3fms (%.1f GB/s) ours=%.3fms (%.1f GB/s eff) | spd_custom=%.2fx spd_cublas=%.2fx | surv_p50=%.0f (%.3f%%) fb=%d mm=%d/%d\n",
           model_label.c_str(), prop.name, prop.major, prop.minor,
           path_mode.c_str(), V, D, M, K, peel_k,
           base_ms_med, base_bw, cub_ms_med, cub_bw, ours_ms_med, ours_eff_bw,
           speedup_custom, speedup_cublas, surv_p50, 100.0 * surv_p50 / V,
           total_fallbacks, bit_mismatches, total_eval_tokens * K);

    if (!out_json.empty()) {
        FILE* jf = fopen(out_json.c_str(), "w");
        if (jf) {
            fprintf(jf, "{\n");
            fprintf(jf, "  \"gpu\": \"%s\",\n", prop.name);
            fprintf(jf, "  \"sm\": \"sm_%d%d\",\n", prop.major, prop.minor);
            fprintf(jf, "  \"model\": \"%s\",\n", model_label.c_str());
            fprintf(jf, "  \"path\": \"%s\",\n", path_mode.c_str());
            fprintf(jf, "  \"variant\": \"%s\",\n",
                    path_mode == "bf16" ? (use_fp32_q4 ? "q4_0_fp32" : "q4_0_dp4a") :
                    (path_mode == "q8" ? (use_zero_meta_l1 ? "q8_0_4p4_l1_0meta" : "q8_0_4p4_cs") :
                     ("i8_4p4_peel" + std::to_string(peel_k)).c_str()));
            fprintf(jf, "  \"V\": %d, \"V_full\": %d, \"D\": %d, \"M\": %d, \"K\": %d, \"peel_k\": %d,\n",
                    V, V_full, D, M, K, peel_k);
            fprintf(jf, "  \"pairs\": %d, \"warmup\": %d, \"flush_l2_mb\": %d, \"max_cand\": %d, \"slice_policy\": \"%s\",\n",
                    pairs, warmup, flush_l2_mb, max_cand, (V < V_full) ? "fixed_prefix" : "full_vocab");
            fprintf(jf, "  \"eval_tokens\": %d,\n", total_eval_tokens);
            fprintf(jf, "  \"baseline_custom_ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"bw_gbs\": %.2f},\n",
                    base_ms_med, base_ms_p25, base_ms_p75, base_bw);
            fprintf(jf, "  \"baseline_cublas_ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"bw_gbs\": %.2f},\n",
                    cub_ms_med, cub_ms_p25, cub_ms_p75, cub_bw);
            fprintf(jf, "  \"ours_ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"eff_bw_gbs\": %.2f},\n",
                    ours_ms_med, ours_ms_p25, ours_ms_p75, ours_eff_bw);
            fprintf(jf, "  \"speedup_vs_custom\": %.4f,\n", speedup_custom);
            fprintf(jf, "  \"speedup_vs_cublas\": %.4f,\n", speedup_cublas);
            fprintf(jf, "  \"survivors_nonfallback\": {\"n\": %zu, \"p50\": %.1f, \"p50_pct\": %.4f, \"p90\": %.1f, \"p99\": %.1f, \"max\": %.1f},\n",
                    surv_list.size(), surv_p50, 100.0 * surv_p50 / V, surv_p90, surv_p99, surv_max);
            fprintf(jf, "  \"fallbacks\": %d,\n", total_fallbacks);
            fprintf(jf, "  \"bit_exact_mismatches\": %d,\n", bit_mismatches);
            if (path_mode == "bf16" && compare_cublas) {
                fprintf(jf, "  \"cublas_id_mismatches\": %d\n", cublas_id_mismatches);
            } else {
                fprintf(jf, "  \"cublas_id_mismatches\": null\n");
            }
            fprintf(jf, "}\n");
            fclose(jf);
        }
    }

    if (cublas) cublasDestroy(cublas);
    if (d_flush) cudaFree(d_flush);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    e4h_work_buffer_destroy(&wb);
    cudaFree(d_H); cudaFree(d_ref_v); cudaFree(d_got_v); cudaFree(d_cub_v);
    cudaFree(d_ref_i); cudaFree(d_got_i); cudaFree(d_cub_i); cudaFree(d_surv); cudaFree(d_fb);
    return bit_mismatches == 0 ? 0 : 1;
}

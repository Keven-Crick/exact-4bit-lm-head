// Copyright 2026 Keven Crick
// Licensed under the Apache License, Version 2.0.
//
// bench_exact_4bit.cu: Counterbalanced CUDA-event benchmark harness with:
//   - Immediate exit on any non-cudaSuccess kernel or API error (including warmup & events)
//   - Exact build-flag, dispatch-mode, encoder, storage, BF16-roundtrip, and pair-level timing logs
//   - Uniform holdout-half evaluation across Peel-0/32/64 (disjoint [N/2, N) slice)
//   - --audit-bounds: live CUDA actual-bounds audit emitting GPU [L_i, U_i] vs exact CUDA reference
//   - --flood-bench: explicit full-scan + fallback timing on flooded/overflowing queries
//   - --specpilot-3way: matched 5-arm comparison (dense ref vs SpecPilot-INT8 max(lb)/exact_leader
//     vs grouped 4-bit max(lb)/exact_leader) with full pre-fallback survivor CDFs & cap sweeps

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
    for (size_t i = idx; i < n_vec; i += stride) buf[i] = z;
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
                uint16_t h16 = 0; f.read((char*)&h16, 2); hlen = h16; data_off = 10 + hlen;
            } else {
                f.read((char*)&hlen, 4); data_off = 12 + hlen;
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

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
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

struct PairTiming {
    int32_t round;
    int32_t batch_idx;
    int32_t perm_id;
    double  custom_ms;
    double  ours_ms;
    double  cublas_ms;
};

struct CublasDiff {
    int32_t query_id;
    int32_t rank;
    int32_t custom_id;
    float   custom_val;
    int32_t cublas_id;
    float   cublas_val;
};

static void write_audit_json(const std::string& path, const cudaDeviceProp& prop,
                             const std::string& model_label, const std::string& mode_label,
                             int32_t V, int32_t D, int32_t N_eval,
                             const e4h_bounds_audit_t& a) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) { fprintf(stderr, "Cannot write audit JSON: %s\n", path.c_str()); exit(1); }
    fprintf(f, "{\n");
    fprintf(f, "  \"gpu\": \"%s\", \"sm\": \"sm_%d%d\",\n", prop.name, prop.major, prop.minor);
    fprintf(f, "  \"build_flags\": \"%s\", \"nvcc_version\": %d,\n",
            json_escape(e4h_build_flags()).c_str(), e4h_cuda_compiler_version());
    fprintf(f, "  \"model\": \"%s\", \"mode\": \"%s\",\n", model_label.c_str(), mode_label.c_str());
    fprintf(f, "  \"V\": %d, \"D\": %d, \"N_queries\": %d,\n", V, D, N_eval);
    fprintf(f, "  \"total_rows_checked\": %lld,\n", (long long) a.total_rows_checked);
    fprintf(f, "  \"violations_lower\": %lld,\n", (long long) a.violations_lower);
    fprintf(f, "  \"violations_upper\": %lld,\n", (long long) a.violations_upper);
    fprintf(f, "  \"fallback_queries\": %lld,\n", (long long) a.fallback_queries);
    fprintf(f, "  \"min_lower_slack\": %.9g,\n", std::isfinite(a.min_lower_slack) ? a.min_lower_slack : 0.0);
    fprintf(f, "  \"min_upper_slack\": %.9g,\n", std::isfinite(a.min_upper_slack) ? a.min_upper_slack : 0.0);
    fprintf(f, "  \"min_rel_lower_slack\": %.9g,\n", std::isfinite(a.min_rel_lower_slack) ? a.min_rel_lower_slack : 0.0);
    fprintf(f, "  \"min_rel_upper_slack\": %.9g,\n", std::isfinite(a.min_rel_upper_slack) ? a.min_rel_upper_slack : 0.0);
    fprintf(f, "  \"min_lower_query_id\": %d, \"min_lower_row_id\": %d,\n", a.min_lower_query_id, a.min_lower_row_id);
    fprintf(f, "  \"min_upper_query_id\": %d, \"min_upper_row_id\": %d\n", a.min_upper_query_id, a.min_upper_row_id);
    fprintf(f, "}\n");
    fclose(f);
}

int main(int argc, char** argv) {
    std::string path_mode   = "bf16";      // bf16 | q8 | i8
    std::string w_path      = "";
    std::string w_fmt       = "bf16";      // bf16 | head_i8
    std::string h_path      = "";
    std::string model_label = "unknown";
    std::string out_json    = "";
    std::string encoder_str = "absmax7";   // absmax7 | ggml
    int32_t V = 0, D = 0, V_slice = 0;
    int32_t M = 1, K = 1;
    int32_t peel_k = 0;
    int32_t pairs = 24, warmup = 5;
    int32_t flush_l2_mb = 0;
    int32_t device = 0;
    int32_t use_fp32_q4 = 0;
    int32_t use_l1_no_res = 0;
    int32_t compare_cublas = 1;
    int32_t max_cand = 16384;
    int32_t holdout_half = -1; // -1 = auto (true for path_mode=="i8", false otherwise)
    int32_t audit_bounds = 0;
    int32_t flood_bench  = 0;
    int32_t specpilot_3way = 0;
    int32_t use_exact_leader = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(""); };
        auto next_i = [&]() { return std::atoi(next_s().c_str()); };
        if      (a == "--help" || a == "-h") {
            printf("Usage: exact_4bit_bench --path bf16|q8|i8 --weights FILE --hidden FILE --V V --D D [options]\n"
                   "  --weights-format bf16|head_i8   --model LABEL   --slice-v N   --M N   --K N\n"
                   "  --peel-k 0|32|64   --holdout-half   --no-holdout-half   --encoder absmax7|ggml\n"
                   "  --pairs N   --warmup N   --flush-l2-mb N   --max-cand N   --max-lb\n"
                   "  --q4-fp32   --q8-l1   --no-cublas   --device ID   --out-json FILE\n"
                   "  --audit-bounds   --flood-bench   --specpilot-3way\n");
            return 0;
        }
        else if (a == "--path")           path_mode = next_s();
        else if (a == "--weights")        w_path = next_s();
        else if (a == "--weights-format") w_fmt = next_s();
        else if (a == "--hidden")         h_path = next_s();
        else if (a == "--model")          model_label = next_s();
        else if (a == "--out-json")       out_json = next_s();
        else if (a == "--encoder")        encoder_str = next_s();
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
        else if (a == "--q8-l1")          use_l1_no_res = 1;
        else if (a == "--no-cublas")      compare_cublas = 0;
        else if (a == "--max-cand")       max_cand = next_i();
        else if (a == "--holdout-half")   holdout_half = 1;
        else if (a == "--no-holdout-half") holdout_half = 0;
        else if (a == "--audit-bounds")   audit_bounds = 1;
        else if (a == "--flood-bench")    flood_bench = 1;
        else if (a == "--specpilot-3way") specpilot_3way = 1;
        else if (a == "--max-lb")         use_exact_leader = 0;
    }

    if (V <= 0 || D <= 0 || w_path.empty() || h_path.empty()) {
        fprintf(stderr, "Usage: exact_4bit_bench --path bf16|q8|i8 --weights FILE --hidden FILE --V V --D D ...\n");
        return 2;
    }
    // Dispatch hygiene: reject --q4-fp32 with M > 1 immediately!
    if (use_fp32_q4 && M > 1) {
        fprintf(stderr, "Error: --q4-fp32 is only supported for M == 1 (got M=%d). Refusing silent DP4A fallback.\n", M);
        return 2;
    }
    e4h_q4_encoder_t q4_enc = (encoder_str == "ggml") ? E4H_ENC_GGML_Q4_0 : E4H_ENC_ABSMAX_DIV7;

    const int32_t V_full = V;
    if (V_slice > 0 && V_slice < V) V = V_slice;

    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    std::vector<float> H_all;
    int32_t N_all = 0;
    if (!load_hidden_states(h_path, D, H_all, N_all)) return 1;
    if (N_all < M) { fprintf(stderr, "Need at least M=%d hidden states, got %d\n", M, N_all); return 1; }

    // Check whether captured x round-trips through BF16
    int64_t x_rt_exact = 0;
    int64_t x_total_elems = (int64_t) H_all.size();
    double  x_rt_max_abs = 0.0;
    for (int64_t i = 0; i < x_total_elems; ++i) {
        float v = H_all[i];
        float vb = __bfloat162float(__float2bfloat16(v));
        if (float_bits_eq(v, vb)) x_rt_exact++;
        double d = fabs((double) v - (double) vb);
        if (d > x_rt_max_abs) x_rt_max_abs = d;
    }
    double x_bf16_exact_pct = 100.0 * (double) x_rt_exact / (double) std::max<int64_t>(1, x_total_elems);

    // Uniform holdout split for Path 3 (Peel-0, Peel-32, Peel-64 ALL evaluate on identical [N/2, N) slice!)
    if (holdout_half < 0) holdout_half = (path_mode == "i8") ? 1 : 0;
    int32_t calib_count = 0;
    int32_t eval_start = 0;
    int32_t eval_count = N_all;
    std::vector<int32_t> peel_idx;
    if (holdout_half) {
        calib_count = N_all / 2;
        eval_start = calib_count;
        eval_count = N_all - calib_count;
        if (path_mode == "i8" && peel_k > 0) {
            peel_idx = select_peel_channels(H_all, calib_count, D, peel_k);
        }
    } else if (path_mode == "i8" && peel_k > 0) {
        calib_count = N_all / 2;
        peel_idx = select_peel_channels(H_all, calib_count, D, peel_k);
        eval_start = calib_count;
        eval_count = N_all - calib_count;
    }
    int32_t n_batches = eval_count / M;
    if (n_batches <= 0) { fprintf(stderr, "Not enough eval hidden states (%d) for M=%d\n", eval_count, M); return 1; }

    uint4* d_flush = nullptr;
    size_t flush_vecs = 0;
    if (flush_l2_mb > 0) {
        size_t fbytes = (size_t) flush_l2_mb * (1024ull * 1024ull);
        flush_vecs = fbytes / sizeof(uint4);
        CHECK_CUDA(cudaMalloc(&d_flush, fbytes));
    }
    auto flush_l2 = [&]() {
        if (d_flush) {
            k_flush_l2<<<256, 256>>>(d_flush, flush_vecs);
            CHECK_CUDA(cudaGetLastError());
        }
    };

    float* d_H = nullptr;
    CHECK_CUDA(cudaMalloc(&d_H, (size_t) eval_count * D * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_H, H_all.data() + (size_t) eval_start * D,
                          (size_t) eval_count * D * sizeof(float), cudaMemcpyHostToDevice));

    e4h_work_buffer_t wb;
    CHECK_CUDA(e4h_work_buffer_create(&wb, V, D, M, max_cand));

    // ========================================================================
    // MODE A: Matched 3-Way SpecPilot Comparison (5 arms: dense ref,
    //   SpecPilot-INT8 max(lb) & exact_leader, grouped 4-bit max(lb) & exact_leader)
    // ========================================================================
    if (specpilot_3way) {
        std::vector<__nv_bfloat16> h_w((size_t) V * D);
        std::ifstream wf(w_path, std::ios::binary);
        if (!wf) { fprintf(stderr, "Cannot open BF16 weights: %s\n", w_path.c_str()); return 1; }
        wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));
        __nv_bfloat16* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        e4h_bf16_q4_weights_t qw;
        e4h_bf16_i8_weights_t iw;
        CHECK_CUDA(e4h_pack_bf16_q4_ex(d_w, V, D, q4_enc, &qw, 0));
        CHECK_CUDA(e4h_pack_bf16_i8(d_w, V, D, &iw, 0));

        float *d_rv, *d_gv; int32_t *d_ri, *d_gi, *d_sv, *d_fb;
        CHECK_CUDA(cudaMalloc(&d_rv, (size_t) M * K * 4)); CHECK_CUDA(cudaMalloc(&d_gv, (size_t) M * K * 4));
        CHECK_CUDA(cudaMalloc(&d_ri, (size_t) M * K * 4)); CHECK_CUDA(cudaMalloc(&d_gi, (size_t) M * K * 4));
        CHECK_CUDA(cudaMalloc(&d_sv, (size_t) M * 4));     CHECK_CUDA(cudaMalloc(&d_fb, (size_t) M * 4));

        e4h_q4_mode_t qmode = use_fp32_q4 ? E4H_Q4_FP32 : E4H_Q4_DP4A;

        // 5 arms: 0=dense_ref, 1=i8_maxlb, 2=i8_lead, 3=q4_maxlb, 4=q4_lead
        const char* arm_names[5] = {
            "dense_bf16_ref", "specpilot_i8_maxlb", "specpilot_i8_exact_leader",
            "grouped_q4_maxlb", "grouped_q4_exact_leader"
        };
        int32_t arm_mm[5] = {0,0,0,0,0};
        int32_t arm_fb[5] = {0,0,0,0,0};
        std::vector<int32_t> raw_surv[5];

        // 1) Full correctness + pre-fallback raw survivor counts across all eval batches
        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> rv(M * K), gv(M * K);
            std::vector<int32_t> ri(M * K), gi(M * K), fb(M), rawc(M);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_rv, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ri, M * K * 4, cudaMemcpyDeviceToHost));

            for (int arm = 1; arm <= 4; ++arm) {
                if      (arm == 1) CHECK_CUDA(e4h_bf16_i8_forward(&iw, dx, M, K, qmode, 0, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                else if (arm == 2) CHECK_CUDA(e4h_bf16_i8_forward(&iw, dx, M, K, qmode, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                else if (arm == 3) CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 0, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                else               CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(gv.data(), d_gv, M * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gi.data(), d_gi, M * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(fb.data(), d_fb, M * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(e4h_work_buffer_read_raw_counts(&wb, M, rawc.data(), 0));
                for (int m = 0; m < M; ++m) {
                    if (fb[m] != 0) arm_fb[arm]++;
                    raw_surv[arm].push_back(rawc[m]);
                    for (int k = 0; k < K; ++k) {
                        int idx = m * K + k;
                        if (ri[idx] != gi[idx] || !float_bits_eq(rv[idx], gv[idx])) arm_mm[arm]++;
                    }
                }
            }
        }

        // 2) Randomized/Latin-square counterbalanced timing across all 5 arms!
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));
        for (int w = 0; w < warmup; ++w) {
            const float* dx = d_H + (size_t)(w % n_batches) * M * D;
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_rv, d_ri, &wb, 0));
            CHECK_CUDA(e4h_bf16_i8_forward(&iw, dx, M, K, qmode, 0, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(e4h_bf16_i8_forward(&iw, dx, M, K, qmode, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 0, d_gv, d_gi, d_sv, d_fb, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_arm[5];
        uint32_t rng_sched = 20261213u + (uint32_t)(M * 97 + max_cand);
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            int order[5] = {0, 1, 2, 3, 4};
            // Deterministic Fisher-Yates shuffle per round
            for (int k = 4; k > 0; --k) {
                rng_sched ^= rng_sched << 13; rng_sched ^= rng_sched >> 17; rng_sched ^= rng_sched << 5;
                std::swap(order[k], order[rng_sched % (k + 1)]);
            }
            for (int s = 0; s < 5; ++s) {
                int arm = order[s];
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                if      (arm == 0) CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_rv, d_ri, &wb, 0));
                else if (arm == 1) CHECK_CUDA(e4h_bf16_i8_forward(&iw, dx, M, K, qmode, 0, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                else if (arm == 2) CHECK_CUDA(e4h_bf16_i8_forward(&iw, dx, M, K, qmode, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                else if (arm == 3) CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 0, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                else               CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, 1, d_gv, d_gi, d_sv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                t_arm[arm].push_back((double) ms);
            }
        }

        double ref_p50 = percentile(t_arm[0], 50);
        printf("[3-WAY %s | %s] V=%d D=%d M=%d cap=%d mode=%s | ref=%.3fms | i8_maxlb=%.3fms (%.2fx, fb=%d) | i8_lead=%.3fms (%.2fx, fb=%d) | q4_maxlb=%.3fms (%.2fx, fb=%d) | q4_lead=%.3fms (%.2fx, fb=%d)\n",
               model_label.c_str(), prop.name, V, D, M, max_cand, use_fp32_q4 ? "fp32" : "dp4a",
               ref_p50,
               percentile(t_arm[1], 50), ref_p50 / percentile(t_arm[1], 50), arm_fb[1],
               percentile(t_arm[2], 50), ref_p50 / percentile(t_arm[2], 50), arm_fb[2],
               percentile(t_arm[3], 50), ref_p50 / percentile(t_arm[3], 50), arm_fb[3],
               percentile(t_arm[4], 50), ref_p50 / percentile(t_arm[4], 50), arm_fb[4]);

        if (!out_json.empty()) {
            FILE* jf = fopen(out_json.c_str(), "w");
            if (!jf) { fprintf(stderr, "Cannot write %s\n", out_json.c_str()); return 1; }
            fprintf(jf, "{\n");
            fprintf(jf, "  \"benchmark\": \"matched_3way_specpilot\",\n");
            fprintf(jf, "  \"gpu\": \"%s\", \"sm\": \"sm_%d%d\",\n", prop.name, prop.major, prop.minor);
            fprintf(jf, "  \"build_flags\": \"%s\", \"nvcc_version\": %d,\n",
                    json_escape(e4h_build_flags()).c_str(), e4h_cuda_compiler_version());
            fprintf(jf, "  \"model\": \"%s\", \"V\": %d, \"D\": %d, \"M\": %d, \"K\": %d, \"max_cand\": %d,\n",
                    model_label.c_str(), V, D, M, K, max_cand);
            fprintf(jf, "  \"activation_mode\": \"%s\", \"q4_encoder\": \"%s\", \"pairs\": %d, \"eval_tokens\": %d,\n",
                    use_fp32_q4 ? "fp32" : "dp4a", encoder_str.c_str(), pairs, n_batches * M);
            fprintf(jf, "  \"arms\": {\n");
            for (int arm = 0; arm < 5; ++arm) {
                double p50 = percentile(t_arm[arm], 50), p25 = percentile(t_arm[arm], 25),
                       p75 = percentile(t_arm[arm], 75), p95 = percentile(t_arm[arm], 95);
                std::vector<double> sd(raw_surv[arm].begin(), raw_surv[arm].end());
                fprintf(jf, "    \"%s\": {\n", arm_names[arm]);
                fprintf(jf, "      \"ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"p95\": %.4f},\n", p50, p25, p75, p95);
                fprintf(jf, "      \"speedup_vs_ref\": %.4f, \"fallbacks\": %d, \"bit_exact_mismatches\": %d,\n",
                        ref_p50 / p50, arm_fb[arm], arm_mm[arm]);
                fprintf(jf, "      \"pre_fallback_survivors\": {\"p50\": %.1f, \"p90\": %.1f, \"p95\": %.1f, \"p99\": %.1f, \"max\": %.1f},\n",
                        percentile(sd, 50), percentile(sd, 90), percentile(sd, 95), percentile(sd, 99),
                        sd.empty() ? 0.0 : *std::max_element(sd.begin(), sd.end()));
                fprintf(jf, "      \"raw_survivor_counts\": [");
                for (size_t k = 0; k < raw_surv[arm].size(); ++k) {
                    fprintf(jf, "%s%d", k ? "," : "", raw_surv[arm][k]);
                }
                fprintf(jf, "]\n    }%s\n", arm < 4 ? "," : "");
            }
            fprintf(jf, "  }\n}\n");
            fclose(jf);
        }

        int total_mm = arm_mm[1] + arm_mm[2] + arm_mm[3] + arm_mm[4];
        CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
        e4h_free_bf16_q4(&qw); e4h_free_bf16_i8(&iw);
        cudaFree(d_w); cudaFree(d_rv); cudaFree(d_gv); cudaFree(d_ri); cudaFree(d_gi); cudaFree(d_sv); cudaFree(d_fb);
        if (d_flush) cudaFree(d_flush);
        e4h_work_buffer_destroy(&wb); cudaFree(d_H);
        return total_mm == 0 ? 0 : 1;
    }

    // ========================================================================
    // MODE B: Live CUDA Actual-Bounds Audit
    // ========================================================================
    if (audit_bounds) {
        e4h_bounds_audit_t aud;
        std::string mode_label;
        if (path_mode == "bf16") {
            std::vector<__nv_bfloat16> h_w((size_t) V * D);
            std::ifstream wf(w_path, std::ios::binary);
            if (!wf) { fprintf(stderr, "Cannot open weights: %s\n", w_path.c_str()); return 1; }
            wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));
            __nv_bfloat16* d_w = nullptr;
            CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            e4h_bf16_q4_weights_t qw;
            CHECK_CUDA(e4h_pack_bf16_q4_ex(d_w, V, D, q4_enc, &qw, 0));
            e4h_q4_mode_t qmode = use_fp32_q4 ? E4H_Q4_FP32 : E4H_Q4_DP4A;
            mode_label = std::string("bf16_") + encoder_str + "_" + (use_fp32_q4 ? "fp32" : "dp4a");
            CHECK_CUDA(e4h_bf16_q4_audit_bounds(&qw, d_H, eval_count, qmode, &aud, &wb, 0));
            e4h_free_bf16_q4(&qw); cudaFree(d_w);
        } else if (path_mode == "q8") {
            std::vector<__nv_bfloat16> h_w((size_t) V * D);
            std::ifstream wf(w_path, std::ios::binary);
            if (!wf) { fprintf(stderr, "Cannot open weights: %s\n", w_path.c_str()); return 1; }
            wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));
            std::vector<int8_t> h_q; std::vector<__half> h_s;
            quantize_bf16_to_q8_0(h_w, V, D, h_q, h_s);
            int8_t* d_q; __half* d_s;
            CHECK_CUDA(cudaMalloc(&d_q, h_q.size())); CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * 2));
            CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice));
            e4h_q8_nibble_weights_t qw;
            CHECK_CUDA(e4h_pack_q8_nibble(d_q, d_s, V, D, &qw, 0));
            e4h_rad_mode_t rmode = use_l1_no_res ? E4H_RAD_L1_NO_RES_NORM : E4H_RAD_CS;
            mode_label = use_l1_no_res ? "q8_4p4_l1_no_res_norm" : "q8_4p4_cs";
            CHECK_CUDA(e4h_q8_nibble_audit_bounds(&qw, d_H, eval_count, rmode, &aud, &wb, 0));
            e4h_free_q8_nibble(&qw); cudaFree(d_q); cudaFree(d_s);
        } else {
            std::vector<int8_t> h_q((size_t) V * D);
            std::vector<float>  h_s(V);
            if (w_fmt == "head_i8") {
                std::ifstream wf(w_path, std::ios::binary);
                wf.read((char*)h_q.data(), (std::streamsize)((size_t) V * D));
                wf.seekg((std::streamoff)((size_t) V_full * D), std::ios::beg);
                wf.read((char*)h_s.data(), (std::streamsize)((size_t) V * sizeof(float)));
            } else {
                std::vector<__nv_bfloat16> h_w((size_t) V * D);
                std::ifstream wf(w_path, std::ios::binary);
                wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));
                quantize_bf16_to_i8_row(h_w, V, D, h_q, h_s);
            }
            int8_t* d_q; float* d_s;
            CHECK_CUDA(cudaMalloc(&d_q, h_q.size())); CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * 4));
            CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * 4, cudaMemcpyHostToDevice));
            e4h_i8_peel_weights_t pw;
            CHECK_CUDA(e4h_pack_i8_peel(d_q, d_s, V, D, peel_k > 0 ? peel_idx.data() : nullptr, peel_k, &pw, 0));
            mode_label = "i8_peel" + std::to_string(peel_k);
            CHECK_CUDA(e4h_i8_peel_audit_bounds(&pw, d_H, eval_count, &aud, &wb, 0));
            e4h_free_i8_peel(&pw); cudaFree(d_q); cudaFree(d_s);
        }
        printf("[AUDIT %s | %s] rows=%lld viol=(L:%lld, U:%lld) fb=%lld min_L=%.5g (q=%d,r=%d) min_U=%.5g (q=%d,r=%d)\n",
               model_label.c_str(), mode_label.c_str(), (long long) aud.total_rows_checked,
               (long long) aud.violations_lower, (long long) aud.violations_upper, (long long) aud.fallback_queries,
               aud.min_lower_slack, aud.min_lower_query_id, aud.min_lower_row_id,
               aud.min_upper_slack, aud.min_upper_query_id, aud.min_upper_row_id);
        if (!out_json.empty()) write_audit_json(out_json, prop, model_label, mode_label, V, D, eval_count, aud);
        if (d_flush) cudaFree(d_flush);
        e4h_work_buffer_destroy(&wb); cudaFree(d_H);
        return (aud.violations_lower == 0 && aud.violations_upper == 0) ? 0 : 1;
    }

    // ========================================================================
    // MODE C: Standard Counterbalanced Benchmark (+ optional --flood-bench)
    // ========================================================================
    float *d_ref_v, *d_got_v, *d_cub_v;
    int32_t *d_ref_i, *d_got_i, *d_cub_i, *d_surv, *d_fb;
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

    double base_ms_med = 0, base_ms_p25 = 0, base_ms_p75 = 0, base_ms_p95 = 0;
    double ours_ms_med = 0, ours_ms_p25 = 0, ours_ms_p75 = 0, ours_ms_p95 = 0;
    double cub_ms_med  = 0, cub_ms_p25  = 0, cub_ms_p75  = 0, cub_ms_p95  = 0;
    double flood_ms_p50 = 0, flood_ms_p95 = 0;
    double base_bytes = 0;
    size_t persist_overhead_bytes = 0;
    size_t temp_pack_bytes = 0;
    std::string dispatch_mode = "";
    int32_t bit_mismatches = 0;
    int32_t cublas_id_mismatches = 0;
    int32_t total_eval_tokens = n_batches * M;
    int32_t total_fallbacks = 0;
    std::vector<double> surv_list;
    std::vector<PairTiming> pair_log;
    std::vector<CublasDiff> cub_diffs;

    if (path_mode == "bf16") {
        std::vector<__nv_bfloat16> h_w((size_t) V * D);
        std::ifstream wf(w_path, std::ios::binary);
        if (!wf) { fprintf(stderr, "Cannot open weights: %s\n", w_path.c_str()); return 1; }
        wf.read((char*)h_w.data(), (std::streamsize)(h_w.size() * sizeof(__nv_bfloat16)));

        __nv_bfloat16* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        e4h_bf16_q4_weights_t qw;
        CHECK_CUDA(e4h_pack_bf16_q4_ex(d_w, V, D, q4_enc, &qw, 0));

        __nv_bfloat16* d_H_bf16 = nullptr;
        if (compare_cublas) {
            std::vector<__nv_bfloat16> h_x_bf16((size_t) eval_count * D);
            for (size_t i = 0; i < h_x_bf16.size(); ++i) h_x_bf16[i] = __float2bfloat16(H_all[(size_t) eval_start * D + i]);
            CHECK_CUDA(cudaMalloc(&d_H_bf16, h_x_bf16.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_H_bf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }

        e4h_q4_mode_t qmode = use_fp32_q4 ? E4H_Q4_FP32 : E4H_Q4_DP4A;
        dispatch_mode = use_fp32_q4 ? "k_q4_screen_fp32_m1" : "k_q4_screen_dp4a";
        base_bytes = (double) V * D * 2.0;
        persist_overhead_bytes = (size_t) V * (D / 2) + (size_t) V * (D / 32) * 2 + (size_t) V * 8;
        temp_pack_bytes = sizeof(int32_t);

        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
            if (compare_cublas) {
                const __nv_bfloat16* dxb = d_H_bf16 + (size_t) b * M * D;
                CHECK_CUDA(e4h_bf16_cublas_baseline(cublas, d_w, dxb, V, D, M, K, d_cub_v, d_cub_i, &wb, 0));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rv(M * K), gv(M * K), cv(M * K);
            std::vector<int32_t> ri(M * K), gi(M * K), ci(M * K), sv(M), fb(M);
            CHECK_CUDA(cudaMemcpy(rv.data(), d_ref_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), d_got_v, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ri.data(), d_ref_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gi.data(), d_got_i, M * K * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sv.data(), d_surv,  M * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fb.data(), d_fb,    M * 4, cudaMemcpyDeviceToHost));
            if (compare_cublas) {
                CHECK_CUDA(cudaMemcpy(ci.data(), d_cub_i, M * K * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(cv.data(), d_cub_v, M * K * 4, cudaMemcpyDeviceToHost));
            }

            for (int m = 0; m < M; ++m) {
                if (fb[m] != 0) total_fallbacks++;
                else surv_list.push_back((double) sv[m]);
                for (int k = 0; k < K; ++k) {
                    int idx = m * K + k;
                    if (ri[idx] != gi[idx] || !float_bits_eq(rv[idx], gv[idx])) bit_mismatches++;
                    if (compare_cublas && ci[idx] != gi[idx]) {
                        cublas_id_mismatches++;
                        if (cub_diffs.size() < 64) {
                            cub_diffs.push_back({eval_start + b * M + m, k, gi[idx], gv[idx], ci[idx], cv[idx]});
                        }
                    }
                }
            }
        }

        for (int w = 0; w < warmup; ++w) {
            const float* dx = d_H + (size_t)(w % n_batches) * M * D;
            CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
            if (compare_cublas) {
                const __nv_bfloat16* dxb = d_H_bf16 + (size_t)(w % n_batches) * M * D;
                CHECK_CUDA(e4h_bf16_cublas_baseline(cublas, d_w, dxb, V, D, M, K, d_cub_v, d_cub_i, &wb, 0));
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_base, t_ours, t_cub;
        const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            const __nv_bfloat16* dxb = compare_cublas ? (d_H_bf16 + (size_t) b * M * D) : nullptr;
            double m_base = 0, m_ours = 0, m_cub = 0;
            auto run_base = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_exact_baseline(d_w, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_base = ms; t_base.push_back(ms);
            };
            auto run_ours = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_q4_forward(&qw, dx, M, K, qmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_ours = ms; t_ours.push_back(ms);
            };
            auto run_cub = [&]() {
                if (!compare_cublas) return;
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_cublas_baseline(cublas, d_w, dxb, V, D, M, K, d_cub_v, d_cub_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_cub = ms; t_cub.push_back(ms);
            };
            const int* ord = perms[p % 6];
            for (int s = 0; s < 3; ++s) {
                if (ord[s] == 0) run_base();
                else if (ord[s] == 1) run_ours();
                else run_cub();
            }
            pair_log.push_back({p, b, p % 6, m_base, m_ours, m_cub});
        }
        base_ms_med = percentile(t_base, 50); base_ms_p25 = percentile(t_base, 25); base_ms_p75 = percentile(t_base, 75); base_ms_p95 = percentile(t_base, 95);
        ours_ms_med = percentile(t_ours, 50); ours_ms_p25 = percentile(t_ours, 25); ours_ms_p75 = percentile(t_ours, 75); ours_ms_p95 = percentile(t_ours, 95);
        if (compare_cublas) {
            cub_ms_med = percentile(t_cub, 50); cub_ms_p25 = percentile(t_cub, 25); cub_ms_p75 = percentile(t_cub, 75); cub_ms_p95 = percentile(t_cub, 95);
        }

        if (flood_bench) {
            // Explicitly time flooded/overflowing queries (x = 0 -> all V rows survive -> full filter scan + fallback!)
            float* d_xz = nullptr;
            CHECK_CUDA(cudaMalloc(&d_xz, (size_t) M * D * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_xz, 0, (size_t) M * D * sizeof(float)));
            std::vector<double> t_fl;
            for (int p = 0; p < pairs; ++p) {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_bf16_q4_forward(&qw, d_xz, M, K, qmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                t_fl.push_back(ms);
            }
            flood_ms_p50 = percentile(t_fl, 50);
            flood_ms_p95 = percentile(t_fl, 95);
            cudaFree(d_xz);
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

        e4h_rad_mode_t rmode = use_l1_no_res ? E4H_RAD_L1_NO_RES_NORM : E4H_RAD_CS;
        dispatch_mode = use_l1_no_res ? "k_q8_nibble_screen_dp4a_l1" : "k_q8_nibble_screen_dp4a_cs";
        base_bytes = (double) V * ((double) D + (double)(D / 32) * 2.0);
        persist_overhead_bytes = (size_t) V * 8; // 0 extra weight-plane bytes + 8V norms (r_tilde + w_hat_norm)
        temp_pack_bytes = h_q.size() + h_s.size() * sizeof(__half);

        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_q8_nibble_forward(&qw, dx, M, K, rmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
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
            CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_q8_nibble_forward(&qw, dx, M, K, rmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_base, t_ours;
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            double m_base = 0, m_ours = 0;
            auto run_base = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_q8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_base = ms; t_base.push_back(ms);
            };
            auto run_ours = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_q8_nibble_forward(&qw, dx, M, K, rmode, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_ours = ms; t_ours.push_back(ms);
            };
            if ((p & 1) == 0) { run_base(); run_ours(); }
            else              { run_ours(); run_base(); }
            pair_log.push_back({p, b, p & 1, m_base, m_ours, 0.0});
        }
        base_ms_med = percentile(t_base, 50); base_ms_p25 = percentile(t_base, 25); base_ms_p75 = percentile(t_base, 75); base_ms_p95 = percentile(t_base, 95);
        ours_ms_med = percentile(t_ours, 50); ours_ms_p25 = percentile(t_ours, 25); ours_ms_p75 = percentile(t_ours, 75); ours_ms_p95 = percentile(t_ours, 95);

        e4h_free_q8_nibble(&qw);
        cudaFree(d_q); cudaFree(d_s);
    } else if (path_mode == "i8") {
        std::vector<int8_t> h_q((size_t) V * D);
        std::vector<float>  h_s(V);
        if (w_fmt == "head_i8") {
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

        dispatch_mode = "k_i8_peel_screen_dp4a";
        base_bytes = (double) V * ((double) D + 4.0);
        // Exact persistent overhead: (peel_k/2)*V peel_lo + 12*V norms + D mask + 4*peel_k idx
        persist_overhead_bytes = (size_t) V * (peel_k / 2) + (size_t) V * 12 + (size_t) D + (size_t) peel_k * 4;
        temp_pack_bytes = h_q.size() + h_s.size() * sizeof(float);

        for (int b = 0; b < n_batches; ++b) {
            const float* dx = d_H + (size_t) b * M * D;
            CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, M, K, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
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
            CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
            CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, M, K, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
            if (compare_cublas) {
                CHECK_CUDA(e4h_i8_cublas_tc_baseline(cublas, d_q, d_s, d_H_i8 + (size_t) b * M * D,
                                                     d_H_i8_sc + (size_t) b * M, V, D, M, K,
                                                     d_cub_v, d_cub_i, &wb, 0));
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<double> t_base, t_ours, t_cub;
        const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < pairs; ++p) {
            int b = (pairs > 1 && n_batches > 1) ? ((p * n_batches) / pairs) % n_batches : (p % n_batches);
            const float* dx = d_H + (size_t) b * M * D;
            double m_base = 0, m_ours = 0, m_cub = 0;
            auto run_base = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_exact_baseline(d_q, d_s, dx, V, D, M, K, d_ref_v, d_ref_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_base = ms; t_base.push_back(ms);
            };
            auto run_ours = [&]() {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_peel_forward(&pw, dx, M, K, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_ours = ms; t_ours.push_back(ms);
            };
            auto run_cub = [&]() {
                if (!compare_cublas) return;
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_cublas_tc_baseline(cublas, d_q, d_s, d_H_i8 + (size_t) b * M * D,
                                                     d_H_i8_sc + (size_t) b * M, V, D, M, K,
                                                     d_cub_v, d_cub_i, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                m_cub = ms; t_cub.push_back(ms);
            };
            const int* ord = perms[p % 6];
            for (int s = 0; s < 3; ++s) {
                if (ord[s] == 0) run_base();
                else if (ord[s] == 1) run_ours();
                else run_cub();
            }
            pair_log.push_back({p, b, p % 6, m_base, m_ours, m_cub});
        }
        base_ms_med = percentile(t_base, 50); base_ms_p25 = percentile(t_base, 25); base_ms_p75 = percentile(t_base, 75); base_ms_p95 = percentile(t_base, 95);
        ours_ms_med = percentile(t_ours, 50); ours_ms_p25 = percentile(t_ours, 25); ours_ms_p75 = percentile(t_ours, 75); ours_ms_p95 = percentile(t_ours, 95);
        if (compare_cublas) {
            cub_ms_med = percentile(t_cub, 50); cub_ms_p25 = percentile(t_cub, 25); cub_ms_p75 = percentile(t_cub, 75); cub_ms_p95 = percentile(t_cub, 95);
        }

        if (flood_bench) {
            float* d_xz = nullptr;
            CHECK_CUDA(cudaMalloc(&d_xz, (size_t) M * D * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_xz, 0, (size_t) M * D * sizeof(float)));
            std::vector<double> t_fl;
            for (int p = 0; p < pairs; ++p) {
                flush_l2();
                CHECK_CUDA(cudaEventRecord(ev0));
                CHECK_CUDA(e4h_i8_peel_forward(&pw, d_xz, M, K, use_exact_leader, d_got_v, d_got_i, d_surv, d_fb, &wb, 0));
                CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                t_fl.push_back(ms);
            }
            flood_ms_p50 = percentile(t_fl, 50);
            flood_ms_p95 = percentile(t_fl, 95);
            cudaFree(d_xz);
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
    double persist_overhead_pct = 100.0 * (double) persist_overhead_bytes / base_bytes;

    double surv_p50 = percentile(surv_list, 50);
    double surv_p90 = percentile(surv_list, 90);
    double surv_p99 = percentile(surv_list, 99);
    double surv_max = surv_list.empty() ? 0.0 : *std::max_element(surv_list.begin(), surv_list.end());

    printf("[%s | %s sm_%d%d] path=%s V=%d D=%d M=%d K=%d peel=%d eval=[%d,%d) | base=%.3fms cub=%.3fms ours=%.3fms | spd_cust=%.2fx spd_cub=%.2fx | surv_p50=%.0f fb=%d mm=%d/%d cub_mm=%d\n",
           model_label.c_str(), prop.name, prop.major, prop.minor,
           path_mode.c_str(), V, D, M, K, peel_k, eval_start, eval_start + eval_count,
           base_ms_med, cub_ms_med, ours_ms_med,
           speedup_custom, speedup_cublas, surv_p50,
           total_fallbacks, bit_mismatches, total_eval_tokens * K, cublas_id_mismatches);

    if (!out_json.empty()) {
        FILE* jf = fopen(out_json.c_str(), "w");
        if (!jf) { fprintf(stderr, "Cannot open out_json: %s\n", out_json.c_str()); return 1; }
        std::string variant_str =
            (path_mode == "bf16") ? (std::string("q4_g32_") + encoder_str + "_" + (use_fp32_q4 ? "fp32" : "dp4a")) :
            (path_mode == "q8")   ? (use_l1_no_res ? "q8_0_4p4_l1_no_res_norm" : "q8_0_4p4_cs") :
                                    ("i8_4p4_peel" + std::to_string(peel_k));
        fprintf(jf, "{\n");
        fprintf(jf, "  \"gpu\": \"%s\", \"sm\": \"sm_%d%d\",\n", prop.name, prop.major, prop.minor);
        fprintf(jf, "  \"build_flags\": \"%s\", \"nvcc_version\": %d,\n",
                json_escape(e4h_build_flags()).c_str(), e4h_cuda_compiler_version());
        fprintf(jf, "  \"model\": \"%s\", \"path\": \"%s\", \"variant\": \"%s\", \"dispatch_mode\": \"%s\",\n",
                model_label.c_str(), path_mode.c_str(), variant_str.c_str(), dispatch_mode.c_str());
        fprintf(jf, "  \"V\": %d, \"V_full\": %d, \"D\": %d, \"M\": %d, \"K\": %d, \"peel_k\": %d,\n",
                V, V_full, D, M, K, peel_k);
        fprintf(jf, "  \"pairs\": %d, \"warmup\": %d, \"flush_l2_mb\": %d, \"max_cand\": %d, \"slice_policy\": \"%s\",\n",
                pairs, warmup, flush_l2_mb, max_cand, (V < V_full) ? "fixed_prefix" : "full_vocab");
        fprintf(jf, "  \"eval_range\": [%d, %d], \"calib_count\": %d, \"eval_tokens\": %d,\n",
                eval_start, eval_start + eval_count, calib_count, total_eval_tokens);
        fprintf(jf, "  \"x_bf16_roundtrip\": {\"exact_pct\": %.4f, \"max_abs_diff\": %.9g},\n",
                x_bf16_exact_pct, x_rt_max_abs);
        fprintf(jf, "  \"memory_bytes\": {\"base_weights\": %.0f, \"persistent_overhead\": %zu, \"persistent_overhead_pct\": %.4f, \"temp_packing\": %zu, \"workspace\": %zu},\n",
                base_bytes, persist_overhead_bytes, persist_overhead_pct, temp_pack_bytes, e4h_work_buffer_bytes(&wb));
        fprintf(jf, "  \"baseline_custom_ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"p95\": %.4f, \"bw_gbs\": %.2f},\n",
                base_ms_med, base_ms_p25, base_ms_p75, base_ms_p95, base_bw);
        fprintf(jf, "  \"baseline_cublas_ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"p95\": %.4f, \"bw_gbs\": %.2f},\n",
                cub_ms_med, cub_ms_p25, cub_ms_p75, cub_ms_p95, cub_bw);
        fprintf(jf, "  \"ours_ms\": {\"p50\": %.4f, \"p25\": %.4f, \"p75\": %.4f, \"p95\": %.4f, \"eff_bw_gbs\": %.2f},\n",
                ours_ms_med, ours_ms_p25, ours_ms_p75, ours_ms_p95, ours_eff_bw);
        if (flood_bench) {
            fprintf(jf, "  \"flood_overflow_ms\": {\"p50\": %.4f, \"p95\": %.4f, \"ratio_vs_custom\": %.4f},\n",
                    flood_ms_p50, flood_ms_p95, base_ms_med > 0 ? flood_ms_p50 / base_ms_med : 0.0);
        }
        fprintf(jf, "  \"speedup_vs_custom\": %.4f,\n", speedup_custom);
        fprintf(jf, "  \"speedup_vs_cublas\": %.4f,\n", speedup_cublas);
        fprintf(jf, "  \"survivors_nonfallback\": {\"n\": %zu, \"p50\": %.1f, \"p50_pct\": %.4f, \"p90\": %.1f, \"p99\": %.1f, \"max\": %.1f},\n",
                surv_list.size(), surv_p50, 100.0 * surv_p50 / V, surv_p90, surv_p99, surv_max);
        fprintf(jf, "  \"fallbacks\": %d,\n", total_fallbacks);
        fprintf(jf, "  \"bit_exact_mismatches\": %d,\n", bit_mismatches);
        if (path_mode == "bf16" && compare_cublas) {
            fprintf(jf, "  \"cublas_id_mismatches\": %d,\n", cublas_id_mismatches);
            fprintf(jf, "  \"cublas_diff_details\": [");
            for (size_t i = 0; i < cub_diffs.size(); ++i) {
                const auto& d = cub_diffs[i];
                fprintf(jf, "%s{\"q\":%d,\"rank\":%d,\"custom_id\":%d,\"custom_val\":%.6f,\"cublas_id\":%d,\"cublas_val\":%.6f}",
                        i ? "," : "", d.query_id, d.rank, d.custom_id, d.custom_val, d.cublas_id, d.cublas_val);
            }
            fprintf(jf, "],\n");
        } else {
            fprintf(jf, "  \"cublas_id_mismatches\": null,\n");
        }
        fprintf(jf, "  \"pair_timings\": [");
        for (size_t i = 0; i < pair_log.size(); ++i) {
            const auto& pt = pair_log[i];
            fprintf(jf, "%s{\"r\":%d,\"b\":%d,\"perm\":%d,\"cust\":%.4f,\"ours\":%.4f,\"cub\":%.4f}",
                    i ? "," : "", pt.round, pt.batch_idx, pt.perm_id, pt.custom_ms, pt.ours_ms, pt.cublas_ms);
        }
        fprintf(jf, "]\n}\n");
        fclose(jf);
    }

    if (cublas) CHECK_CUBLAS(cublasDestroy(cublas));
    if (d_flush) cudaFree(d_flush);
    CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
    e4h_work_buffer_destroy(&wb);
    cudaFree(d_H); cudaFree(d_ref_v); cudaFree(d_got_v); cudaFree(d_cub_v);
    cudaFree(d_ref_i); cudaFree(d_got_i); cudaFree(d_cub_i); cudaFree(d_surv); cudaFree(d_fb);
    return bit_mismatches == 0 ? 0 : 1;
}

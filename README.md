# exact-4bit-lm-head

**Certified 4-Bit Screening for Bit-Exact Large-Vocabulary LM Heads on NVIDIA Blackwell GPUs (`sm_120` / `sm_121`)**

Author: **Keven Crick** · License: **Apache-2.0** (verbatim canonical `LICENSE` + `NOTICE`)

---

## Overview

Large-vocabulary autoregressive language models (`V = 200K–248K`) spend substantial memory-bandwidth time streaming the `lm_head` matrix (`921.9 MB – 1,017.1 MB` in BF16; `461.7–540.3 MB` in 8-bit) every decode step merely to return exact top-1 (greedy) or top-$K$ tokens.

Concurrent work by Brett Bonner ([`bbopen/exact-lm-head`](https://github.com/bbopen/exact-lm-head), Dec 2026) achieved exact 8-bit Cauchy–Schwarz screening on BF16 heads, but reported that 4-bit screening fails due to candidate flooding (`48.3%–90.0%` of vocabulary retained on Inkling-2-Mini, overflowing a 4,096-candidate buffer on `93.8%–100%` of rows).

This Apache-2.0 repository and accompanying paper isolate the exact mathematical cause via a **2×2 controlled ablation** on real final-layer decode hidden states from **two production-scale models** (`Qwen4-35B-A3B-Heretic`, `248,320 × 2,048`; `Inkling-2-Mini-Uncensored-Hermes`, `200,058 × 2,304`) and implement three bit-exact CUDA C++17 screening paths alongside standalone Lean 4 proofs (`proofs/ExactLeader.lean`, `41` axiom-audited theorems, `0 sorry`, `0` custom axioms):

1. **Safe Exact-Leader Seeding (`T = max(max_i L_i, s_j)`, Theorem 1):** While `bbopen/exact-lm-head` evaluates exact seeds for `K > 1`, its greedy `K = 1` screen prunes against `T_0 = max_i L_i` (`lower.amax()`), requiring a `2R` midpoint gap under equal radii. Evaluating one exact row (`4 KiB`) at `j = argmax_i m_i` and setting `T = max(T_0, s_j)` is provably never looser than `T_0` in the worst case (`R + e_j in [0, 2R]`) and collapses greedy 4-bit survivors **`88.5×–238.7×`** on grouped `Q4_0(g=32)` and Inkling per-row INT4 with **`0` missed winners** (`57.39M` `Q4_0` rows audited with **`0` interval violations**, including `Q8_1` activation quantization error).
2. **Three Hardened CUDA C++17 Paths (`csrc/`):**
   - **Path 1 (`BF16 -> Q4_0(g=32) + exact_leader`):** `+28.125%` weight-proxy bytes (`+28.32%` Qwen4 / `+28.30%` Inkling total persistent allocation including `8V` norm metadata); `M = 1, 2, 4, 8` batched weight reuse.
   - **Path 2 (`Q8_0(g=32) -> 4+4 lossless nibble-split + exact_leader`):** **`0.00%` extra weight-plane bytes** (`16B hi + 2B fp16 scale` on Stage 1, `16B lo` on Plane B; `+0.37%` Qwen4 / `+0.33%` Inkling total allocated norm metadata; L1 mode streams only `+0.18%`/`+0.16%`).
   - **Path 3 (`Per-Row INT8 -> 4+4 lossless nibble-split + Peel-k + exact_leader`, Theorem 2):** Contiguous held-out Persistent Outlier-Channel Peeling (`+1.95%` Qwen4 / `+1.73%` Inkling total persistent allocation at `Peel-64`) with full-domain binary32 pre-cancellation slack (`2e-4 * (||w|| + ||w_hi|| + ||w_lo_P||) * ||x||_full`), cutting Qwen4 per-row INT8 survival on identical held-out tokens `[64, 128)` from `6.97%` (`17,296`) to `1.01%` (`2,504.5`).
3. **Production Hardening (`36/36` Tests PASS on `sm_120` & `sm_121`):**
   - Explicit no-overflow domain guards (`|x_j| <= 1e20`, `|w_{i,j}| <= 1e4`, `D <= 8192`), full-domain `Peel-k` binary32 cancellation slack, signed-zero (`-0.0` vs `+0.0`) key canonicalization, duplicate peel-index rejection, per-call caller-owned `e4h_work_buffer_t`, and zero-host-sync device fallback.
   - Honest negative results documented: `3+5`/`2+6` bit-split cliff (`98.65%–100%` on Qwen4 per-row INT8), large-$K$ saturation, contiguous-split vs whole-prompt holdout scope for `Peel-64`, and the honest `M = 17` INT8 Tensor Core timing crossover (`0.61×` on GB10, `0.34×` on fixed-65K RTX 5070 Ti).

---

## Verified 2-Model Controlled Ablation (`K = 1`, Safe `T = max(T_0, s_j)`, 0 Missed Winners)

| Representation | Model (`V × D`) | Arm A: `Std + T_0` | **Arm B: `Std + T`** | Arm C: `Orth + T_0` | Arm D: `Orth + T` | A/B |
|---|---|---:|---:|---:|---:|---:|
| **BF16 → `Q4_0(g=32)`** | Qwen4 (`248k × 2048`, n=128) | 73.62% (182,814.5) | **0.31% (766.0)** | 73.54% (182,608.0) | 0.31% (764.5) | **238.7×** |
| **BF16 → Per-Row INT4 (sym)** | Qwen4 (`248k × 2048`, n=128) | 100.00% (248,320.0) | **16.16% (40,120.5)** | 100.00% (248,320.0) | 16.11% (40,008.0) | 6.2× |
| **`Q8_0(g=32)` → `4+4`** | Qwen4 (`248k × 2048`, n=128) | 47.71% (118,471.5) | **0.17% (425.0)** | 46.88% (116,419.0) | 0.17% (424.5) | **278.8×** |
| **Per-Row INT8 `4+4` (Peel-0)** | Qwen4 (held-out `[64,128)`) | 99.99% (248,293.0) | **6.97% (17,296.0)** | 99.99% (248,293.0) | 6.95% (17,262.5) | 14.4× |
| **Per-Row INT8 `4+4 + Peel-64`** | Qwen4 (held-out `[64,128)`) | 90.26% (224,143.0) | **1.01% (2,504.5)** | 90.05% (223,612.0) | 0.99% (2,470.5) | **89.5×** |
| **BF16 → `Q4_0(g=32)`** | Inkling (`200k × 2304`, n=128) | 0.06% (121.5) | **0.0005% (1.0)** | 0.05% (99.5) | 0.0005% (1.0) | **121.5×** |
| **BF16 → Per-Row INT4 (sym)** | Inkling (`200k × 2304`, n=128) | 94.69% (189,425.5) | **1.02% (2,037.0)** | 93.69% (187,431.0) | 1.00% (1,998.0) | **93.0×** |
| **BF16 → Per-Row INT4 (asym)** | Inkling (`200k × 2304`, n=128) | 47.10% (94,233.0) | **0.53% (1,064.5)** | 36.15% (72,324.0) | 0.51% (1,012.0) | **88.5×** |
| **`Q8_0(g=32)` → `4+4`** | Inkling (`200k × 2304`, n=128) | 0.03% (69.0) | **0.001% (2.0)** | 0.02% (49.5) | 0.001% (2.0) | 34.5× |
| **Per-Row INT8 `4+4` (Peel-0)** | Inkling (held-out `[64,128)`) | 72.17% (144,387.5) | **0.84% (1,670.5)** | 69.43% (138,907.5) | 0.83% (1,659.0) | 86.4× |
| **Per-Row INT8 `4+4 + Peel-64`** | Inkling (held-out `[64,128)`) | 49.82% (99,672.0) | **0.68% (1,359.5)** | 46.55% (93,128.0) | 0.67% (1,335.5) | 73.3× |

---

## Verified 6-Permutation Counterbalanced Hardware Benchmarks (24 Pairs, `0` Bit-Exact Mismatches)

| GPU & Policy | Path & Config | Alloc. Δ | Baseline (ms) | **Ours (ms)** | Speedup | Dense-Equiv. BW |
|---|---|---:|---:|---:|---:|---:|
| **GB10 (`sm_121`, 273 GB/s spec)**, Qwen4 `248k×2048` full | Path 1 BF16→Q4 (`M=1`, fp32 / dp4a) | +28.32% | 6.289 / 6.776 cuB | **1.565 / 1.642** | **4.02× / 4.13×** | 650.1 / 619.5 GB/s |
| **GB10 (`sm_121`)**, Qwen4 `248k×2048` full | Path 1 BF16→Q4 (`M=4 / M=8`, dp4a) | +28.32% | 5.362 / 5.251 cuB | **1.772 / 1.839** | **3.03× / 2.86×** | 574.0 / 553.2 GB/s |
| **GB10 (`sm_121`)**, Inkling `200k×2304` full | Path 1 BF16→Q4 (`M=1 / M=8`, dp4a) | +28.30% | 4.444 / 4.508 cuB | **1.373 / 1.496** | **3.24× / 3.01×** | 671.5 / 616.0 GB/s |
| **GB10 (`sm_121`)**, Qwen4 `248k×2048` full | Path 2 Q8_0 `4+4` (`M=1`, L1 / CS) | +0.37% | 2.481 / 2.607 cust | **1.520 / 1.599** | **1.63× / 1.63×** | 355.4 / 337.9 GB/s |
| **GB10 (`sm_121`)**, Inkling `200k×2304` full | Path 2 Q8_0 `4+4` (`M=1`, L1 / CS) | +0.33% | 2.252 / 2.364 cust | **1.369 / 1.447** | **1.65× / 1.63×** | 357.8 / 338.5 GB/s |
| **GB10 (`sm_121`)**, Qwen4 `248k×2048` full | Path 3 INT8 `Peel-64` (`M=1`) | +1.95% | 2.546 cuB / 2.347 cust | **1.401** | **1.82× / 1.68×** | 363.8 GB/s |
| **GB10 (`sm_121`)**, Inkling `200k×2304` full | Path 3 INT8 `Peel-64` (`M=1`) | +1.73% | 2.230 cuB / 2.043 cust | **1.204** | **1.85× / 1.70×** | 383.5 GB/s |
| **RTX 5070 Ti (`sm_120`, 896 GB/s)**, Inkling `65k×2304` fixed prefix | Path 1 BF16→Q4 (`M=1`, dp4a) | +28.30% | 0.420 cuB / 0.383 cust | **0.164** | **2.56× / 2.34×** | 1,843.2 GB/s |
| **RTX 5070 Ti (`sm_120`)**, Inkling `65k×2304` fixed prefix | Path 2 Q8_0 / Path 3 `Peel-64` (`M=1`) | +0.33% / +1.73% | 0.213 cust / 0.229 cuB | **0.164 / 0.166** | **1.30× / 1.38×** | 979.2 / 911.8 GB/s |
| **RTX 5070 Ti (`sm_120`)**, Qwen4 `head_i8` `65k×2048` fixed prefix | Path 3 `Peel-64` (`M=1 / M=4`) | +1.95% | 0.209 / 0.213 cuB | **0.157 / 0.199** | **1.33× / 1.07×** | 858.4 / 677.0 GB/s |
| **RTX 5070 Ti (`sm_120`)**, Qwen4 `head_i8` `65k×2048` fixed prefix | Path 3 `Peel-64` (`M=17`, crossover) | +1.95% | **0.221 cuB INT8** | 0.641 | **0.34×** *(use TC)* | 209.8 GB/s |

*RTX 5070 Ti runs use a fixed, query-independent `65,536`-row prefix with a `64 MiB` L2 eviction pass to maintain a `>=128 MiB` co-resident VRAM safety floor and are never extrapolated to `248,320` rows. `cuBLAS` INT8 timings use per-token INT8 activations (timing crossover reference, not bit-identical to FP32-$x$ reference).*

---

## Quickstart & Reproduction

```bash
# Build library, run all 36 CUDA unit/adversarial tests, verify Python sanitization/ABI, and replot figures
bash scripts/reproduce.sh

# Verify standalone Lean 4 abstract proofs (Lean 4.36+, zero Mathlib)
lean proofs/ExactLeader.lean
```

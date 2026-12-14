# exact-4bit-lm-head

> [!WARNING]
> **Correctness notice · v1.0.0 · December 14, 2026**
>
> Avoid the optional `E4H_ENC_GGML_Q4_0` encoder for exact screening in v1.0.0. When opposite-sign weights tie for the largest magnitude in a group, some lanes can use a different scale from the one stored. The resulting error bound can discard the true winner. On a constructed two-row input on NVIDIA GB10, the released code returned row 1 (score 0.5) instead of row 0 (score 1.0) in both FP32 and DP4A screening.
>
> **If you used that encoder:** do not reuse its cached codes, scales or bounds. Use dense reference scoring or repack from the original BF16 weights with the default `E4H_ENC_ABSMAX_DIV7` encoder. A runtime update alone cannot repair an old pack.
>
> The default passed the targeted GB10 tie checks. An unreleased fix passed those checks and four GB10 fixture audits (both encoders × both modes; 131,072 row-query checks each, no interval violations or fallbacks). These results do not establish general correctness. Real-workload prevalence, the corrected full regression suite, real-weight re-audits and RTX 5070 Ti confirmation remain unverified. The original benchmarks and proof are historical; the selection theorem assumes valid bounds.

**Certified 4-Bit Screening for Bit-Exact Large-Vocabulary LM Heads on NVIDIA Blackwell GPUs (`sm_120` / `sm_121`)**

Author: **Keven Crick** · License: **Apache-2.0** (verbatim canonical `LICENSE` + `NOTICE`) · Repository: [`github.com/Keven-Crick/exact-4bit-lm-head`](https://github.com/Keven-Crick/exact-4bit-lm-head) · Paper PDF: [`v1.0.0` Release](https://github.com/Keven-Crick/exact-4bit-lm-head/releases/download/v1.0.0/Exact-4Bit-LM-Head-Keven-Crick.pdf)

---

## Overview

Large-vocabulary autoregressive language models (`V = 200K–248K`) spend substantial memory-bandwidth time streaming the unembedding matrix (`921.9 MB – 1,017.1 MB` in BF16; `461.7–540.3 MB` in 8-bit) every decode step merely to return exact top-1 (greedy) or top-$K$ tokens.

Recent systems ([SpecPilot](https://arxiv.org/pdf/2611.02501), Triton INT8 certified LM head on H100; [`bbopen/exact-lm-head`](https://github.com/bbopen/exact-lm-head), CUDA INT8 certified LM head on GB10) demonstrated exact 8-bit Cauchy–Schwarz screening on BF16 heads, building on exact inner-product pruning foundations such as [FEXIPRO (SIGMOD 2017)](https://doi.org/10.1145/3035918.3064009). Under its greedy per-row INT4 configuration, `exact-lm-head` observed candidate flooding (`48.3%–90.0%` vocabulary retained on Inkling-2-Mini, with `93.8%–100%` query overflow frequency against a 4,096-candidate buffer).

This Apache-2.0 repository (`v3.1`) and accompanying paper isolate why greedy 4-bit screening flooded, verify a complete finite-precision binary32 rounding proof, and provide a race-free CUDA C++17 library alongside standalone Lean 4 proofs (`proofs/ExactLeader.lean`, `41` axiom-audited theorems, `0 sorry`, `0` custom axioms, exact SHA-256 `c20eefca32a23a20be2c5f7d85873cf355508d83bc551f27f70cdb9538e74e5b` matching `proofs/verify.log`):

1. **Controlled `238.7×` Candidate Collapse & `0.626%` Oracle-Gap Diagnostic:** On 128 captured `Qwen4-35B-A3B-Heretic` (`248,320 × 2,048`) states under a fixed group-of-32 symmetric INT4 proxy (`d = fp16(amax/7)`, Q4_0-style nibble layout), evaluating a single exact leader row (`4 KiB`) and pruning against the safe threshold `T = max(max_i L_i, s_j)` reduces median candidates from `182,814.5` to `766.0` (`238.7×`, `0/128` missed winners) — within **`7.98` rows (`0.626%`)** of the fixed-bound offline oracle floor (`1,275.48` vs `1,283.47` mean rows; `0.016` rows / `0.007%` on `Inkling-2-Mini`, `200,058 × 2,304`).
2. **Race-Free CUDA C++17 Kernels (`csrc/`) & `860.9M`-Row Live CUDA Bounds Audit:**
   - **Path 1 (`BF16 -> group-32 INT4 + exact_leader`):** Use `E4H_ENC_ABSMAX_DIV7` (`d = fp16(amax/7)`) instead of the affected optional `E4H_ENC_GGML_Q4_0` in v1.0.0. Persistent overhead: `+28.32%` Qwen4 / `+28.30%` Inkling (`288.1 MB` / `260.9 MB`). Rejects unsupported `E4H_Q4_FP32` requests with `M > 1` (`cudaErrorInvalidValue`).
   - **Matched SpecPilot-Style INT8 Screen (`csrc/path1_bf16_i8_screen.cu`):** Per-row symmetric INT8 certified BF16 screen (`+50.4%` persistent VRAM) under the identical FP32 scoring contract, filter, and exact BF16 rescoring path.
   - **Path 2 (`Q8_0(g=32) -> 4+4 lossless nibble-split`):** **`0.00%` extra weight-plane bytes** (`16B hi + 2B fp16 scale` on Stage 1, `16B lo` on Plane B), plus `8V` allocated norm bytes (`+0.37%` Qwen4 / `+0.33%` Inkling; `E4H_RAD_L1_NO_RES_NORM` skips `r_tilde` reads while retaining `w_hat_norm` for DP4A activation error).
   - **Path 3 (`Per-Row INT8 -> 4+4 + Peel-64`):** Persistent overhead `44V + D + 256` bytes (**`2.1447%`** Qwen4 full / **`1.9070%`** Inkling full; `2.1460%` / `1.9081%` on 65,536-row prefixes), with full-domain binary32 pre-cancellation slack.
   - **Historical v1.0.0 Filter & 70/70 Stress Suite (`sm_120` & `sm_121`):** `k_filter_candidates` keeps `overflow[m]` strictly `const` (read-only) across blocks; post-filter `k_finalize_stats` marks any total count outside `[K, max_cand]`. All 70 stress regressions (multi-block `cap-1/cap/cap+1`, mixed normal+overflow batch, BF16-rounded tie `(1,0)` vs `(1,2^-10)`, `K > num_seed_blocks`, `K=1/10/64`, dual-stream concurrency, flooded latency timing) pass with `0` failures.
   - **Historical v1.0.0 CUDA audit:** `860,885,760` (`860.9M`) GPU-emitted `[L_i, U_i]` rows audited across 14 live runs directly against the exact dense CUDA kernels across all 3 paths and both models — **`0` lower violations, `0` upper violations** on those inputs. The two optional-encoder runs (229,569,536 checks) are not validation of the fix. The signed-tie counterexample above was not covered.

---

## Matched 3-Way SpecPilot Comparison (GB10 `sm_121`, Randomized 24-Round, Same FP32 Contract)

**Headline Qwen4 interaction (`M=1`, cap `16,384`):** Adding one exact leader leaves SpecPilot-style INT8 unchanged (`2.228 -> 2.229 ms`, `0/512` fallbacks), while accelerating Grouped INT4 **`3.86×`** (`5.740 -> 1.488 ms`) and slashing fallbacks **`258/512 -> 1/512`**.

| Model | Config (`M`, cap) | Dense Ref (ms) | SpecPilot-INT8 `max(lb)` (`+50.4%`) | Grouped Q4 `max(lb)` (`+28.3%`) | **Ours: Grouped Q4 `exact_leader` (`+28.3%`)** | Ours vs Dense / INT8 |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 (`248K×2048`) | `M=1`, cap `4,096` | 4.254 | 2.209 (fb `0/512`) | 5.675 (fb `329/512`) | **1.419** (fb `7/512`) | **3.00× / 1.56×** |
| Qwen4 (`248K×2048`) | `M=1`, cap `16,384` | 4.350 | 2.228 (fb `0/512`) | 5.740 (fb `258/512`) | **1.488** (fb `1/512`) | **2.92× / 1.50×** |
| Qwen4 (`248K×2048`) | `M=1`, cap `32,768` | 4.499 | 2.322 (fb `0/512`) | 5.993 (fb `218/512`) | **1.546** (fb `0/512`) | **2.91× / 1.50×** |
| Qwen4 (`248K×2048`) | `M=4 / M=8`, cap `16K` | 4.511 / 8.444 | 2.423 / 2.444 (fb `0`) | 10.45 / 22.37 (fb `70`) | **1.623 / 1.684** (fb `0`) | **2.78×–5.01× / 1.49×–1.45×** |
| Inkling (`200K×2304`) | `M=1`, cap `16,384` | 3.923 | 2.041 (fb `0/512`) | 1.367 (fb `66/512`) | **1.357** (fb `0/512`) | **2.89× / 1.50×** |
| Inkling (`200K×2304`) | `M=4 / M=8`, cap `16K` | 3.845 / 7.654 | 2.174 / 2.467 (fb `0`) | 1.701 / 5.671 (fb `19`) | **1.377 / 1.573** (fb `0`) | **2.79×–4.86× / 1.58×–1.57×** |

---

## Unseen-Prompt End-to-End Autoregressive Decode (`16` Prompts × `4` Genres × `32` Steps = `512` Tok/Model)

- **Qwen4-35B-A3B-Heretic** (full 40-layer BF16 eager PyTorch + `libexact_4bit_head.so`, `0/512` token or score-bit mismatches): counterbalanced E2E TPOT **`99.19 -> 96.04 ms/tok`** (`-3.15 ms/tok`, `10.08 -> 10.41 tok/s`, `1.033×`); LM head **`4.341 -> 1.492 ms`** (`p95 = 1.577 ms`, **`2.91×`**, prompt 95% CI `[2.896×, 2.910×]`); median survivors **`25.0`** (`1/512` fallback at cap `16,384`).
- **Inkling-2-Mini** (`llama.cpp` GPU-offloaded `IQ4_XS` synced step `25.91 ms` + exact BF16 `output.weight`, `0/512` mismatches): LM head **`3.916 -> 1.353 ms`** (`p95 = 1.461 ms`, **`2.89×`**, prompt 95% CI `[2.884×, 2.906×]`); median survivors **`1.0`** (`0/512` fallbacks across all 4 genres).

---

## Honest Operational Boundaries

- **Flooded / overflowing queries:** Full-scan filter + dense fallback costs **`1.35×–1.36×`** dense latency on Path 1 and **`1.57×–1.75×`** on Path 3.
- **Separate arithmetic contracts:** `cuBLAS` BF16 casts FP32 activations to BF16 (`100%` exact on Qwen4 PyTorch states, `0%` exact on Inkling `llama.cpp` FP32 states, explaining `18` ranked-ID swaps across `9` Inkling `K=10` queries with tight logit margins down to `0.00046`, vs `0/1,280` mismatches against the exact FP32-input dense reference).
- **Large-$K$ and $M=17$ INT8 TC crossover:** Certified 4-bit screening targets $K=1$ and small-$K$; at $M=17$, `cuBLAS` INT8 TC outperforms Path 3 `Peel-64` (`0.64×` GB10, `0.42×` RTX 5070 Ti 65K prefix).

---

## Quickstart & Full Reproduction

```bash
# Runs clean build, 70 CUDA stress tests, live CUDA bounds audit + 3-way SpecPilot check
# on the shipped 2.1 MB redistributable fixture (tests/fixture/), Lean SHA-256/replay check,
# Python ABI/sanitization tests, and fresh vector figure regeneration:
bash scripts/reproduce.sh

# Verify standalone Lean 4.36.0 abstract proofs (pure Init, zero Mathlib):
lean proofs/ExactLeader.lean

# Re-run exhaustive 57.39M / 229.57M simulation & encoder audit against local BF16 weights:
python3 scripts/audit_57m_simulation.py --help
```

Frozen model tensor SHA-256 hashes, prompt IDs (`benchmarks/unseen_prompts.json`), random seeds, and exact `nvcc` build flags are recorded in `benchmarks/MANIFEST.json`.

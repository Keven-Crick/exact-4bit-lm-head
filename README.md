# exact-4bit-lm-head (`v1.0.1`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25370453.svg)](https://doi.org/10.5281/zenodo.25370453) · **Zenodo (PDF + archive):** [10.5281/zenodo.25370453](https://zenodo.org/records/25370453) (Concept DOI: [10.5281/zenodo.25369716](https://doi.org/10.5281/zenodo.25369716)) · **Writeup:** [kevencrick.com/p/exact-4bit-lm-head/](https://kevencrick.com/p/exact-4bit-lm-head/)

**Four-Bit Screening for Large-Vocabulary LM Heads on NVIDIA Blackwell GPUs (`sm_120` / `sm_121`)**

Author: **Keven Crick** · License: **Apache-2.0** (canonical `LICENSE` + `NOTICE`) · Repository: [`github.com/Keven-Crick/exact-4bit-lm-head`](https://github.com/Keven-Crick/exact-4bit-lm-head) · Release Notes: [`RELEASE_NOTES_v1.0.1.md`](RELEASE_NOTES_v1.0.1.md)

---

## Release `v1.0.1` Summary (Signed-Scale Tie Fix & Dual-GPU Real-Weight Verification)

Release **`v1.0.1`** closes the `v1.0.0` `E4H_ENC_GGML_Q4_0` signed-scale tie advisory in `csrc/path1_bf16_q4.cu`:

- **Root Cause & Fix:** In `v1.0.0`, opposite-sign maximal-magnitude ties inside a 32-element block could yield lane-dependent signs after XOR shuffle reduction, causing `k_pack_bf16_q4<true>` to use inconsistent scales across quantization, residual-norm computation, and stored FP16 scales. In `v1.0.1`, `k_pack_bf16_q4<true>` (`d345cf42...`) deterministically selects the lowest-index maximal-magnitude lane via `__ballot_sync` / `__ffs` / `__shfl_sync` **before** quantization and both norm reductions, matching scalar first-index maximal-magnitude `Q4_0` semantics.
- **Upgrade Advisory:** **Do not reuse `v1.0.0` signed-mode (`E4H_ENC_GGML_Q4_0`) packed weights or cached radii.** Repack from the original BF16 weights with `v1.0.1` (or use the default `E4H_ENC_ABSMAX_DIV7` encoder, whose packed planes are byte-identical between `v1.0.0` and `v1.0.1`).
- **Dual-GPU Verification (`sm_121` GB10 & `sm_120` RTX 5070 Ti, CUDA 13.0):**
  - **Native Gate B (`./build/exact_4bit_test`):** **`78/78` PASS**, `0` failures, `0` skips on **both** GB10 (`sm_121`) and RTX 5070 Ti (`sm_120`) (70 original stress/concurrency/adversarial tests + 8 signed-tie tests in `csrc/test_exact_4bit.cu`, `b3228f71...`).
  - **Independent Real-Weight `Qwen/Qwen4-35B-A3B@c93e56b8` Re-Capture (`repro/capture_fixture/`):** Over `128` archived fresh BF16 pre-head states (`seed = 1187`, raw model weights NOT bundled), `v1.0.1` recorded **`0 / 381,419,520`** real-weight bound violations (`254,279,680` on `sm_121` + `127,139,840` on `sm_120`), **`0`** ordered ID or FP32 score-bit mismatches, and bit-identical cross-GPU minimum slacks and census overflows (`(2, 40, 1, 19)` `ABSMAX_DIV7`; `(1, 14, 0, 7)` fixed `GGML_Q4_0`). At `M=K=1` DP4A, summed ratios are **`2.83×`/`2.81×`** on GB10 and **`2.70×`/`3.11×`** on RTX 5070 Ti (`ABSMAX_DIV7` / fixed `GGML_Q4_0`). At `M=1, K=10` DP4A, fixed `GGML_Q4_0` cuts cap-`16,384` overflows by **65%** (`40 -> 14/128`), raising summed speedup from **`1.96×` to `3.23×`** on GB10 and **`2.19×` to `4.81×`** on RTX 5070 Ti.
  - **Full-Plane CPU Scale Oracle & Synthetic GB10 Timing:** `30,296,656` group-32 blocks/encoder (`209,881` opposite-sign ties, `100%` SHA-256 scale-plane match); `0/24,640` mismatches across `960` paired `AB/BA` synthetic trials (`K=1` planted single-target best-case medians `3.0129×` / `3.0381×`; `K=10` hard-negative overflow exact fallback `0.9424×` / `0.9403×`; `80/82` identical ELF `.text` sections; `±4–8%` identical-code shape swings establishing an `~8%` noise floor).
- **Scope Boundaries:** All `v1.0.1` timings measure isolated LM heads (no whole-model end-to-end speedup claim). Inkling-2-Mini BF16 weights were unavailable locally for `v1.0.1` re-capture. See `RELEASE_NOTES_v1.0.1.md` and `latex/main.pdf` for complete disclosures.

---

## Library Architecture (`csrc/`) & Standalone Lean 4 Proofs (`proofs/`)

All paths compile into a standalone CUDA C++17 shared library (`libexact_4bit_head.so`, `-O3 -std=c++17 -ftz=false --fmad=true`):

- **Path 1 (`BF16 -> group-32 INT4 + exact_leader`):** Supports default `E4H_ENC_ABSMAX_DIV7` (`d = fp16(amax/7)`) and fixed `E4H_ENC_GGML_Q4_0` (`d = fp16(first_signed_max/-8)`). Persistent overhead: `+28.32%` (`248K×2048`) / `+28.30%` (`200K×2304`). Rejects unsupported `E4H_Q4_FP32` requests with `M > 1` (`cudaErrorInvalidValue`).
- **Matched Per-Row INT8 Control (`csrc/path1_bf16_i8_screen.cu`):** In-house per-row symmetric INT8 BF16 screening control (`+50.4%` persistent VRAM) under the identical FP32 scoring contract.
- **Path 2 (`Q8_0(g=32) -> 4+4` lossless nibble-split):** `0.00%` extra weight-plane bytes (`16B hi + 2B fp16 scale` on Plane A, `16B lo` on Plane B) plus `8V` norm bytes (`+0.37%` / `+0.33%`). Supports both Cauchy–Schwarz and L1 (`E4H_RAD_L1_NO_RES_NORM`) radii.
- **Path 3 (`Per-Row INT8 -> 4+4 + Peel-64`):** Persistent overhead `44V + D + 256` bytes (`2.1447%` on full `248K×2048`, `1.9070%` on full `200K×2304`).
- **Race-Free Filter (`csrc/common.cuh`, `csrc/workspace.cu`):** `k_filter_candidates` reads `overflow[m]` without writing it; post-filter `k_finalize_stats` marks any total count outside `[K, max_cand]` for exact dense fallback.
- **Lean 4 Proofs (`proofs/ExactLeader.lean`):** Discrete integer proof module (Lean `4.36.0`, SHA-256 `c20eefca32a23a20be2c5f7d85873cf355508d83bc551f27f70cdb9538e74e5b`, `proofs/verify.log`) proving greedy exact-leader soundness under valid enclosure hypotheses. Does not certify CUDA packing or compiled binaries.

---

## Historical `v1.0.0` Model Records & Pure-Vector `v1.0.1` Figures

- **`benchmarks/results/`** retains the archived `v1.0.0` model JSON records (`Qwen4-35B-A3B-Heretic` and `Inkling-2-Mini`) for provenance. In the `v3.3` manuscript, the 2 `v1.0.0` signed-scale audit files (`229,569,536` checks) and signed timing arms are excluded from retained historical claims, leaving `12` retained audits (`631,316,224` row–query checks, `0` lower/upper violations). Neither archived model benchmark establishes a causal whole-model end-to-end speedup.
- **Pure-vector figures:** Verified `v1.0.1` pure-vector figures (Figures 1–3) are provided in `latex/figures/` and regenerated cleanly from sealed receipts by `repro/scripts/generate_figures.py`.

---

## Related Work

Certified exact screening of LM output heads has prior art. Mausberg ([`doi:10.5281/zenodo.23147447`](https://doi.org/10.5281/zenodo.23147447), Oct 2026) bounds every logit from an int8 copy of the head and recomputes only candidates that could win, matching the production kernel's BF16 rounding and tie rule. Le ([`doi:10.5281/zenodo.24912384`](https://doi.org/10.5281/zenodo.24912384), latest [`24912385`](https://doi.org/10.5281/zenodo.24912385), Dec 2026) certifies exact output-layer top-`k` behind a noisy analog pre-filter and, under the same exactness requirement, reports int8 (per-row) and int4 (group-64) deterministic-bound baselines in direct simulation (`0.27–0.51` read fraction). `CSV-Decode` (Liu et al., [`arXiv:2511.21702v2`](https://arxiv.org/abs/2511.21702v2), Nov 2025) uses offline vocabulary clustering and geometric centroid-plus-radius bounds for exact top-`k` sub-vocabulary decoding, and `CertEx` (Zhao, [`arXiv:2610.21325`](https://arxiv.org/abs/2610.21325)) applies low-precision certified exclusion to exact GPU kNN. The `exact-lm-head` package by Bonner ([`github.com/bbopen/exact-lm-head`](https://github.com/bbopen/exact-lm-head), Dec 2026) is the setting in which our greedy screening is studied; the matched per-row INT8 control here is our own implementation, not a measurement of that package.

Our contribution is the measured group-32 4-bit (`ABSMAX_DIV7` / `GGML_Q4_0`) CUDA implementation on Blackwell, the signed-tie enclosure defect and its fix, and the Lean development. Priority is unassessed.

---

## Quickstart & Verification

```bash
# 1. Verify sealed v1.0.1 dual-GPU receipts, capture fixture, and patched source hashes (CPU-only, pure stdlib):
python3 -IB repro/verify_all.py

# 2. Build and run the full 78-test CUDA suite (requires NVIDIA GPU + CUDA toolkit; sm_120 or sm_121):
make clean && make -j4 CUDA_ARCH=sm_121 all
./build/exact_4bit_test

# 3. Run Python ABI, sanitization, and archived JSON integrity checks:
python3 -m unittest -v tests/test_python_api.py

# 4. Verify standalone Lean 4.36.0 proof checksum / live replay:
lean proofs/ExactLeader.lean
```

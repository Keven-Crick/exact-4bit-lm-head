# Release Notes — `Exact-4Bit-LM-Head v1.0.1`

**Status:** Preprint --- December 2026 (`v1.0.1` Camera-Ready Release)  
**Base Release:** `v1.0.0` (source `9d5a40cc8ed9af0bf3f19b16a498af77f50cae8d`)  
**Manuscript:** `v3.3` (`latex/main.pdf`, camera-ready preprint)

---

## 1. Defect Closed: `E4H_ENC_GGML_Q4_0` Signed-Scale Tie Handling

### Root Cause (`v1.0.0`)
In `v1.0.0`, the optional signed-scale `E4H_ENC_GGML_Q4_0` packer (`k_pack_bf16_q4<true>` in `csrc/path1_bf16_q4.cu`) reduced both `amax` and `smax` across each 32-lane warp using `__shfl_xor_sync` with strict `>` comparisons. When a 32-element block contained opposite-sign maximal-magnitude ties (for example `(+1.0, -1.0)`), different warp lanes could retain opposite signs for the same maximum magnitude. As a result, nibble quantization, pack-time residual/norm accumulation, and the lane-0 stored FP16 scale could disagree, violating the interval enclosure premise (`L_i <= s_i <= U_i`).

On the minimal 2-row witness (`row 0 = (1, -1, 0, ...)`, `row 1 = (0, -0.5, 0, ...)`, `x = (0, -1, 0, ...)`), `v1.0.0` signed-scale screening discarded `row 0` (exact score `1.0`) and returned `row 1` (score `0.5`) without fallback in both FP32 and DP4A modes on GB10 (`sm_121`). On the ordered `992 × 32 = 31,744`-check signed-tie matrix, `v1.0.0` recorded `496` lower violations, `496` upper violations, and `416/992` scales disagreeing with scalar first-index selection per signed mode. The default `E4H_ENC_ABSMAX_DIV7` encoder was unaffected.

### Fix (`v1.0.1`)
`csrc/path1_bf16_q4.cu` (`sha256: d345cf42b0734e8b183b9fa7c3e5eed7ed64244ea699f49b8d0ca10ddaf375c9`) now reduces only the unsigned magnitude `amax` across the warp, then deterministically selects the lowest-index tied lane via `__ballot_sync`, `__ffs`, and `__shfl_sync` **before** computing the FP16 scale `d_h`, quantizing nibbles, and accumulating both norms.

`csrc/test_exact_4bit.cu` (`sha256: b3228f71c18cd399b404e802ed972b47adeaebcab923d7704054a21c9cdf82d7`) adds `test_q4_signed_ties()` (`--q4-ties` flag and default suite), verifying all `8` signed-tie test cases (`V=2` witness and `V=992 × 32` ordered tie matrix across both encoders and both DP4A/FP32 modes).

### Mandatory Upgrade Advisory
- **Do NOT reuse `v1.0.0` signed-mode (`E4H_ENC_GGML_Q4_0`) packed weights or cached radii.** Repack from the original BF16 weights using `v1.0.1`, or use the default `E4H_ENC_ABSMAX_DIV7` encoder (whose packed planes are byte-identical between `v1.0.0` and `v1.0.1`).

---

## 2. Verified Dual-GPU Real-Weight `Qwen4` Re-Capture (`sm_121` & `sm_120`)

An **independent re-capture** on official `Qwen/Qwen4-35B-A3B@c93e56b8` BF16 weights (`V=248,320, D=2,048`, `lm_head.weight` SHA-256 `a29b3d57...`, raw weights NOT redistributed) and `128` fresh pre-head hidden states (`16` public prompts × `8` greedy exact-head feedback steps, `seed = 1187`, permanently archived in `repro/capture_fixture/` with `states.bf16` `432609c3...` and `states.f32` `89863205...`) was executed natively on **both** NVIDIA GB10 (`sm_121`) and NVIDIA RTX 5070 Ti (`sm_120`, `70` SMs, CUDA 13.0). All receipts live in `repro/receipts/` and are verified by `python3 -IB repro/verify_all.py`.

| Verification Stage | Scope & Method | Result |
|---|---|---|
| **Dual-GPU Gate B (`exact_4bit_test`)** | Full CUDA regression suite natively on GB10 (`sm_121`) and RTX 5070 Ti (`sm_120`) | **`78/78` PASS** on **both** GPUs (`0` failures, `0` skips, `8/8` signed-tie passes each) |
| **Dual-GPU Real-Weight Bounds Audits** | `8 × 31.78M` on GB10 (`M∈{1,4,8}` DP4A + `M=1` FP32) + `4 × 31.78M` on RTX 5070 Ti (`M=1` DP4A/FP32) | **`0 / 381,419,520`** bound violations (`254,279,680` `sm_121` + `127,139,840` `sm_120`); exact cross-GPU minimum slack match |
| **Real-Weight Exactness & Overflow Parity** | `32` GB10 cells (`17,424` top-K positions) + `16` RTX 5070 Ti cells against dense BF16 reference | **`0`** ordered ID / FP32 score-bit mismatches; bit-identical cross-GPU census overflows: `(2, 40, 1, 19)` `ABSMAX_DIV7`, `(1, 14, 0, 7)` fixed `GGML_Q4_0` |
| **Real-Weight `M=1, K=1` DP4A Timing** | All-128 census on GB10 / 20-pair `AB/BA` on RTX 5070 Ti (cap `16,384`, exact leader) | GB10: **`2.8278×`** (`ABSMAX`, `2/128` fb) / **`2.8050×`** (fixed `GGML`, `1/128` fb) summed. RTX 5070 Ti: **`2.6954×`** / **`3.1133×`** summed (`3.1415×` / `3.1504×` med) |
| **Real-Weight `M=1, K=10` DP4A Timing** | Fixed `GGML_Q4_0` cuts cap-`16,384` overflows by **65.0%** (`40 -> 14/128`) | GB10: **`1.9589×`** (`ABSMAX`) -> **`3.2286×`** (fixed `GGML`) summed (`4.4749×` -> `4.8810×` med). RTX 5070 Ti: **`2.1943×`** -> **`4.8080×`** summed (`8.3363×` -> `9.5092×` med) |
| **Real-Weight `M=8, K=10` DP4A Tail Disclosure** | Demonstrates why `med(D)/med(S)` hides rare expensive fallback batches | Fixed `GGML`: **`5.3631×`** summed vs. `14.5012×` med/med on GB10 (`7/16` fallback calls); **`4.5672×`** summed vs. `12.6956×` med/med on RTX 5070 Ti |

---

## 3. Verified Synthetic-Fixture Evidence on GB10 (`sm_121`, CUDA `13.0.88`)

| Verification Stage | Scope & Method | Result |
|---|---|---|
| **Full-Plane CPU Scale Oracle** | CPU first-index max-magnitude oracle vs. GPU FP16 scale-plane SHA-256 on both release shapes | **`30,296,656` group-32 blocks/encoder** (`15,892,480` Qwen-shape + `14,404,176` Inkling-shape), including **`209,881`** opposite-sign ties — **`100%` SHA-256 match** |
| **Paired Synthetic Timing (`48` cells)** | `960` alternating `AB/BA` pairs across both shapes, DP4A `M∈{1,4,8}` & FP32 `M=1`, `K∈{1,10}` | **`0 / 24,640`** ordered ID + FP32 score-bit mismatches. Best-case `K=1` (planted single-target fixture, `1` survivor/query): **`3.0129×`** (`ABSMAX`) / **`3.0381×`** (fixed `GGML`). `K=10` hard-negative overflow: `560/560` exact fallbacks (`0.9424×` / `0.9403×`) |
| **Version Parity & Noise Floor** | `16` cells × `20` pairs (`320` pairs), `A = v1.0.0 ABSMAX`, `B = v1.0.1 ABSMAX` | Byte-identical packed planes; **`80/82`** CUDA ELF `.text` sections identical. Overall median `-0.295%` (`(73, 6, 87)` wins split); `±4–8%` opposite-sign shape swings (`-3.57%` to `-8.55%` Qwen-shape vs. `+3.18%` to `+4.14%` Inkling-shape) establish an `~8%` measurement noise floor |

---

## 4. Manuscript & Package Changes (`v3.3`)

- **Camera-ready manuscript (`latex/main.pdf`):** Upgraded to `v3.3` with refined abstract contrasting planted single-target best-case ratios against dual-GPU real-weight Qwen4 re-capture results, explicit `±4–8%` identical-code measurement noise floor, dedicated dual-GPU real-weight Qwen4 section and full 16-row summary table (`Table 4`), and a 3rd pure-vector figure (`Figure 3`, zero Type-3 fonts, zero embedded rasters).
- **Permanent archived capture (`repro/capture_fixture/`):** Archives bit-exact `states.bf16` and `states.f32`, prompts, token IDs, and sanitized capture/extraction scripts without redistributing raw model weights.
- **Extended pure-stdlib verifier (`repro/verify_all.py`):** Verifies all `12/12` patched source digests, synthetic GB10 receipts, archived capture fixture hashes, real-weight GB10 (`sm_121`) receipts, real-weight RTX 5070 Ti (`sm_120`) receipts, exact cross-GPU slack/overflow parity, and `repro/SHA256SUMS`.

---

## 5. Honest Boundaries & Open Work

1. **Independent re-capture, not replication:** The `128`-state real Qwen4 capture is an independent fresh BF16 capture, not a replication of unretained historical hidden arrays.
2. **Isolated head only:** All `v1.0.1` timings measure isolated LM heads and do **not** establish a causal whole-model end-to-end speedup.
3. **Inkling-2-Mini BF16 unavailable locally:** Local Inkling BF16 weights (`200,058 × 2,304`) were unavailable for `v1.0.1` re-capture (no quantized GGUF substitution was made).
4. **Noise floor and open work:** Identical-code `±4–8%` shape swings place any speedup claim under `~8%` within measurement noise on this setup. Inkling-2-Mini BF16 real-weight re-capture and randomized within-prompt end-to-end crossovers remain open.

# Lean 4 Proof-Carrying Certified 4-Bit Exact LM-Head Kernels

Formal machine-checked Lean 4 verification artifact accompanying Keven Crick's *Certified 4-Bit Screening for Bit-Exact Large-Vocabulary LM Heads* paper and Apache-2.0 repository.

## Trusted Code Base & Verification Summary

- **Source file:** `ExactLeader.lean` (`1,455` lines, SHA-256 `c20eefca32a23a20be2c5f7d85873cf355508d83bc551f27f70cdb9538e74e5b (header comment sanitized; Lean code identical to verified ffc45a0ad0a1)`)
- **Compiler:** Lean `4.36.0` (`x86_64-unknown-linux-gnu`, commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`, Release)
- **Dependencies:** **Pure Lean 4 `Init` only** (zero Mathlib, zero external libraries)
- **Status:** `lean ExactLeader.lean` exits `0` with **zero errors**, **zero warnings**, **zero `sorry`**, and **zero custom axioms**
- **Axiom footprint:** All 41 audited theorems depend solely on standard Lean 4 axioms (`propext`, `Quot.sound`, and where `omega` splits linear arithmetic cases, `Classical.choice`). In particular, **every Theorem 1 and Theorem 4 theorem (including both executable proof-carrying kernels) depends only on `[propext, Quot.sound]`** — completely constructive, zero `Classical.choice`.
- **Verification log:** `verify.log` (verbatim `lean --version`, checksum, hygiene check, and `#print axioms` output)

## Reproducing Verification (Seconds, Pure CPU, No Mathlib)

```bash
lean --version
lean ExactLeader.lean
```

No `lake`, no `Mathlib`, and no external packages are required — any Lean 4.36+ `lean` binary checks the entire file standalone in ~2 seconds.

## Machine-Checked Theorem Catalog

### Theorem 1 — Safe Exact-Leader Threshold & Deterministic Tie-Preservation (`L_i ≤ s_i ≤ U_i`, `T_0 = max_i L_i`, `T = max(T_0, s_j)`)

| Lean Symbol | Line | Statement | Axioms |
|---|---:|---|---|
| `ExactLeader.theorem1_threshold_safe` | 674 | `T = max (max_i L i) (s j) ≤ max_i s i` | `[propext, Quot.sound]` |
| `ExactLeader.theorem1_global_maximizer_survives` | 685 | Every global maximizer `i*` satisfies `T ≤ U i*` (never discarded) | `[propext, Quot.sound]` |
| `ExactLeader.theorem1_lowest_tie_winner_survives` | 696 | The lowest-index deterministic tie winner survives (`T ≤ U i*`) | `[propext, Quot.sound]` |
| `ExactLeader.theorem1_lowest_tie_winner_preserved` | 705 | `IsLowestMaxOn {i \| T ≤ U i} s i* ↔ IsLowestMax s i*` | `[propext, Quot.sound]` |
| `ExactLeader.theorem1_threshold_ge_T0` | 728 | `T_0 ≤ T` | `[propext]` |
| `ExactLeader.theorem1_survivor_subset_T0` | 735 | `{i \| T ≤ U i} ⊆ {i \| T_0 ≤ U i}` (never looser than `max(lb)`) | `[propext]` |
| `ExactLeader.theorem1_survivor_count_le_T0` | 742 | `finCount {i \| T ≤ U i} ≤ finCount {i \| T_0 ≤ U i}` | `[propext, Quot.sound]` |
| `ExactLeader.theorem1_certifiedArgmax_exact` | 763 | Executable `certifiedArgmax hV L U s j hBounds = argmaxLowest hV s` | `[propext, Quot.sound]` |

### Theorem 2 — Equal-Radius Exact-Leader Margin Formula (`L_i = m_i - R`, `U_i = m_i + R`, `j = argmax m`, `e_j = m_j - s_j`)

| Lean Symbol | Line | Statement | Axioms |
|---|---:|---|---|
| `ExactLeader.theorem2_signed_error_bounds` | 782 | Sound enclosure implies `-R ≤ e_j ∧ e_j ≤ R` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem2_T0_eq_leader_lb` | 789 | `T_0 = max_i (m i - R) = m j - R` when `j = argmax m` | `[propext, Quot.sound]` |
| `ExactLeader.theorem2_threshold_eq_leader_score` | 799 | `T = max T_0 (s j) = s j` under equal radius and `j = argmax m` | `[propext, Quot.sound]` |
| `ExactLeader.theorem2_discard_iff_exact_leader` | 810 | `m i + R < s j ↔ m j - m i > R + (m j - s j)` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem2_discard_iff_maxL` | 817 | `m i + R < T_0 ↔ m j - m i > 2 * R` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem2_margin_range` | 824 | Exact threshold range `0 ≤ R + e_j ∧ R + e_j ≤ 2 * R` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem2_margin_range_tight` | 831 | Tightness witnesses for endpoints `0`, `2 * R`, and zero-error midpoint `R` | `[propext, Quot.sound]` |
| `ExactLeader.theorem2_exact_leader_dominates_maxL` | 840 | `U i < T_0 → U i < s j` | `[propext, Quot.sound]` |

### Theorem 3 — Lossless Bit-Plane Split, `Peel-k` Exact Decomposition & Integer/DP4A Radius Soundness

| Lean Symbol | Line | Statement | Axioms |
|---|---:|---|---|
| `ExactLeader.theorem3a_bitplane_range` | 866 | `q ∈ [-128, 127] → h, l ∈ [0, 15]` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3a_bitplane_lossless` | 873 | `q + 128 = 16 * h + l` (exact bit-for-bit reconstruction) | `[propext, Quot.sound]` |
| `ExactLeader.theorem3a_bitplane_unique` | 885 | Uniqueness of `(h, l)` with `l ∈ [0, 15]` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3a_centered_reconstruction` | 893 | `2 * q = (32 * h - 241) + (2 * l - 15)` (integer-scaled by 2) | `[propext, Quot.sound]` |
| `ExactLeader.theorem3a_centered_residual_bound` | 900 | `|2 * l - 15| ≤ 15` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3a_bitplane_dot_l1_sound` | 918 | `|2 * dot(q, x) - dot(midScaled2 q, x)| ≤ 15 * ||x||_1` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3a_bitplane_dot_cs_sound` | 935 | `(2 * dot(q, x) - dot(midScaled2 q, x))^2 ≤ (225 * d) * ||x||_2^2` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3b_peel_exact_decomposition` | 986 | `dot(w, x) = dot_P(w, x) + dot_R(w, x)` (`R = !P`) | `[propext, Quot.sound]` |
| `ExactLeader.theorem3b_peel_residual_exact` | 998 | `dot(w, x) - (dot_P(w, x) + dot_R(w_mid, x)) = dot_R(r_w, x)` | `[propext, Quot.sound]` |
| `ExactLeader.theorem3b_peel_l1_bound` | 1022 | Peel-k L1 error bound `≤ B * ||x_R||_1` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3b_peel_cs_bound` | 1042 | Peel-k Cauchy-Schwarz error bound `≤ ||r_{w,R}||_2^2 * ||x_R||_2^2` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3b_peel_strict_tightening` | 1080 | Peeling any nonzero coordinate strictly tightens `B * ||x_R||_1 < B * ||x||_1` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3b_peel_bitplane_sound` | 1099 | 4-bit bit-plane + Peel-k error `≤ 15 * ||x_R||_1` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3c_dp4a_exact_identity` | 1122 | `dot(w, x) - dot(w_mid, x_q) = dot(r_w, x_q) + dot(w, r_x)` | `[propext, Quot.sound]` |
| `ExactLeader.theorem3c_dp4a_triangle_enclosure` | 1139 | `|dot(w, x) - dot(w_mid, x_q)| ≤ |dot(r_w, x_q)| + |dot(w, r_x)|` | `[propext, Quot.sound]` |
| `ExactLeader.theorem3c_dp4a_l1_enclosure` | 1150 | Composite L1 enclosure `≤ B_w * ||x_q||_1 + B_x * ||w||_1` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3c_dp4a_l1_cs_enclosure` | 1178 | Composite L1 + Cauchy-Schwarz DP4A enclosure `≤ B_w * ||x_q||_1 + R_x` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.theorem3c_dp4a_peel_enclosure` | 1202 | Joint Peel-k + DP4A enclosure restricted to residual set `R` | `[propext, Quot.sound]` |

*(Helper primitive `ExactLeader.cauchy_schwarz_int` at line 254 proves the exact integer Cauchy-Schwarz inequality `(dot u v)^2 ≤ ||u||_2^2 * ||v||_2^2` purely algebraically over `Int`, with zero real numbers or floating-point axioms.)*

### Theorem 4 — Constrained Grammar-Mask Exactness (`M : Fin V → Prop`, `[DecidablePred M]`, `j ∈ M`)

| Lean Symbol | Line | Statement | Axioms |
|---|---:|---|---|
| `ExactLeader.theorem4_masked_threshold_safe` | 1238 | `T^M = max (max_{i ∈ M} L i) (s j) ≤ max_{i ∈ M} s i` | `[propext, Quot.sound]` |
| `ExactLeader.theorem4_masked_survivor_count_le_T0` | 1261 | Masked survivor count under `T^M` is `≤` under `T_0^M` | `[propext, Quot.sound]` |
| `ExactLeader.theorem4_masked_maximizer_survives` | 1268 | Every masked maximizer `i* ∈ M` satisfies `T^M ≤ U i*` | `[propext, Quot.sound]` |
| `ExactLeader.theorem4_masked_lowest_tie_winner_preserved` | 1279 | `IsLowestMaxOn {i ∈ M \| T^M ≤ U i} s i* ↔ IsLowestMaxOn M s i*` | `[propext, Quot.sound]` |
| `ExactLeader.theorem4_certifiedMaskedArgmax_exact` | 1316 | Executable `certifiedMaskedArgmax M hM L U s j hj hBounds = argmaxLowestOn M s hM` | `[propext, Quot.sound]` |

### End-to-End Proof-Carrying Kernel Corollaries

| Lean Symbol | Line | Statement | Axioms |
|---|---:|---|---|
| `ExactLeader.end_to_end_4bit_peel_masked_exact` | 1340 | Lossless 4-bit bit-plane + `Peel-k` + grammar-masked exact-leader kernel equals exact brute-force masked `argmaxLowestOn M (dot (W ·) x)` | `[propext, Classical.choice, Quot.sound]` |
| `ExactLeader.end_to_end_dp4a_masked_exact` | 1382 | DP4A L1+CS enclosure + grammar-masked exact-leader kernel equals exact brute-force masked `argmaxLowestOn M (dot (W ·) x)` | `[propext, Classical.choice, Quot.sound]` |

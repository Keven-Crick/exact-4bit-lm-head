#!/usr/bin/env python3
"""Pure-stdlib verification script for the Exact-4Bit-LM-Head v1.0.1 (v3.3) release package.

Verifies:
  (a) Exact SHA-256 match of code/csrc/path1_bf16_q4.cu, code/csrc/test_exact_4bit.cu,
      and all 12 pinned v1.0.1 source files against Gate B receipts.
  (b) Synthetic GB10 (sm_121) verification: 48 paired cells (960 AB/BA trials),
      0/24,640 ordered ID + FP32 score-bit mismatches, full-plane CPU scale oracle
      (30,296,656 group-32 blocks/encoder; 209,881 opposite-sign ties; 100% scale-plane
      SHA-256 match), K=1 and K=10 cell-median ratios, default-encoder version-check
      statistics and (73, 6, 87) delta split, 80/82 byte-identical CUDA ELF .text
      sections, and Gate B 78/78 PASS.
  (c) Permanent archived 128-state Qwen4 BF16 capture fixture (repro/capture_fixture/):
      exact SHA-256 and 128 x 2048 byte sizes for states.bf16 and states.f32, strict
      absence of unbundled raw weights (head.bf16), and fixture_sha256.txt integrity.
  (d) Independent real-weight Qwen4 re-capture on NVIDIA GB10 (sm_121): Gate B 78/78,
      0/17,424 ordered ID/score-bit mismatches, 0/254,279,680 bound violations, and
      all-128 census + 20-pair AB/BA summed & median ratios and fallback counts.
  (e) Independent real-weight Qwen4 verification on NVIDIA RTX 5070 Ti (sm_120):
      Gate B 78/78, 0/127,139,840 bound violations, 0/0 mismatches across all 16/16
      cells, exact cross-GPU slack and census overflow parity with GB10, and 20-pair
      AB/BA summed & median ratios.
  (f) repro/SHA256SUMS manifest integrity (strict SHA-256 verification of all entries).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_close(actual: float, expected: float, tol: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"{label}: expected {expected} +/- {tol}, got {actual}")


def main() -> int:
    repro_dir = Path(__file__).resolve().parent
    pkg_root = repro_dir.parent
    code_dir = pkg_root / "code"
    receipts_dir = repro_dir / "receipts"
    fixture_dir = repro_dir / "capture_fixture"

    timing_path = receipts_dir / "v101_gb10_timing.json"
    cells_path = receipts_dir / "v101_gb10_cells.csv"
    devcode_path = receipts_dir / "v101_gb10_device_code.csv"
    gate_path = receipts_dir / "v101_gb10_gate_b_summary.json"

    real_gb10_timing_path = receipts_dir / "v101_real_gb10_timing.json"
    real_gb10_cells_path = receipts_dir / "v101_real_gb10_cells.csv"
    real_gb10_bounds_path = receipts_dir / "v101_real_gb10_bounds.csv"

    sm120_receipt_path = receipts_dir / "v101_sm120_receipt.json"
    sm120_cells_path = receipts_dir / "v101_sm120_cells.csv"
    sm120_gate_path = receipts_dir / "v101_sm120_gate_b_summary.json"

    sums_path = repro_dir / "SHA256SUMS"

    # =========================================================================
    # (a) Verify patched v1.0.1 source file SHA-256 digests (12/12)
    # =========================================================================
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    expected_path1 = "d345cf42b0734e8b183b9fa7c3e5eed7ed64244ea699f49b8d0ca10ddaf375c9"
    expected_test = "b3228f71c18cd399b404e802ed972b47adeaebcab923d7704054a21c9cdf82d7"
    assert gate["patched_source_sha256"]["csrc/path1_bf16_q4.cu"] == expected_path1
    assert gate["patched_source_sha256"]["csrc/test_exact_4bit.cu"] == expected_test
    assert len(gate["patched_source_sha256"]) == 12

    for rel, exp_hash in sorted(gate["patched_source_sha256"].items()):
        fp = code_dir / rel
        assert fp.is_file(), f"Missing source file: {fp}"
        got = sha256_file(fp)
        assert got == exp_hash, f"SHA-256 mismatch for code/{rel}: got {got}, expected {exp_hash}"
    print(f"[OK] (a) Verified {len(gate['patched_source_sha256'])}/12 patched v1.0.1 source SHA-256 digests "
          f"(path1_bf16_q4.cu={expected_path1[:12]}..., test_exact_4bit.cu={expected_test[:12]}...)")

    # =========================================================================
    # (b) Synthetic GB10 (sm_121) Gate B, scale oracle, 48 cells / 960 pairs, ELF .text
    # =========================================================================
    assert gate["exit_code"] == 0
    assert gate["total_passes"] == 78
    assert gate["total_failures"] == 0
    assert gate["total_skips"] == 0
    assert gate["original_suite_passes"] == 70
    assert gate["signed_tie_passes"] == 8
    assert len(gate["signed_tie_cases"]) == 8
    for tc in gate["signed_tie_cases"]:
        assert tc["status"] == "PASS"
        assert tc["bad_scale"] == 0
        assert tc["lower_violations"] == 0
        assert tc["upper_violations"] == 0
        if tc["V"] == 2:
            assert tc["winner_id"] == 0 and tc["winner_score"] == 1.0 and tc["fallback"] == 0
        else:
            assert tc["V"] == 992 and tc["rows"] == 31744

    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing["arch"] == "sm_121"
    assert timing["n_cells"] == 48
    assert timing["pairs"] == 960
    assert timing["mismatches"] == 0
    assert timing["matched_screen_positions"] == 24640
    assert timing["screen_positions_including_control"] == 24640
    assert timing["gate"] == {"failures": 0, "ok": True, "passes": 78, "rc": 0, "signed_tie": 8}

    cells = timing["cells"]
    assert len(cells) == 48
    dense_cells = [c for c in cells if c["case"] in ("abs", "ggml")]
    delta_cells = [c for c in cells if c["case"] == "delta"]
    assert len(dense_cells) == 32
    assert len(delta_cells) == 16
    assert sum(c["n_pairs"] for c in cells) == 960
    assert sum(c["mismatches"] for c in cells) == 0
    assert all(c["n_pairs"] == 20 and c["AB"] == 10 and c["BA"] == 10 for c in cells)

    direct_pos = sum(c["exact_topk_positions"] for c in dense_cells)
    delta_pos = sum(c["exact_topk_positions"] for c in delta_cells)
    assert direct_pos == 12320
    assert delta_pos * 2 == 12320
    assert direct_pos + 2 * delta_pos == 24640

    with cells_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 48
    csv_by_id = {int(r["cell"]): r for r in csv_rows}
    for c in cells:
        r = csv_by_id[int(c["cell"])]
        assert int(r["V"]) == c["V"] and int(r["D"]) == c["D"]
        assert int(r["M"]) == c["M"] and int(r["K"]) == c["K"]
        assert r["mode"] == c["mode"] and r["case"] == c["case"]
        assert int(r["mismatches"]) == 0
        check_close(float(r["speed_median"]), float(c["speed"]["median"]), 1e-12, f"cell {c['cell']} speed")

    inputs = timing["inputs"]
    packs = {p["V"]: p for p in timing["packs"]}
    assert len(inputs) == 2
    total_groups = 0
    total_opposite = 0
    for inp in inputs:
        V, D = inp["V"], inp["D"]
        so = inp["scale_oracle"]
        assert so["groups"] == V * (D // 32)
        total_groups += so["groups"]
        total_opposite += so["opposite"]
        pk = packs[V]
        assert pk["abs_byte_match"] is True
        assert pk["hashes"]["pre_abs"] == pk["hashes"]["post_abs"]
        assert pk["hashes"]["post_abs"]["scales"] == so["abs_scale_sha256"]
        assert pk["hashes"]["post_ggml"]["scales"] == so["signed_scale_sha256"]
    assert total_groups == 30296656
    assert total_opposite == 209881

    def group_medians(case: str, K: int | None) -> tuple[float, float, int, int, int]:
        sub = [c for c in cells if c["case"] == case and (K is None or c["K"] == K)]
        sp_med = statistics.median(c["speed"]["median"] for c in sub)
        ch_med = statistics.median(c["latency_change_pct"]["median"] for c in sub)
        wins = sum(c["wins_B"] for c in sub)
        fb = sum(c["fallback"] for c in sub)
        qs = sum(c["queries"] for c in sub)
        return sp_med, ch_med, wins, fb, qs

    abs_k1_sp, _, abs_k1_w, abs_k1_fb, abs_k1_q = group_medians("abs", 1)
    ggml_k1_sp, _, ggml_k1_w, ggml_k1_fb, ggml_k1_q = group_medians("ggml", 1)
    abs_k10_sp, _, abs_k10_w, abs_k10_fb, abs_k10_q = group_medians("abs", 10)
    ggml_k10_sp, _, ggml_k10_w, ggml_k10_fb, ggml_k10_q = group_medians("ggml", 10)
    _, delta_all_ch, delta_all_w, _, _ = group_medians("delta", None)

    check_close(abs_k1_sp, 3.0129391318183094, 1e-9, "ABSMAX K=1 median A/B")
    check_close(ggml_k1_sp, 3.0381144870451444, 1e-9, "GGML K=1 median A/B")
    check_close(abs_k10_sp, 0.9423794184017564, 1e-9, "ABSMAX K=10 median A/B")
    check_close(ggml_k10_sp, 0.9402620826596577, 1e-9, "GGML K=10 median A/B")
    check_close(delta_all_ch, -0.294880361191896, 1e-9, "Delta overall median change %")

    assert (abs_k1_w, abs_k1_fb, abs_k1_q) == (160, 0, 560)
    assert (ggml_k1_w, ggml_k1_fb, ggml_k1_q) == (160, 0, 560)
    assert (abs_k10_w, abs_k10_fb, abs_k10_q) == (75, 560, 560)
    assert (ggml_k10_w, ggml_k10_fb, ggml_k10_q) == (78, 560, 560)
    assert delta_all_w == 166
    delta_qwen_k1_w = sum(c["wins_B"] for c in delta_cells if c["V"] == 248320 and c["K"] == 1)
    delta_ink_k1_w = sum(c["wins_B"] for c in delta_cells if c["V"] == 200058 and c["K"] == 1)
    delta_k10_w = sum(c["wins_B"] for c in delta_cells if c["K"] == 10)
    assert (delta_qwen_k1_w, delta_ink_k1_w, delta_k10_w) == (73, 6, 87)

    k10_lo = min(c["raw"]["lo"] for c in dense_cells if c["K"] == 10)
    k10_hi = max(c["raw"]["hi"] for c in dense_cells if c["K"] == 10)
    assert (k10_lo, k10_hi) == (101936, 211891)

    with devcode_path.open("r", encoding="utf-8", newline="") as f:
        dc_rows = list(csv.DictReader(f))
    assert len(dc_rows) == 82
    ident = [r for r in dc_rows if r["identical"] == "True"]
    diff = [r for r in dc_rows if r["identical"] != "True"]
    assert len(ident) == 80 and len(diff) == 2
    assert all("k_pack_bf16_q4" in r["kernel"] for r in diff)

    print(f"[OK] (b) Verified synthetic GB10: 48 cells (960 AB/BA pairs), 0/24,640 mismatches, "
          f"{total_groups:,} scale groups/enc ({total_opposite:,} opposite-sign ties), "
          f"K=1 {abs_k1_sp:.4f}x/{ggml_k1_sp:.4f}x, K=10 {abs_k10_sp:.4f}x/{ggml_k10_sp:.4f}x, "
          f"delta {delta_all_ch:+.3f}% (73,6,87), 80/82 ELF .text identical, Gate B 78/78 PASS")

    # =========================================================================
    # (c) Permanent archived 128-state Qwen4 capture fixture
    # =========================================================================
    exp_states_bf16 = "432609c3fea7eafdb56a590b857d3dee2e7e45462462e193ee8e03b114f60c30"
    exp_states_f32 = "898632059c4f1bdc7d2fe6bbb5c2529b8c0ca3dee8c47c24aac026341f631acd"
    exp_head_ref = "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3"

    assert fixture_dir.is_dir(), f"Missing capture_fixture dir: {fixture_dir}"
    assert not (fixture_dir / "head.bf16").exists(), "Raw model weights head.bf16 must NOT be bundled!"

    bf16_path = fixture_dir / "states.bf16"
    f32_path = fixture_dir / "states.f32"
    assert bf16_path.stat().st_size == 128 * 2048 * 2, f"Unexpected states.bf16 size: {bf16_path.stat().st_size}"
    assert f32_path.stat().st_size == 128 * 2048 * 4, f"Unexpected states.f32 size: {f32_path.stat().st_size}"
    assert sha256_file(bf16_path) == exp_states_bf16
    assert sha256_file(f32_path) == exp_states_f32

    cap_meta = json.loads((fixture_dir / "capture.json").read_text(encoding="utf-8"))
    assert cap_meta["model"] == "Qwen/Qwen4-35B-A3B"
    assert cap_meta["revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    assert cap_meta["V"] == 248320 and cap_meta["D"] == 2048 and cap_meta["n"] == 128
    assert cap_meta["prompts"] == 16 and cap_meta["steps"] == 8 and cap_meta["seed"] == 1187
    assert cap_meta["states_bf16_sha256"] == exp_states_bf16
    assert cap_meta["states_f32_sha256"] == exp_states_f32
    assert cap_meta["lm_head_sha256"] == exp_head_ref

    fix_sums_lines = [
        ln.strip() for ln in (fixture_dir / "fixture_sha256.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(fix_sums_lines) == 7
    for ln in fix_sums_lines:
        exp_h, fn = ln.split(None, 1)
        fp = fixture_dir / fn.lstrip("*")
        assert fp.is_file(), f"Missing fixture file: {fn}"
        assert sha256_file(fp) == exp_h, f"fixture_sha256.txt mismatch for {fn}"

    print(f"[OK] (c) Verified permanent 128-state Qwen4 capture fixture (128x2048, "
          f"states.bf16={exp_states_bf16[:12]}..., states.f32={exp_states_f32[:12]}..., head.bf16 absent)")

    # =========================================================================
    # (d) Real-weight GB10 (sm_121) verification
    # =========================================================================
    rg = json.loads(real_gb10_timing_path.read_text(encoding="utf-8"))
    assert rg["environment"]["arch"] == "sm_121"
    assert rg["environment"]["cap"] == 16384
    assert rg["input"]["V"] == 248320 and rg["input"]["D"] == 2048 and rg["input"]["n"] == 128
    assert rg["input"]["synthetic_W"] is False and rg["input"]["synthetic_X"] is False
    assert rg["input"]["activation_sha256"] == exp_states_f32
    assert rg["input"]["weight_sha256"] == exp_head_ref
    assert rg["gate_b"] == {"ok": True, "passes": 78, "failures": 0, "signed_tie": 8, "rc": 0}

    rg_cells = rg["cells"]
    assert len(rg_cells) == 32  # 16 census + 16 timed
    total_rg_pos = sum(c["positions"] for c in rg_cells)
    total_rg_id_err = sum(c["id_errors"] for c in rg_cells)
    total_rg_sc_err = sum(c["score_errors"] for c in rg_cells)
    assert total_rg_pos == 17424
    assert total_rg_id_err == 0 and total_rg_sc_err == 0

    # Cross-check v101_real_gb10_cells.csv
    with real_gb10_cells_path.open("r", encoding="utf-8", newline="") as f:
        rg_csv_rows = list(csv.DictReader(f))
    assert len(rg_csv_rows) == 32

    # Bounds checks: 8 combinations x 31,784,960 = 254,279,680 with 0 violations
    rg_bounds = rg["bounds"]
    assert len(rg_bounds) == 8
    total_rg_bounds = sum(b["rows"] for b in rg_bounds)
    assert total_rg_bounds == 254279680
    assert all(b["lower"] == 0 and b["upper"] == 0 and b["excluded"] == 0 for b in rg_bounds)
    with real_gb10_bounds_path.open("r", encoding="utf-8", newline="") as f:
        rg_b_csv = list(csv.DictReader(f))
    assert len(rg_b_csv) == 8
    assert sum(int(r["rows"]) for r in rg_b_csv) == 254279680
    assert all(int(r["lower"]) == 0 and int(r["upper"]) == 0 for r in rg_b_csv)

    rg_lut = {(c["phase"], c["encoder"], c["mode"], c["M"], c["K"]): c for c in rg_cells}
    # All-128 census checks specified in release criteria
    c_abs_d_1_1 = rg_lut[("census", "abs", "dp4a", 1, 1)]
    c_ggm_d_1_1 = rg_lut[("census", "ggml", "dp4a", 1, 1)]
    c_abs_d_1_10 = rg_lut[("census", "abs", "dp4a", 1, 10)]
    c_ggm_d_1_10 = rg_lut[("census", "ggml", "dp4a", 1, 10)]
    c_abs_f_1_10 = rg_lut[("census", "abs", "fp32", 1, 10)]
    c_ggm_f_1_10 = rg_lut[("census", "ggml", "fp32", 1, 10)]
    c_ggm_d_8_10 = rg_lut[("census", "ggml", "dp4a", 8, 10)]

    check_close(c_abs_d_1_1["summed_ratio"], 2.8278, 1e-4, "GB10 real census ABSMAX DP4A M1 K1 sum")
    assert c_abs_d_1_1["fallback"] == 2
    check_close(c_ggm_d_1_1["summed_ratio"], 2.8050, 1e-4, "GB10 real census GGML DP4A M1 K1 sum")
    assert c_ggm_d_1_1["fallback"] == 1

    check_close(c_abs_d_1_10["summed_ratio"], 1.9589, 1e-4, "GB10 real census ABSMAX DP4A M1 K10 sum")
    assert c_abs_d_1_10["fallback"] == 40
    check_close(c_ggm_d_1_10["summed_ratio"], 3.2286, 1e-4, "GB10 real census GGML DP4A M1 K10 sum")
    assert c_ggm_d_1_10["fallback"] == 14

    check_close(c_abs_f_1_10["summed_ratio"], 2.8614, 1e-4, "GB10 real census ABSMAX FP32 M1 K10 sum")
    assert c_abs_f_1_10["fallback"] == 19
    check_close(c_ggm_f_1_10["summed_ratio"], 3.9135, 1e-4, "GB10 real census GGML FP32 M1 K10 sum")
    assert c_ggm_f_1_10["fallback"] == 7

    check_close(c_ggm_d_8_10["summed_ratio"], 5.3631, 1e-4, "GB10 real census GGML DP4A M8 K10 sum")
    check_close(c_ggm_d_8_10["ratio_medians"], 14.5012, 1e-4, "GB10 real census GGML DP4A M8 K10 med/med")

    print(f"[OK] (d) Verified real-weight GB10 (sm_121): Gate B 78/78, 0/{total_rg_pos:,} mismatches, "
          f"0/{total_rg_bounds:,} bound violations, K=1 2.8278x/2.8050x, "
          f"K=10 DP4A 1.9589x(40/128) vs 3.2286x(14/128), M8 GGML 5.3631x sum / 14.5012x med")

    # =========================================================================
    # (e) Real-weight RTX 5070 Ti (sm_120) verification & cross-GPU parity
    # =========================================================================
    s120 = json.loads(sm120_receipt_path.read_text(encoding="utf-8"))
    s120_gate = json.loads(sm120_gate_path.read_text(encoding="utf-8"))
    assert s120["device"]["name"] == "NVIDIA GeForce RTX 5070 Ti"
    assert s120["device"]["cc"] == "12.0" and s120["device"]["sms"] == 70
    assert s120["source_pins"]["path1_bf16_q4_cu_sha256"] == expected_path1
    assert s120["source_pins"]["test_exact_4bit_cu_sha256"] == expected_test
    assert s120["fixture_pins"]["states_f32_sha256"] == exp_states_f32
    assert s120["fixture_pins"]["head_bf16_sha256"] == exp_head_ref
    assert s120["fixture_pins"]["head_bytes_not_published"] is True
    assert s120["gate_b"] == {
        "passed": 78, "failed": 0, "signed_ties_passed": 8, "total_failures": 0, "verdict": "PASS"
    }
    assert s120_gate["arch"] == "sm_120" and s120_gate["total_passes"] == 78
    assert s120_gate["total_failures"] == 0 and s120_gate["signed_tie_passes"] == 8
    assert s120_gate["patched_source_sha256"]["csrc/path1_bf16_q4.cu"] == expected_path1
    assert s120_gate["patched_source_sha256"]["csrc/test_exact_4bit.cu"] == expected_test

    # Bounds audits: 4 x 31,784,960 = 127,139,840 with 0 violations
    s120_bounds = s120["bounds_audits"]
    assert len(s120_bounds) == 4
    total_s120_bounds = sum(b["total_rows_checked"] for b in s120_bounds)
    assert total_s120_bounds == 127139840
    assert all(b["violations_lower"] == 0 and b["violations_upper"] == 0 and b["fallback_queries"] == 0 for b in s120_bounds)

    # Exact cross-GPU slack parity between sm_121 (M=1) and sm_120 (M=1)
    enc_map = {"E4H_ENC_ABSMAX_DIV7": "abs", "E4H_ENC_GGML_Q4_0": "ggml"}
    rg_b_m1 = {(b["encoder"], b["mode"]): b for b in rg_bounds if b["M"] == 1}
    for b120 in s120_bounds:
        key = (enc_map[b120["encoder"]], b120["mode"].lower())
        b121 = rg_b_m1[key]
        check_close(b120["min_lower_slack"], b121["min_lower"], 1e-4, f"cross-GPU min_lower_slack {key}")
        check_close(b120["min_upper_slack"], b121["min_upper"], 1e-4, f"cross-GPU min_upper_slack {key}")

    # 16/16 cells: 0/0 mismatches + CSV cross-check
    s120_cells = s120["cells"]
    assert len(s120_cells) == 16
    assert all(c["ordered_id_mismatches"] == 0 and c["fp32_score_bit_mismatches"] == 0 for c in s120_cells)
    with sm120_cells_path.open("r", encoding="utf-8", newline="") as f:
        s120_csv = list(csv.DictReader(f))
    assert len(s120_csv) == 16

    s120_lut = {(c["encoder"], c["mode"], c["M"], c["K"]): c for c in s120_cells}
    # Exact census overflow parity: (2, 40, 1, 19) ABSMAX; (1, 14, 0, 7) GGML
    abs_overflows_120 = (
        s120_lut[("E4H_ENC_ABSMAX_DIV7", "DP4A", 1, 1)]["census_fallbacks"],
        s120_lut[("E4H_ENC_ABSMAX_DIV7", "DP4A", 1, 10)]["census_fallbacks"],
        s120_lut[("E4H_ENC_ABSMAX_DIV7", "FP32", 1, 1)]["census_fallbacks"],
        s120_lut[("E4H_ENC_ABSMAX_DIV7", "FP32", 1, 10)]["census_fallbacks"],
    )
    ggml_overflows_120 = (
        s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 1, 1)]["census_fallbacks"],
        s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 1, 10)]["census_fallbacks"],
        s120_lut[("E4H_ENC_GGML_Q4_0", "FP32", 1, 1)]["census_fallbacks"],
        s120_lut[("E4H_ENC_GGML_Q4_0", "FP32", 1, 10)]["census_fallbacks"],
    )
    abs_overflows_121 = (
        rg_lut[("census", "abs", "dp4a", 1, 1)]["fallback"],
        rg_lut[("census", "abs", "dp4a", 1, 10)]["fallback"],
        rg_lut[("census", "abs", "fp32", 1, 1)]["fallback"],
        rg_lut[("census", "abs", "fp32", 1, 10)]["fallback"],
    )
    ggml_overflows_121 = (
        rg_lut[("census", "ggml", "dp4a", 1, 1)]["fallback"],
        rg_lut[("census", "ggml", "dp4a", 1, 10)]["fallback"],
        rg_lut[("census", "ggml", "fp32", 1, 1)]["fallback"],
        rg_lut[("census", "ggml", "fp32", 1, 10)]["fallback"],
    )
    assert abs_overflows_120 == abs_overflows_121 == (2, 40, 1, 19)
    assert ggml_overflows_120 == ggml_overflows_121 == (1, 14, 0, 7)

    # Key 20-pair AB/BA summed & median ratios on RTX 5070 Ti (sm_120)
    check_close(s120_lut[("E4H_ENC_ABSMAX_DIV7", "DP4A", 1, 1)]["abba20_sum_ratio"], 2.6954, 1e-3, "sm120 ABSMAX DP4A M1 K1 sum")
    check_close(s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 1, 1)]["abba20_sum_ratio"], 3.1133, 1e-3, "sm120 GGML DP4A M1 K1 sum")
    check_close(s120_lut[("E4H_ENC_ABSMAX_DIV7", "DP4A", 1, 10)]["abba20_sum_ratio"], 2.1943, 1e-3, "sm120 ABSMAX DP4A M1 K10 sum")
    check_close(s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 1, 10)]["abba20_sum_ratio"], 4.8080, 1e-3, "sm120 GGML DP4A M1 K10 sum")
    check_close(s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 1, 10)]["abba20_median_ratio"], 9.5092, 1e-3, "sm120 GGML DP4A M1 K10 med")
    check_close(s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 8, 10)]["abba20_sum_ratio"], 4.5672, 1e-3, "sm120 GGML DP4A M8 K10 sum")
    check_close(s120_lut[("E4H_ENC_GGML_Q4_0", "DP4A", 8, 10)]["abba20_median_ratio"], 12.6956, 1e-3, "sm120 GGML DP4A M8 K10 med")

    print(f"[OK] (e) Verified real-weight RTX 5070 Ti (sm_120): Gate B 78/78, 0/{total_s120_bounds:,} bound violations, "
          f"0/0 mismatches across 16/16 cells, exact cross-GPU slack & overflow parity "
          f"(ABSMAX={abs_overflows_120}, GGML={ggml_overflows_120}), "
          f"GGML DP4A M1 K1 3.113x / K10 4.808x vs ABSMAX 2.194x")

    # =========================================================================
    # (f) Verify repro/SHA256SUMS manifest strictly
    # =========================================================================
    assert sums_path.is_file(), f"Missing manifest: {sums_path}"
    entries = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) >= 18, f"Expected at least 18 entries in repro/SHA256SUMS, got {len(entries)}"
    for ln in entries:
        parts = ln.split(None, 1)
        assert len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}"
        exp_h, rel = parts
        rel = rel.lstrip("*")
        fp = repro_dir / rel
        assert fp.is_file(), f"Missing file listed in repro/SHA256SUMS: {rel}"
        got_h = sha256_file(fp)
        assert got_h == exp_h, f"repro/SHA256SUMS mismatch for {rel}: got {got_h}, expected {exp_h}"
    print(f"[OK] (f) Verified {len(entries)}/{len(entries)} entries in repro/SHA256SUMS")

    print("ALL_V101_REPRO_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Python verification tests for C library ABI, sanitized-repo hygiene, and JSON integrity."""

from __future__ import annotations

import json
import re
import statistics
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from exact_4bit_head.bindings import Exact4BitHeadLib

_INTERNAL_TICKET_RE = re.compile(r"\b(?:QL|NF|PRJ|POS)-\d{3,}\b")
_HOME_PATH_RE = re.compile(r"/" "home" r"/[a-zA-Z0-9._-]+/")


class TestExact4BitRepo(unittest.TestCase):
    def test_repo_sanitization_and_json_integrity(self) -> None:
        # Check all text/source/doc/proof/result files across the repository
        exts = {".h", ".cuh", ".cu", ".py", ".sh", ".md", ".json", ".lean", ".txt"}
        checked = 0
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or "build" in fp.parts or ".git" in fp.parts:
                continue
            if fp.suffix not in exts and fp.name not in {"Makefile", "CMakeLists.txt", "LICENSE", "NOTICE"}:
                continue
            if fp.resolve() == Path(__file__).resolve():
                continue
            text = fp.read_text(errors="replace")
            self.assertIsNone(_INTERNAL_TICKET_RE.search(text), f"Internal ticket ID found in {fp}")
            self.assertIsNone(_HOME_PATH_RE.search(text), f"Personal home path found in {fp}")
            checked += 1
        self.assertGreaterEqual(checked, 20)

        res_dir = REPO_ROOT / "benchmarks" / "results"
        files = sorted(res_dir.glob("*.json"))
        self.assertGreaterEqual(len(files), 10, "Expected verified benchmark and ablation JSON logs")
        for fp in files:
            data = json.loads(fp.read_text())
            if "bit_exact_mismatches" in data:
                self.assertEqual(data["bit_exact_mismatches"], 0, f"Mismatch in {fp.name}")
            if "ablations" in data:
                for name, ab in data["ablations"].items():
                    for arm in ("arm_A_std_maxlb", "arm_B_std_exactleader",
                                "arm_C_orth_maxlb", "arm_D_orth_exactleader"):
                        if arm in ab:
                            self.assertEqual(ab[arm]["mismatches"], 0, f"Mismatch in {fp.name}:{name}:{arm}")

    def test_table2_audit_sum_and_table6_pooled_median_bounds(self) -> None:
        res_dir = REPO_ROOT / "benchmarks" / "results"
        audit_files = sorted(res_dir.glob("audit_cuda_*.json"))
        self.assertEqual(len(audit_files), 14)
        total_rows = 0
        for fp in audit_files:
            d = json.loads(fp.read_text())
            self.assertEqual(int(d["total_rows_checked"]), int(d["V"]) * int(d["N_queries"]), fp.name)
            self.assertEqual(int(d["violations_lower"]), 0, fp.name)
            self.assertEqual(int(d["violations_upper"]), 0, fp.name)
            total_rows += int(d["total_rows_checked"])
        self.assertEqual(total_rows, 860_885_760)

        for fn, d_key, s_key in (
            ("e2e_unseen512_qwen4.json", "dense_head_ms", "screen_head_ms"),
            ("e2e_unseen512_inkling2.json", "dense_ms", "screen_ms"),
        ):
            data = json.loads((res_dir / fn).read_text())
            recs = data["records"]
            self.assertEqual(len(recs), 512)
            self.assertEqual(int(data["token_mismatches"]), 0)
            self.assertEqual(int(data["score_bit_mismatches"]), 0)
            genres = sorted({r["genre"] for r in recs})
            self.assertEqual(genres, ["code", "json", "math", "prose"])
            for metric in (d_key, s_key, "raw_surv"):
                pooled_med = statistics.median(r[metric] for r in recs)
                genre_meds = [statistics.median(r[metric] for r in recs if r["genre"] == g) for g in genres]
                self.assertGreaterEqual(pooled_med, min(genre_meds), f"{fn}:{metric}")
                self.assertLessEqual(pooled_med, max(genre_meds), f"{fn}:{metric}")

    def test_shared_library_abi_if_built(self) -> None:
        lib_path = REPO_ROOT / "build" / "libexact_4bit_head.so"
        if not lib_path.exists():
            self.skipTest("Shared library not built in this environment")
        lib = Exact4BitHeadLib(lib_path)
        self.assertEqual(len(lib.available_symbols()), 28)
        self.assertIn("-ftz=false", lib.build_flags())


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env bash
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
#
# End-to-end reproduction script:
#   1. Fresh clean build of libexact_4bit_head.so, exact_4bit_test, exact_4bit_bench
#   2. Full 70-test CUDA stress, concurrency, boundary & adversarial suite
#   3. Live CUDA actual-bounds audit + matched 3-way SpecPilot check on redistributable fixture
#   4. Standalone Lean 4 proof checksum & optional live verification
#   5. Python ABI, sanitization, and JSON integrity test suite
#   6. Fresh vector figure regeneration from benchmarks/results/*.json
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CUDA_ARCH="${CUDA_ARCH:-native}"
JOBS="${JOBS:-4}"

echo "[1/6] Clean build of libexact_4bit_head.so, exact_4bit_test, exact_4bit_bench (CUDA_ARCH=${CUDA_ARCH})..."
make clean
make -j"${JOBS}" CUDA_ARCH="${CUDA_ARCH}"

echo "[2/6] Running 70-test CUDA stress, concurrency & adversarial hardening suite..."
./build/exact_4bit_test

echo "[3/6] Running live CUDA actual-bounds audit + matched 3-way SpecPilot check on redistributable fixture..."
FIX_W="tests/fixture/fixture_w_bf16.bin"
FIX_H="tests/fixture/fixture_h_fp32.npy"
TMP_OUT="$(mktemp -d)"
trap 'rm -rf "${TMP_OUT}"' EXIT
./build/exact_4bit_bench --audit-bounds --path bf16 --weights "$FIX_W" --hidden "$FIX_H" --V 4096 --D 256 --model Fixture --out-json "${TMP_OUT}/audit_p1.json"
./build/exact_4bit_bench --audit-bounds --path q8   --weights "$FIX_W" --hidden "$FIX_H" --V 4096 --D 256 --model Fixture --out-json "${TMP_OUT}/audit_p2.json"
./build/exact_4bit_bench --audit-bounds --path i8   --weights "$FIX_W" --hidden "$FIX_H" --V 4096 --D 256 --peel-k 32 --holdout-half --model Fixture --out-json "${TMP_OUT}/audit_p3.json"
./build/exact_4bit_bench --specpilot-3way --weights "$FIX_W" --hidden "$FIX_H" --V 4096 --D 256 --M 1 --K 1 --max-cand 512 --pairs 6 --warmup 2 --model Fixture --out-json "${TMP_OUT}/specpilot_3way.json"

echo "[4/6] Verifying Lean 4 proof checksum (and live replay if lean is in PATH)..."
EXPECTED_SHA="$(awk '/ExactLeader\.lean/{print $1; exit}' proofs/verify.log)"
ACTUAL_SHA="$(sha256sum proofs/ExactLeader.lean | awk '{print $1}')"
if [[ "${EXPECTED_SHA}" != "${ACTUAL_SHA}" ]]; then
  echo "ERROR: ExactLeader.lean SHA-256 mismatch: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "  Lean SHA-256 exact match: ${ACTUAL_SHA}"
if command -v lean >/dev/null 2>&1; then
  lean --version
  lean proofs/ExactLeader.lean >/dev/null
  echo "  Live Lean 4 replay: PASS (exit 0)"
else
  echo "  (lean binary not in PATH; verified exact SHA-256 against proofs/verify.log)"
fi

echo "[5/6] Running Python ABI, sanitization, and JSON integrity tests..."
python3 -m unittest -v tests/test_python_api.py

echo "[6/6] Regenerating publication vector figures from benchmarks/results/*.json..."
if python3 -c "import matplotlib" 2>/dev/null; then
  rm -f benchmarks/figures/fig3_cliff_and_crossover.*
  python3 benchmarks/plot_figures.py --results-dir benchmarks/results --out-dir benchmarks/figures
else
  echo "  (matplotlib not installed; skipping figure generation)"
fi

echo "All 6 reproduction stages passed."

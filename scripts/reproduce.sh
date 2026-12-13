#!/usr/bin/env bash
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
#
# One-command build, hardening verification, and figure regeneration script.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CUDA_ARCH="${CUDA_ARCH:-native}"
JOBS="${JOBS:-4}"

echo "[1/4] Building libexact_4bit_head.so, exact_4bit_test, exact_4bit_bench (CUDA_ARCH=${CUDA_ARCH})..."
make -j"${JOBS}" CUDA_ARCH="${CUDA_ARCH}"

echo "[2/4] Running C++/CUDA unit & hardening suite (4 gates + all 3 paths + 2-stream concurrency)..."
./build/exact_4bit_test

echo "[3/4] Running Python ABI & sanitized-results integrity tests..."
python3 -m unittest -v tests/test_python_api.py

echo "[4/4] Regenerating publication figures from benchmarks/results/*.json..."
if python3 -c "import matplotlib" 2>/dev/null; then
  python3 benchmarks/plot_figures.py --results-dir benchmarks/results --out-dir benchmarks/figures
else
  echo "  (matplotlib not installed; skipping figure generation)"
fi

echo "Done. To re-run hardware benchmarks against local model weights, invoke ./build/exact_4bit_bench --help."

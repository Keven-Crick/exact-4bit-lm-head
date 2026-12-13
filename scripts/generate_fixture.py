#!/usr/bin/env python3
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Generate a small redistributable BF16 + FP32 hidden-state fixture under tests/fixture/
so `scripts/reproduce.sh` can execute fresh builds, stress tests, live CUDA bounds audits,
and matched 3-way screening checks without requiring 40-100 GB model checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
import numpy as np


def float32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "tests" / "fixture"
    out_dir.mkdir(parents=True, exist_ok=True)

    V, D, N = 4096, 256, 32
    rng = np.random.default_rng(20261213)

    # Realistic unembedding matrix (std ~ 0.04) + persistent outlier channels in hidden states
    W_f32 = (rng.standard_normal((V, D)) * 0.04).astype(np.float32)
    W_bf16 = float32_to_bf16_u16(W_f32)
    W_deq = (W_bf16.astype(np.uint32) << 16).view(np.float32)

    # Build 32 realistic decode-like hidden states aligned to distinct target tokens + outlier channels
    H = (rng.standard_normal((N, D)) * 0.35).astype(np.float32)
    outlier_ch = [0, 7, 19, 31, 64, 95, 128, 211]
    for i in range(N):
        target = (i * 127 + 13) % V
        H[i] += W_deq[target] * 28.0
        for ch in outlier_ch:
            H[i, ch] += (1.0 if (i + ch) % 2 == 0 else -1.0) * 6.5

    w_path = out_dir / "fixture_w_bf16.bin"
    h_path = out_dir / "fixture_h_fp32.npy"
    w_bytes = W_bf16.tobytes()
    w_path.write_bytes(w_bytes)
    np.save(h_path, H)

    meta = {
        "description": "Small redistributable fixture for end-to-end reproduction without full LLM checkpoints.",
        "seed": 20261213,
        "V": V,
        "D": D,
        "N": N,
        "outlier_channels": outlier_ch,
        "files": {
            "fixture_w_bf16.bin": {
                "bytes": len(w_bytes),
                "sha256": hashlib.sha256(w_bytes).hexdigest(),
            },
            "fixture_h_fp32.npy": {
                "bytes": h_path.stat().st_size,
                "sha256": hashlib.sha256(h_path.read_bytes()).hexdigest(),
            },
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote redistributable fixture to {out_dir} (V={V}, D={D}, N={N}, {len(w_bytes)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()

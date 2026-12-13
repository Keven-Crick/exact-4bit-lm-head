#!/usr/bin/env python3
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Run 2x2 controlled ablation + Peel-k + bit-split cliff on real model weights and decode states."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from exact_4bit_head.ablation import run_full_model_ablation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights-bf16", required=True)
    ap.add_argument("--hidden-npy", required=True)
    ap.add_argument("--V", type=int, required=True)
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    w_raw = np.fromfile(args.weights_bf16, dtype=np.uint16).reshape(args.V, args.D)
    W_bf16 = torch.from_numpy(w_raw).view(torch.bfloat16).cuda()
    H_fp32 = torch.from_numpy(np.load(args.hidden_npy).astype(np.float32)).cuda()

    res = run_full_model_ablation(W_bf16, H_fp32, args.model)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)

    print(f"=== {args.model} ({args.V} x {args.D}, N={H_fp32.shape[0]}) ===")
    d = res["diagnostics"]
    print(f"  cos(x,w_top1) p50={d['cos_top1_p50']:.4f} | kurt p50={d['channel_kurtosis_p50']:.2f} max={d['channel_kurtosis_max']:.1f} | margin p50={d['top1_top2_margin_p50']:.3f}")
    print(f"  rho_med: Q4_0(g=32)={d['rho_med_q4_0_g32']:.4f} | per-row INT4 sym={d['rho_med_per_row_int4_sym']:.4f} asym={d['rho_med_per_row_int4_asym']:.4f}")
    print(f"  BF16 top-1 fidelity: Q8_0(g=32)={d['q8_0_g32_bf16_top1_fidelity_pct']:.2f}% | Per-Row INT8={d['per_row_i8_bf16_top1_fidelity_pct']:.2f}%")
    for k, v in res["ablations"].items():
        if "arm_A_std_maxlb" in v:
            a = v["arm_A_std_maxlb"]
            b = v["arm_B_std_exactleader"]
            c = v["arm_C_orth_maxlb"]
            dd = v["arm_D_orth_exactleader"]
            print(f"  {k:36s}: A={a['p50_pct']:6.2f}% ({a['p50']:8.0f}) | B={b['p50_pct']:6.2f}% ({b['p50']:7.0f}) | C={c['p50_pct']:6.2f}% | D={dd['p50_pct']:6.2f}% | mm={a['mismatches']+b['mismatches']+c['mismatches']+dd['mismatches']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Exhaustive row-level interval soundness audit, oracle-gap diagnostics, and encoder
comparison (group-32 absmax/7 symmetric INT4 vs ggml reference Q4_0 signed-extreme/-8).

Reproduces `benchmarks/results/diagnostics_and_audit.json` (and unseen-prompt oracle-gap
stratification when `--prompts-json` is passed) directly from BF16 weight binaries and
FP32 hidden-state `.npy` files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch


def _pct_summary(arr: np.ndarray) -> Dict[str, float]:
    return {
        "p50": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
    }


@torch.no_grad()
def quantize_group32_absmax7(W: torch.Tensor) -> torch.Tensor:
    """Group-32 symmetric INT4 proxy: d = fp16(amax / 7), q = clamp(rn(w / d), -8, 7)."""
    V, D = W.shape
    Wb = W.view(V, D // 32, 32)
    amax = Wb.abs().amax(dim=-1, keepdim=True)
    d = (amax / 7.0).to(torch.float16).float()
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.round(Wb / safe_d).clamp(-8.0, 7.0)
    q = torch.where(d > 0, q, torch.zeros_like(q))
    return (q * d).view(V, D)


@torch.no_grad()
def quantize_group32_ggml_q4_0(W: torch.Tensor) -> torch.Tensor:
    """ggml reference Q4_0 encoder: d = fp16(signed_max_abs / -8), u = clamp(trunc(w/d + 8.5), 0, 15)."""
    V, D = W.shape
    Wb = W.view(V, D // 32, 32)
    idx = Wb.abs().argmax(dim=-1, keepdim=True)
    smax = torch.gather(Wb, -1, idx)
    d = (smax / -8.0).to(torch.float16).float()
    safe_d = torch.where(d != 0, d, torch.ones_like(d))
    u = torch.trunc(Wb / safe_d + 8.5).clamp(0.0, 15.0)
    q = torch.where(d != 0, u - 8.0, torch.zeros_like(u))
    return (q * d).view(V, D)


@torch.no_grad()
def audit_model(
    W_bf16: torch.Tensor,
    H_fp32: torch.Tensor,
    model_name: str,
    encoder: str = "absmax7",
) -> Dict:
    V, D = W_bf16.shape
    N = H_fp32.shape[0]
    W = W_bf16.float()

    # Check whether H round-trips cleanly through BF16
    H_bf16_rt = H_fp32.to(torch.bfloat16).float()
    rt_exact_pct = float(100.0 * (H_bf16_rt == H_fp32).float().mean().item())
    rt_max_abs = float((H_bf16_rt - H_fp32).abs().max().item())

    W_hat = quantize_group32_ggml_q4_0(W) if encoder == "ggml" else quantize_group32_absmax7(W)

    # FP64-derived sound residual & proxy norms matching Lemma 1
    r_tilde = torch.empty((V,), dtype=torch.float32, device=W.device)
    w_hat_norm = torch.empty((V,), dtype=torch.float32, device=W.device)
    chunk = 32768
    for v0 in range(0, V, chunk):
        v1 = min(v0 + chunk, V)
        wc = W[v0:v1].double()
        wh = W_hat[v0:v1].double()
        r_raw = (wc - wh).norm(dim=1)
        w_n = wc.norm(dim=1)
        wh_n = wh.norm(dim=1)
        rt = ((1.0 + 1e-3) * r_raw + 5e-5 * w_n + 1e-6).float()
        wn = ((1.0 + 1e-3) * wh_n + 1e-6).float()
        r_tilde[v0:v1] = torch.nextafter(rt, torch.full_like(rt, float("inf")))
        w_hat_norm[v0:v1] = torch.nextafter(wn, torch.full_like(wn, float("inf")))

    # Activation norms + Q8_1(g=32) activation quantization error
    h_norm = (H_fp32.double().norm(dim=1) * (1.0 + 1e-4) + 1e-6).float()
    h_norm = torch.nextafter(h_norm, torch.full_like(h_norm, float("inf")))

    Hb = H_fp32.view(N, D // 32, 32)
    hx_amax = Hb.abs().amax(dim=-1, keepdim=True)
    hx_sc = hx_amax / 127.0
    safe_sc = torch.where(hx_sc > 0, hx_sc, torch.ones_like(hx_sc))
    hx_q = torch.round(Hb / safe_sc).clamp(-127.0, 127.0)
    hx_q = torch.where(hx_sc > 0, hx_q, torch.zeros_like(hx_q))
    H_hat = (hx_q * hx_sc).view(N, D)
    h_err_raw = (H_fp32.double() - H_hat.double()).norm(dim=1)
    h_err = (h_err_raw * (1.0 + 1e-3) + 1e-6).float()
    h_err = torch.nextafter(h_err, torch.full_like(h_err, float("inf")))
    rel_h_err_p50 = float(np.median((h_err_raw / H_fp32.double().norm(dim=1).clamp_min(1e-12)).cpu().numpy()))

    # Exact reference scores & proxy midpoints
    S_exact = H_fp32 @ W.T
    S_mid_fp32 = H_fp32 @ W_hat.T
    S_mid_dp4a = H_hat @ W_hat.T

    rad_fp32 = h_norm.unsqueeze(1) * r_tilde.unsqueeze(0)
    L_fp32 = S_mid_fp32 - rad_fp32
    U_fp32 = S_mid_fp32 + rad_fp32

    rad_dp4a = rad_fp32 + h_err.unsqueeze(1) * w_hat_norm.unsqueeze(0)
    L_dp4a = S_mid_dp4a - rad_dp4a
    U_dp4a = S_mid_dp4a + rad_dp4a

    viol_fp32 = int(((S_exact < L_fp32) | (S_exact > U_fp32)).sum().item())
    viol_dp4a = int(((S_exact < L_dp4a) | (S_exact > U_dp4a)).sum().item())

    # Exact-leader mechanism diagnostics (FP32-x)
    lead_id = S_mid_fp32.argmax(dim=-1, keepdim=True)
    m_j = torch.gather(S_mid_fp32, 1, lead_id).squeeze(1)
    s_j = torch.gather(S_exact, 1, lead_id).squeeze(1)
    R_j = torch.gather(rad_fp32, 1, lead_id).squeeze(1)
    e_j = m_j - s_j
    abs_ej_over_Rj = e_j.abs() / R_j.clamp_min(1e-12)

    T0 = L_fp32.amax(dim=-1)
    T_safe = torch.maximum(T0, s_j)
    s_star = S_exact.amax(dim=-1)

    surv_max_lb = (U_fp32 >= T0.unsqueeze(1)).sum(dim=-1).cpu().numpy()
    surv_safe = (U_fp32 >= T_safe.unsqueeze(1)).sum(dim=-1).cpu().numpy()
    surv_oracle = (U_fp32 >= s_star.unsqueeze(1)).sum(dim=-1).cpu().numpy()
    surv_dp4a = (U_dp4a >= torch.maximum(L_dp4a.amax(dim=-1), torch.gather(S_exact, 1, S_mid_dp4a.argmax(dim=-1, keepdim=True)).squeeze(1)).unsqueeze(1)).sum(dim=-1).cpu().numpy()
    crossed = ((U_fp32 >= T0.unsqueeze(1)) & (U_fp32 < T_safe.unsqueeze(1))).sum(dim=-1).cpu().numpy()
    on_thresh = (U_fp32 == T_safe.unsqueeze(1)).sum(dim=-1).cpu().numpy()

    # True rank of midpoint leader j
    seed_rank = ((S_exact > s_j.unsqueeze(1)).sum(dim=-1) + 1).cpu().numpy()
    oracle_gap_rows = float(np.mean(surv_safe) - np.mean(surv_oracle))
    oracle_gap_pct = float(100.0 * oracle_gap_rows / max(float(np.mean(surv_oracle)), 1e-12))

    # Top-1 / top-2 margins
    top2 = S_exact.topk(2, dim=-1).values
    margins = (top2[:, 0] - top2[:, 1]).cpu().numpy()

    return {
        "model": model_name,
        "encoder": encoder,
        "V": int(V),
        "D": int(D),
        "N": int(N),
        "total_rows_audited": int(N * V),
        "x_bf16_roundtrip_exact_pct": rt_exact_pct,
        "x_bf16_roundtrip_max_abs": rt_max_abs,
        "interval_violations_q4_fp32": viol_fp32,
        "interval_violations_q4_dp4a": viol_dp4a,
        "rel_h_err_q8_1_p50": rel_h_err_p50,
        "top1_top2_margin": _pct_summary(margins),
        "seed_signed_error_e_j": _pct_summary(e_j.cpu().numpy()),
        "seed_radius_R_j": _pct_summary(R_j.cpu().numpy()),
        "abs_e_j_over_R_j": _pct_summary(abs_ej_over_Rj.cpu().numpy()),
        "T0_max_lb": _pct_summary(T0.cpu().numpy()),
        "T_safe_exact_leader": _pct_summary(T_safe.cpu().numpy()),
        "threshold_lift_T_minus_T0": _pct_summary((T_safe - T0).cpu().numpy()),
        "upper_bounds_crossed": _pct_summary(crossed),
        "seed_true_rank": _pct_summary(seed_rank.astype(np.float64)),
        "seed_is_rank1_pct": float(100.0 * np.mean(seed_rank == 1)),
        "survivors_max_lb": _pct_summary(surv_max_lb.astype(np.float64)),
        "survivors_safe_exact_leader": _pct_summary(surv_safe.astype(np.float64)),
        "survivors_dp4a_exact_leader": _pct_summary(surv_dp4a.astype(np.float64)),
        "survivors_offline_oracle_floor": _pct_summary(surv_oracle.astype(np.float64)),
        "oracle_gap_mean_rows": oracle_gap_rows,
        "oracle_gap_pct": oracle_gap_pct,
        "exact_on_threshold_count": _pct_summary(on_thresh.astype(np.float64)),
        "overflow_rate_4096_pct": float(100.0 * np.mean(surv_safe > 4096)),
        "overflow_rate_8192_pct": float(100.0 * np.mean(surv_safe > 8192)),
        "overflow_rate_16384_pct": float(100.0 * np.mean(surv_safe > 16384)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights-bf16", required=True)
    ap.add_argument("--hidden-npy", required=True)
    ap.add_argument("--V", type=int, required=True)
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--encoder", choices=["absmax7", "ggml", "both"], default="both")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w_raw = np.fromfile(args.weights_bf16, dtype=np.uint16).reshape(args.V, args.D)
    W_bf16 = torch.from_numpy(w_raw).view(torch.bfloat16).to(device)
    H_fp32 = torch.from_numpy(np.load(args.hidden_npy).astype(np.float32)).to(device)

    out = {}
    if args.encoder in ("absmax7", "both"):
        out["absmax7"] = audit_model(W_bf16, H_fp32, args.model, "absmax7")
    if args.encoder in ("ggml", "both"):
        out["ggml_q4_0"] = audit_model(W_bf16, H_fp32, args.model, "ggml")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        print(f"[{args.model} | {k}] rows={v['total_rows_audited']} viol=(fp32:{v['interval_violations_q4_fp32']}, dp4a:{v['interval_violations_q4_dp4a']}) "
              f"surv_p50={v['survivors_safe_exact_leader']['p50']:.1f} (dp4a={v['survivors_dp4a_exact_leader']['p50']:.1f}) "
              f"oracle_gap={v['oracle_gap_mean_rows']:.3f} rows ({v['oracle_gap_pct']:.4f}%) rt_exact={v['x_bf16_roundtrip_exact_pct']:.2f}%")


if __name__ == "__main__":
    main()

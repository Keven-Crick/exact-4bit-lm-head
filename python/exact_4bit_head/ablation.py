# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""2x2 controlled ablation (Arms A/B/C/D), Peel-k held-out calibration, and bit-split cliff."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch


def _summarize_survivors(counts: np.ndarray, V: int, mismatches: int) -> Dict[str, float]:
    return {
        "V": int(V),
        "n_tokens": int(len(counts)),
        "p50": float(np.median(counts)),
        "p50_pct": float(100.0 * np.median(counts) / V),
        "p90": float(np.percentile(counts, 90)),
        "p90_pct": float(100.0 * np.percentile(counts, 90) / V),
        "p99": float(np.percentile(counts, 99)),
        "p99_pct": float(100.0 * np.percentile(counts, 99) / V),
        "max": float(np.max(counts)),
        "max_pct": float(100.0 * np.max(counts) / V),
        "mismatches": int(mismatches),
    }


@torch.no_grad()
def _eval_2x2_arms(
    W_exact: torch.Tensor,   # [V, D] fp32 exact target matrix
    W_hat: torch.Tensor,     # [V, D] fp32 screening proxy matrix
    H: torch.Tensor,         # [N, D] fp32 hidden states
    K: int = 1,
    peel_mask: torch.Tensor | None = None,
) -> Dict[str, Dict[str, float]]:
    """Run the 2x2 controlled ablation:
    - Arm A: Std CS + max(lb)       (concurrent baseline screening rule)
    - Arm B: Std CS + exact_leader  (Theorem 1: factor-of-2 margin collapse)
    - Arm C: Orth CS + max(lb)      (mean-direction orthogonalized residual)
    - Arm D: Orth CS + exact_leader (both combined; isolates <1% Orth CS contribution)
    """
    V, D = W_exact.shape
    N = H.shape[0]
    device = W_exact.device

    # Residual E = W_exact - W_hat (zeroed on peeled channels when peel_mask is provided)
    E = W_exact - W_hat
    if peel_mask is not None:
        E = E * (~peel_mask).to(E.dtype).unsqueeze(0)

    # Standard CS residual norm: r_std[i] = ||e_i||_2 (computed in FP64 on chunks for soundness)
    r_std = torch.empty((V,), dtype=torch.float32, device=device)
    # Orth CS residual norm: orthogonalize E against unit mean direction u = mean(W_exact) / ||mean||
    w_mean = W_exact.double().mean(dim=0)
    u_dir = (w_mean / w_mean.norm().clamp_min(1e-12)).float()
    if peel_mask is not None:
        u_dir = u_dir * (~peel_mask).float()
        u_norm = u_dir.norm()
        if u_norm > 1e-12:
            u_dir = u_dir / u_norm

    alpha_u = torch.empty((V,), dtype=torch.float32, device=device)
    r_orth = torch.empty((V,), dtype=torch.float32, device=device)

    chunk = 32768
    for v0 in range(0, V, chunk):
        v1 = min(v0 + chunk, V)
        ec = E[v0:v1].double()
        w_n = W_exact[v0:v1].double().norm(dim=1)
        r_raw = ec.norm(dim=1)
        # Sound Higham binary32 rounding slack
        r_std[v0:v1] = ((1.0 + 1e-3) * r_raw + 5e-5 * w_n + 1e-6).float()

        proj = (ec @ u_dir.double())
        alpha_u[v0:v1] = proj.float()
        ec_orth = ec - proj.unsqueeze(1) * u_dir.double().unsqueeze(0)
        r_orth[v0:v1] = ((1.0 + 1e-3) * ec_orth.norm(dim=1) + 5e-5 * w_n + 1e-6).float()

    # Exact target logits & ground-truth top-K
    S_exact = H @ W_exact.T  # [N, V]
    gt_vals, gt_ids = S_exact.topk(K, dim=-1)

    # Midpoint logits S_hat = H @ W_hat^T
    S_hat = H @ W_hat.T

    # Norms of H (on non-peeled coordinates R if peel_mask is provided)
    H_r = H * (~peel_mask).float().unsqueeze(0) if peel_mask is not None else H
    h_norm = (H_r.double().norm(dim=1) * (1.0 + 1e-4) + 1e-6).float()  # [N]

    hu = H_r @ u_dir  # [N]
    H_orth = H_r - hu.unsqueeze(1) * u_dir.unsqueeze(0)
    h_orth_norm = (H_orth.double().norm(dim=1) * (1.0 + 1e-4) + 1e-6).float()

    # Bounds for Std CS and Orth CS
    rad_std = h_norm.unsqueeze(1) * r_std.unsqueeze(0)  # [N, V]
    U_std = S_hat + rad_std
    L_std = S_hat - rad_std

    S_orth = S_hat + hu.unsqueeze(1) * alpha_u.unsqueeze(0)
    rad_orth = h_orth_norm.unsqueeze(1) * r_orth.unsqueeze(0)
    U_orth = S_orth + rad_orth
    L_orth = S_orth - rad_orth

    def _run_arm(S_mid: torch.Tensor, L: torch.Tensor, U: torch.Tensor, exact_leader: bool):
        if exact_leader:
            _, lead_ids = S_mid.topk(K, dim=-1)
            lead_exact = torch.gather(S_exact, 1, lead_ids)
            tau = lead_exact.min(dim=-1, keepdim=True).values
            if K == 1:
                # Theorem 1 safe threshold: T = max(T_0, s_j)
                tau = torch.maximum(tau, L.amax(dim=-1, keepdim=True))
        else:
            # max(lb) / K-th largest lower bound
            tau = L.topk(K, dim=-1).values[:, -1:]
        surv_mask = U >= tau
        counts = surv_mask.sum(dim=-1).cpu().numpy()
        # Verify 100% retention of all ground-truth top-K winners
        gt_retained = torch.gather(surv_mask, 1, gt_ids).all(dim=-1)
        mismatches = int((~gt_retained).sum().item())
        return _summarize_survivors(counts, V, mismatches)

    return {
        "arm_A_std_maxlb":       _run_arm(S_hat,  L_std,  U_std,  exact_leader=False),
        "arm_B_std_exactleader": _run_arm(S_hat,  L_std,  U_std,  exact_leader=True),
        "arm_C_orth_maxlb":      _run_arm(S_orth, L_orth, U_orth, exact_leader=False),
        "arm_D_orth_exactleader":_run_arm(S_orth, L_orth, U_orth, exact_leader=True),
    }


@torch.no_grad()
def quantize_q4_0_g32(W: torch.Tensor) -> torch.Tensor:
    """Dequantized Q4_0 (group size 32, fp16 scale, symmetric 4-bit [-8, 7]) proxy."""
    V, D = W.shape
    Wb = W.view(V, D // 32, 32)
    amax = Wb.abs().amax(dim=-1, keepdim=True)
    d = (amax / 7.0).to(torch.float16).float()
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.round(Wb / safe_d).clamp(-8.0, 7.0)
    q = torch.where(d > 0, q, torch.zeros_like(q))
    return (q * d).view(V, D)


@torch.no_grad()
def quantize_per_row_int4(W: torch.Tensor, asymmetric: bool = False) -> torch.Tensor:
    """Per-row INT4 without group scales (matches bbopen 4-bit screening baseline)."""
    if not asymmetric:
        amax = W.abs().amax(dim=-1, keepdim=True)
        d = amax / 7.0
        safe_d = torch.where(d > 0, d, torch.ones_like(d))
        q = torch.round(W / safe_d).clamp(-8.0, 7.0)
        q = torch.where(d > 0, q, torch.zeros_like(q))
        return q * d
    wmin = W.amin(dim=-1, keepdim=True)
    wmax = W.amax(dim=-1, keepdim=True)
    d = (wmax - wmin) / 15.0
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.round((W - wmin) / safe_d).clamp(0.0, 15.0)
    return wmin + q * d


@torch.no_grad()
def quantize_q8_0_g32_and_split(W: torch.Tensor, hi_bits: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (W_q8_0_exact, W_hi_midpoint) for Q8_0(g=32) split into hi_bits + (8-hi_bits)."""
    V, D = W.shape
    Wb = W.view(V, D // 32, 32)
    amax = Wb.abs().amax(dim=-1, keepdim=True)
    d = (amax / 127.0).to(torch.float16).float()
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.round(Wb / safe_d).clamp(-127.0, 127.0)
    q = torch.where(d > 0, q, torch.zeros_like(q))
    W_q8 = (q * d).view(V, D)

    lo_bits = 8 - hi_bits
    step = float(1 << lo_bits)
    half_step = 0.5 * (step - 1.0)
    u = q + 128.0
    h = torch.floor(u / step)
    q_mid = h * step - 128.0 + half_step
    W_mid = (q_mid * d).view(V, D)
    return W_q8, W_mid


@torch.no_grad()
def quantize_per_row_i8_and_split(W: torch.Tensor, hi_bits: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (W_i8_exact, W_hi_midpoint) for per-row INT8 split into hi_bits + (8-hi_bits)."""
    amax = W.abs().amax(dim=-1, keepdim=True)
    d = amax / 127.0
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.round(W / safe_d).clamp(-127.0, 127.0)
    q = torch.where(d > 0, q, torch.zeros_like(q))
    W_i8 = q * d

    lo_bits = 8 - hi_bits
    step = float(1 << lo_bits)
    half_step = 0.5 * (step - 1.0)
    u = q + 128.0
    h = torch.floor(u / step)
    q_mid = h * step - 128.0 + half_step
    W_mid = q_mid * d
    return W_i8, W_mid


@torch.no_grad()
def run_full_model_ablation(
    W_bf16: torch.Tensor,   # [V, D] bfloat16 on CUDA
    H_fp32: torch.Tensor,   # [N, D] float32 on CUDA
    model_name: str,
) -> Dict:
    """Run complete 2x2 ablation, Peel-32/64 held-out evaluation, and 4+4/3+5/2+6 bit-split cliff."""
    V, D = W_bf16.shape
    N = H_fp32.shape[0]
    W = W_bf16.float()

    # Model / hidden-state geometry diagnostics
    S_bf16 = H_fp32 @ W.T
    top2 = S_bf16.topk(2, dim=-1)
    top1_ids = top2.indices[:, 0]
    margins = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy()
    w_top = W[top1_ids]
    cos_top1 = ((H_fp32 * w_top).sum(dim=-1) / (H_fp32.norm(dim=-1) * w_top.norm(dim=-1))).cpu().numpy()

    H_np = H_fp32.cpu().numpy()
    centered = H_np - H_np.mean(axis=1, keepdims=True)
    kurt = (centered ** 4).mean(axis=1) / ((centered ** 2).mean(axis=1) ** 2)

    results: Dict = {
        "model": model_name,
        "V": int(V),
        "D": int(D),
        "N": int(N),
        "diagnostics": {
            "cos_top1_p50": float(np.median(cos_top1)),
            "cos_top1_p10": float(np.percentile(cos_top1, 10)),
            "cos_top1_p90": float(np.percentile(cos_top1, 90)),
            "channel_kurtosis_p50": float(np.median(kurt)),
            "channel_kurtosis_max": float(np.max(kurt)),
            "top1_top2_margin_p50": float(np.median(margins)),
            "h_norm_p50": float(np.median(np.linalg.norm(H_np, axis=1))),
        },
        "ablations": {},
    }

    # 1) BF16 -> Q4_0(g=32)
    W_q4 = quantize_q4_0_g32(W)
    results["ablations"]["bf16_to_q4_0_g32_k1"] = _eval_2x2_arms(W, W_q4, H_fp32, K=1)
    results["ablations"]["bf16_to_q4_0_g32_k10"] = _eval_2x2_arms(W, W_q4, H_fp32, K=10)
    # Relative residual radius rho_med for Q4_0(g=32)
    rho_q4 = ((W - W_q4).norm(dim=-1) / W.norm(dim=-1).clamp_min(1e-12)).median().item()
    results["diagnostics"]["rho_med_q4_0_g32"] = float(rho_q4)
    del W_q4

    # 2) BF16 -> Per-Row INT4 (symmetric & asymmetric — concurrent baseline)
    W_i4_sym = quantize_per_row_int4(W, asymmetric=False)
    rho_i4_sym = ((W - W_i4_sym).norm(dim=-1) / W.norm(dim=-1).clamp_min(1e-12)).median().item()
    results["diagnostics"]["rho_med_per_row_int4_sym"] = float(rho_i4_sym)
    results["ablations"]["bf16_to_per_row_int4_sym_k1"] = _eval_2x2_arms(W, W_i4_sym, H_fp32, K=1)
    del W_i4_sym

    W_i4_asym = quantize_per_row_int4(W, asymmetric=True)
    rho_i4_asym = ((W - W_i4_asym).norm(dim=-1) / W.norm(dim=-1).clamp_min(1e-12)).median().item()
    results["diagnostics"]["rho_med_per_row_int4_asym"] = float(rho_i4_asym)
    results["ablations"]["bf16_to_per_row_int4_asym_k1"] = _eval_2x2_arms(W, W_i4_asym, H_fp32, K=1)
    del W_i4_asym

    # 3) Q8_0(g=32) -> 4+4 lossless nibble-split
    W_q8, W_q8_hi4 = quantize_q8_0_g32_and_split(W, hi_bits=4)
    q8_top1 = (H_fp32 @ W_q8.T).argmax(dim=-1)
    results["diagnostics"]["q8_0_g32_bf16_top1_fidelity_pct"] = float(100.0 * (q8_top1 == top1_ids).float().mean().item())
    results["ablations"]["q8_0_g32_4p4_k1"]  = _eval_2x2_arms(W_q8, W_q8_hi4, H_fp32, K=1)
    results["ablations"]["q8_0_g32_4p4_k10"] = _eval_2x2_arms(W_q8, W_q8_hi4, H_fp32, K=10)
    results["ablations"]["q8_0_g32_4p4_k16"] = _eval_2x2_arms(W_q8, W_q8_hi4, H_fp32, K=16)
    del W_q8, W_q8_hi4

    # 4) Per-Row INT8 -> 4+4, 3+5, 2+6 (real-state bit-split cliff!)
    W_i8, W_i8_hi4 = quantize_per_row_i8_and_split(W, hi_bits=4)
    i8_top1 = (H_fp32 @ W_i8.T).argmax(dim=-1)
    results["diagnostics"]["per_row_i8_bf16_top1_fidelity_pct"] = float(100.0 * (i8_top1 == top1_ids).float().mean().item())
    results["ablations"]["per_row_i8_4p4_k1"] = _eval_2x2_arms(W_i8, W_i8_hi4, H_fp32, K=1)

    # Contiguous held-out token split: calibrate Peel-k on [0, N/2), evaluate on disjoint [N/2, N)
    # Also evaluate unpeeled Peel-0 on the exact same [N/2, N) held-out slice for paired comparison!
    n_cal = N // 2
    H_cal, H_test = H_fp32[:n_cal], H_fp32[n_cal:]
    results["ablations"]["per_row_i8_4p4_heldout64_peel0_k1"] = _eval_2x2_arms(W_i8, W_i8_hi4, H_test, K=1)
    ch_energy = (H_cal.double() ** 2).sum(dim=0)
    for peel_k in (32, 64):
        top_ch = torch.topk(ch_energy, peel_k).indices
        mask = torch.zeros((D,), dtype=torch.bool, device=W.device)
        mask[top_ch] = True
        W_hat_peel = W_i8_hi4.clone()
        W_hat_peel[:, mask] = W_i8[:, mask]
        test_e_tot = (H_test.double() ** 2).sum(dim=1)
        test_e_rest = (H_test[:, ~mask].double() ** 2).sum(dim=1)
        energy_removed_pct = float(np.median(((1.0 - (test_e_rest / test_e_tot)) * 100.0).cpu().numpy()))
        norm_reduction = float(np.median(torch.sqrt(test_e_rest / test_e_tot).cpu().numpy()))
        ab = _eval_2x2_arms(W_i8, W_hat_peel, H_test, K=1, peel_mask=mask)
        ab["heldout_norm_ratio_rest_to_full_p50"] = norm_reduction
        ab["heldout_energy_removed_pct_p50"] = energy_removed_pct
        ab["peel_lo_only_pct_of_codes"] = float(100.0 * (peel_k / 2.0) / D)
        ab["total_allocated_overhead_pct"] = float(100.0 * (peel_k / 2.0 + 12.0) / (D + 4.0))
        results["ablations"][f"per_row_i8_4p4_peel{peel_k}_heldout_k1"] = ab
        ab_k10 = _eval_2x2_arms(W_i8, W_hat_peel, H_test, K=10, peel_mask=mask)
        results["ablations"][f"per_row_i8_4p4_peel{peel_k}_heldout_k10"] = ab_k10
        del W_hat_peel
    del W_i8, W_i8_hi4

    # 3+5 and 2+6 bit-split cliff on Per-Row INT8 & Q8_0(g=32)
    for hi_bits in (3, 2):
        W_i8_c, W_i8_hic = quantize_per_row_i8_and_split(W, hi_bits=hi_bits)
        results["ablations"][f"per_row_i8_{hi_bits}p{8-hi_bits}_k1"] = _eval_2x2_arms(W_i8_c, W_i8_hic, H_fp32, K=1)
        del W_i8_c, W_i8_hic

        W_q8_c, W_q8_hic = quantize_q8_0_g32_and_split(W, hi_bits=hi_bits)
        results["ablations"][f"q8_0_g32_{hi_bits}p{8-hi_bits}_k1"] = _eval_2x2_arms(W_q8_c, W_q8_hic, H_fp32, K=1)
        del W_q8_c, W_q8_hic

    return results

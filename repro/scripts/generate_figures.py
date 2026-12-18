#!/usr/bin/env python3
"""Generate pure-vector PDF figures for the v3.3 (v1.0.1) manuscript from verified receipts.

Outputs:
  - latex/figures/fig1_v101_gb10_paired_timing.pdf
  - latex/figures/fig2_v101_version_parity_and_k10_fallback.pdf
  - latex/figures/fig3_v101_dual_gpu_real_weight_qwen4.pdf

All figures use TrueType font embedding (pdf.fonttype = 42, ps.fonttype = 42),
zero Type-3 fonts, and zero embedded raster images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def configure_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })


def cell_lookup(cells: list[dict]) -> dict[tuple[int, str, int, int, str], dict]:
    return {(c["V"], c["mode"], c["M"], c["K"], c["case"]): c for c in cells}


def make_fig1(data: dict, out_path: Path) -> None:
    lut = cell_lookup(data["cells"])
    configs = [
        (248320, "dp4a", 1, "DP4A\nM=1"),
        (248320, "fp32", 1, "FP32\nM=1"),
        (248320, "dp4a", 4, "DP4A\nM=4"),
        (248320, "dp4a", 8, "DP4A\nM=8"),
        (200058, "dp4a", 1, "DP4A\nM=1"),
        (200058, "fp32", 1, "FP32\nM=1"),
        (200058, "dp4a", 4, "DP4A\nM=4"),
        (200058, "dp4a", 8, "DP4A\nM=8"),
    ]
    labels = [c[3] for c in configs]
    x = np.arange(len(configs))
    w = 0.26

    dense_med, dense_lo, dense_hi = [], [], []
    abs_med, abs_lo, abs_hi = [], [], []
    ggml_med, ggml_lo, ggml_hi = [], [], []

    sp_abs_med, sp_abs_lo, sp_abs_hi = [], [], []
    sp_ggml_med, sp_ggml_lo, sp_ggml_hi = [], [], []

    for V, mode, M, _ in configs:
        ca = lut[(V, mode, M, 1, "abs")]
        cg = lut[(V, mode, M, 1, "ggml")]
        dense_med.append(cg["A_ms"]["median"])
        dense_lo.append(cg["A_ms"]["median"] - cg["A_ms"]["p25"])
        dense_hi.append(cg["A_ms"]["p75"] - cg["A_ms"]["median"])

        abs_med.append(ca["B_ms"]["median"])
        abs_lo.append(ca["B_ms"]["median"] - ca["B_ms"]["p25"])
        abs_hi.append(ca["B_ms"]["p75"] - ca["B_ms"]["median"])

        ggml_med.append(cg["B_ms"]["median"])
        ggml_lo.append(cg["B_ms"]["median"] - cg["B_ms"]["p25"])
        ggml_hi.append(cg["B_ms"]["p75"] - cg["B_ms"]["median"])

        sp_abs_med.append(ca["speed"]["median"])
        sp_abs_lo.append(ca["speed"]["median"] - ca["speed"]["p25"])
        sp_abs_hi.append(ca["speed"]["p75"] - ca["speed"]["median"])

        sp_ggml_med.append(cg["speed"]["median"])
        sp_ggml_lo.append(cg["speed"]["median"] - cg["speed"]["p25"])
        sp_ggml_hi.append(cg["speed"]["p75"] - cg["speed"]["median"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.15), constrained_layout=True)

    c_dense = "#5C6B73"
    c_abs = "#1F6F8B"
    c_ggml = "#D95F02"
    err_kw = dict(ecolor="#222222", elinewidth=0.9, capsize=2.0, capthick=0.9)

    ax1.bar(x - w, dense_med, width=w, color=c_dense, label="Dense BF16 Ref (A)",
            yerr=[dense_lo, dense_hi], error_kw=err_kw, zorder=3)
    ax1.bar(x, abs_med, width=w, color=c_abs, label="v1.0.1 ABSMAX_DIV7 (B)",
            yerr=[abs_lo, abs_hi], error_kw=err_kw, zorder=3)
    ax1.bar(x + w, ggml_med, width=w, color=c_ggml, label="v1.0.1 Fixed GGML_Q4_0 (B)",
            yerr=[ggml_lo, ggml_hi], error_kw=err_kw, zorder=3)

    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Forward Latency (ms, median & IQR)")
    ax1.set_title("(a) K=1 Forward Latency (GB10 sm_121, Synthetic Fixtures)")
    ax1.set_ylim(0, 12.2)
    ax1.text(1.5, 9.75, "Qwen-shape\n(248,320 x 2,048)", ha="center", va="top",
             fontsize=7.4, color="#333333", fontweight="bold")
    ax1.text(5.5, 9.75, "Inkling-shape\n(200,058 x 2,304)", ha="center", va="top",
             fontsize=7.4, color="#333333", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95,
               edgecolor="#CCCCCC", fontsize=7.0, columnspacing=1.0, handletextpad=0.45)

    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, sp_abs_med, width=w2, color=c_abs,
                 label="ABSMAX_DIV7 (median 3.013x)",
                 yerr=[sp_abs_lo, sp_abs_hi], error_kw=err_kw, zorder=3)
    b2 = ax2.bar(x + w2 / 2, sp_ggml_med, width=w2, color=c_ggml,
                 label="Fixed GGML_Q4_0 (median 3.038x)",
                 yerr=[sp_ggml_lo, sp_ggml_hi], error_kw=err_kw, zorder=3)

    grp_abs = next(g for g in data["groups"] if g["case"] == "abs" and g["K"] == 1)
    grp_ggml = next(g for g in data["groups"] if g["case"] == "ggml" and g["K"] == 1)
    ax2.axhline(grp_abs["speed_cell_medians"]["median"], color=c_abs,
                linestyle="--", linewidth=1.0, alpha=0.85, zorder=2)
    ax2.axhline(grp_ggml["speed_cell_medians"]["median"], color=c_ggml,
                linestyle="-.", linewidth=1.0, alpha=0.85, zorder=2)
    ax2.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)

    for idx, (ba, bg) in enumerate(zip(b1, b2)):
        ax2.text(ba.get_x() + ba.get_width() / 2.0,
                 ba.get_height() + sp_abs_hi[idx] + 0.14,
                 f"{ba.get_height():.2f}x", ha="center", va="bottom",
                 fontsize=6.5, color="#222222", rotation=90)
        ax2.text(bg.get_x() + bg.get_width() / 2.0,
                 bg.get_height() + sp_ggml_hi[idx] + 0.14,
                 f"{bg.get_height():.2f}x", ha="center", va="bottom",
                 fontsize=6.5, color="#222222", rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Paired Dense / Screened Ratio (A/B)")
    ax2.set_title("(b) K=1 Paired A/B Ratios (160/160 Wins, 0/560 Fallbacks)")
    ax2.set_ylim(0, 8.2)
    ax2.text(1.5, 7.12, "Qwen-shape", ha="center", va="top",
             fontsize=7.4, color="#333333", fontweight="bold")
    ax2.text(5.5, 7.12, "Inkling-shape", ha="center", va="top",
             fontsize=7.4, color="#333333", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95,
               edgecolor="#CCCCCC", fontsize=7.0, columnspacing=1.0, handletextpad=0.45)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def make_fig2(data: dict, out_path: Path) -> None:
    lut = cell_lookup(data["cells"])

    delta_specs = [
        (248320, "dp4a", 1, 1,  "Q4  DP4A M=1 K=1"),
        (248320, "fp32", 1, 1,  "Q4  FP32 M=1 K=1"),
        (248320, "dp4a", 4, 1,  "Q4  DP4A M=4 K=1"),
        (248320, "dp4a", 8, 1,  "Q4  DP4A M=8 K=1"),
        (248320, "dp4a", 1, 10, "Q4  DP4A M=1 K=10*"),
        (248320, "fp32", 1, 10, "Q4  FP32 M=1 K=10*"),
        (248320, "dp4a", 4, 10, "Q4  DP4A M=4 K=10*"),
        (248320, "dp4a", 8, 10, "Q4  DP4A M=8 K=10*"),
        (200058, "dp4a", 1, 1,  "Ink DP4A M=1 K=1"),
        (200058, "fp32", 1, 1,  "Ink FP32 M=1 K=1"),
        (200058, "dp4a", 4, 1,  "Ink DP4A M=4 K=1"),
        (200058, "dp4a", 8, 1,  "Ink DP4A M=8 K=1"),
        (200058, "dp4a", 1, 10, "Ink DP4A M=1 K=10*"),
        (200058, "fp32", 1, 10, "Ink FP32 M=1 K=10*"),
        (200058, "dp4a", 4, 10, "Ink DP4A M=4 K=10*"),
        (200058, "dp4a", 8, 10, "Ink DP4A M=8 K=10*"),
    ]
    y_pos = np.arange(len(delta_specs))
    d_med, d_lo, d_hi, d_colors = [], [], [], []
    for V, mode, M, K, _ in delta_specs:
        c = lut[(V, mode, M, K, "delta")]
        lc = c["latency_change_pct"]
        med = lc["median"]
        d_med.append(med)
        d_lo.append(med - lc["p25"])
        d_hi.append(lc["p75"] - med)
        if K == 10:
            d_colors.append("#7F8C8D")
        elif med < 0:
            d_colors.append("#1B9E77")
        else:
            d_colors.append("#C0392B")

    k10_specs = [
        (248320, "dp4a", 1, "DP4A\nM=1"),
        (248320, "fp32", 1, "FP32\nM=1"),
        (248320, "dp4a", 4, "DP4A\nM=4"),
        (248320, "dp4a", 8, "DP4A\nM=8"),
        (200058, "dp4a", 1, "DP4A\nM=1"),
        (200058, "fp32", 1, "FP32\nM=1"),
        (200058, "dp4a", 4, "DP4A\nM=4"),
        (200058, "dp4a", 8, "DP4A\nM=8"),
    ]
    xk = np.arange(len(k10_specs))
    k_abs_med, k_abs_lo, k_abs_hi, k_abs_raw = [], [], [], []
    k_ggml_med, k_ggml_lo, k_ggml_hi, k_ggml_raw = [], [], [], []
    for V, mode, M, _ in k10_specs:
        ca = lut[(V, mode, M, 10, "abs")]
        cg = lut[(V, mode, M, 10, "ggml")]
        k_abs_med.append(ca["speed"]["median"])
        k_abs_lo.append(ca["speed"]["median"] - ca["speed"]["p25"])
        k_abs_hi.append(ca["speed"]["p75"] - ca["speed"]["median"])
        k_abs_raw.append(ca["raw"]["median"])

        k_ggml_med.append(cg["speed"]["median"])
        k_ggml_lo.append(cg["speed"]["median"] - cg["speed"]["p25"])
        k_ggml_hi.append(cg["speed"]["p75"] - cg["speed"]["median"])
        k_ggml_raw.append(cg["raw"]["median"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.55),
                                   gridspec_kw={"width_ratios": [1.08, 1.0]},
                                   constrained_layout=True)

    err_kw = dict(ecolor="#222222", elinewidth=0.85, capsize=1.8, capthick=0.85)

    ax1.barh(y_pos, d_med, height=0.68, color=d_colors,
             xerr=[d_lo, d_hi], error_kw=err_kw, zorder=3)
    ax1.axvline(0.0, color="#222222", linewidth=1.0, zorder=4)
    grp_delta = next(g for g in data["groups"] if g["case"] == "delta" and g["K"] is None)
    med_delta = grp_delta["change_cell_medians"]["median"]
    ax1.axvline(med_delta, color="#1F6F8B", linestyle="--", linewidth=1.0, zorder=4,
                label=f"16-cell median ({med_delta:+.3f}%)")
    ax1.axhline(7.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)

    for idx, val in enumerate(d_med):
        ha = "right" if val < 0 else "left"
        offset = -(d_lo[idx] + 0.30) if val < 0 else (d_hi[idx] + 0.30)
        ax1.text(val + offset, idx, f"{val:+.2f}%", va="center", ha=ha,
                 fontsize=6.5, color="#222222")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[4] for s in delta_specs], fontsize=7.1)
    ax1.invert_yaxis()
    ax1.set_xlim(-12.2, 8.2)
    ax1.set_ylim(16.0, -0.7)
    ax1.set_xlabel("Paired Latency Change 100(B/A - 1) [%]; negative = v1.0.1 faster")
    ax1.set_title("(a) Default ABSMAX v1.0.0 -> v1.0.1 (80/82 .text identical)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
               fontsize=7.0)
    ax1.text(-11.8, 15.85, "*K=10 cells are 100% cap-overflow exact fallback.",
             fontsize=6.6, color="#444444", style="italic", va="bottom")

    c_abs = "#1F6F8B"
    c_ggml = "#D95F02"
    w2 = 0.36
    b1 = ax2.bar(xk - w2 / 2, k_abs_med, width=w2, color=c_abs,
                 label="ABSMAX_DIV7 (med 0.942x; 159k-193k raw)",
                 yerr=[k_abs_lo, k_abs_hi], error_kw=err_kw, zorder=3)
    b2 = ax2.bar(xk + w2 / 2, k_ggml_med, width=w2, color=c_ggml,
                 label="Fixed GGML_Q4_0 (med 0.940x; 121k-149k raw)",
                 yerr=[k_ggml_lo, k_ggml_hi], error_kw=err_kw, zorder=3)

    ax2.axhline(1.0, color="#222222", linestyle="-", linewidth=0.9, zorder=2)
    ax2.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0, zorder=2)

    for idx, (bar_a, bar_g) in enumerate(zip(b1, b2)):
        ax2.text(bar_a.get_x() + bar_a.get_width() / 2,
                 bar_a.get_height() + k_abs_hi[idx] + 0.03,
                 f"{k_abs_raw[idx]/1000:.0f}k", ha="center", va="bottom",
                 fontsize=6.2, color=c_abs, rotation=90)
        ax2.text(bar_g.get_x() + bar_g.get_width() / 2,
                 bar_g.get_height() + k_ggml_hi[idx] + 0.03,
                 f"{k_ggml_raw[idx]/1000:.0f}k", ha="center", va="bottom",
                 fontsize=6.2, color=c_ggml, rotation=90)

    ax2.set_xticks(xk)
    ax2.set_xticklabels([s[3] for s in k10_specs])
    ax2.set_ylabel("Paired Dense / Screened Ratio (A/B)")
    ax2.set_title("(b) K=10 Hard-Negative Overflow (560/560 Exact Fallback)")
    ax2.set_ylim(0, 1.66)
    ax2.text(1.5, 1.36, "Qwen-shape", ha="center", va="top",
             fontsize=7.3, color="#333333", fontweight="bold")
    ax2.text(5.5, 1.36, "Inkling-shape", ha="center", va="top",
             fontsize=7.3, color="#333333", fontweight="bold")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
               fontsize=6.9)
    ax2.text(3.5, 0.07, "Bar labels = median raw survivors (all >> cap 16,384)",
             ha="center", va="bottom", fontsize=6.6, color="#222222",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", alpha=0.92,
                       edgecolor="#CCCCCC"), zorder=5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def make_fig3(real_gb10: dict, sm120: dict, out_path: Path) -> None:
    """3-panel dual-GPU real-weight Qwen4 figure: summed vs median ratios + cross-GPU fallbacks."""
    gb10_lut = {
        (c["encoder"], c["mode"], c["M"], c["K"]): c
        for c in real_gb10["cells"]
        if c["phase"] == "census"
    }
    s120_lut = {
        ("abs" if c["encoder"] == "E4H_ENC_ABSMAX_DIV7" else "ggml",
         c["mode"].lower(), c["M"], c["K"]): c
        for c in sm120["cells"]
    }

    configs = [
        ("dp4a", 1, 1,  "K=1\nDP4A M=1"),
        ("dp4a", 1, 10, "K=10\nDP4A M=1"),
        ("fp32", 1, 10, "K=10\nFP32 M=1"),
        ("dp4a", 4, 10, "K=10\nDP4A M=4"),
        ("dp4a", 8, 10, "K=10\nDP4A M=8"),
    ]
    x = np.arange(len(configs))
    w = 0.35

    c_abs = "#1F6F8B"
    c_ggml = "#D95F02"

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.2, 3.95),
        gridspec_kw={"width_ratios": [1.18, 1.18, 0.96]},
        constrained_layout=True,
    )

    def plot_ratio_panel(ax, lut, sum_key: str, med_key: str, title: str, show_ylabel: bool) -> None:
        abs_sum = [lut[("abs", m, M, K)][sum_key] for m, M, K, _ in configs]
        ggm_sum = [lut[("ggml", m, M, K)][sum_key] for m, M, K, _ in configs]
        abs_med = [lut[("abs", m, M, K)][med_key] for m, M, K, _ in configs]
        ggm_med = [lut[("ggml", m, M, K)][med_key] for m, M, K, _ in configs]

        xa = x - w / 2
        xg = x + w / 2

        ax.bar(xa, abs_sum, width=w, color=c_abs, alpha=0.90, edgecolor="#164E63",
               linewidth=0.6, zorder=3)
        ax.bar(xg, ggm_sum, width=w, color=c_ggml, alpha=0.90, edgecolor="#9A3412",
               linewidth=0.6, zorder=3)

        # Vertical stems connecting summed bar top to median diamond
        for i in range(len(configs)):
            ax.plot([xa[i], xa[i]], [abs_sum[i], abs_med[i]], color="#164E63",
                    linewidth=0.9, linestyle=":", zorder=4)
            ax.plot([xg[i], xg[i]], [ggm_sum[i], ggm_med[i]], color="#9A3412",
                    linewidth=0.9, linestyle=":", zorder=4)

        ax.scatter(xa, abs_med, marker="D", s=26, facecolor="#FFFFFF",
                   edgecolor="#164E63", linewidth=1.25, zorder=5)
        ax.scatter(xg, ggm_med, marker="D", s=26, facecolor="#FFFFFF",
                   edgecolor="#9A3412", linewidth=1.25, zorder=5)

        # Crisp labels: summed inside bar (never colliding with diamond), median above max(bar, diamond)
        for i in range(len(configs)):
            # Summed ratio inside bar (white bold); if diamond sits inside bar, place label cleanly below diamond
            ya_bar = min(abs_sum[i] * 0.48, abs_med[i] * 0.46) if abs_med[i] < abs_sum[i] else max(0.55, abs_sum[i] * 0.48)
            yg_bar = min(ggm_sum[i] * 0.48, ggm_med[i] * 0.46) if ggm_med[i] < ggm_sum[i] else max(0.55, ggm_sum[i] * 0.48)
            ax.text(xa[i], ya_bar, f"{abs_sum[i]:.2f}x",
                    ha="center", va="center", fontsize=5.9, color="#FFFFFF",
                    fontweight="bold", rotation=90, zorder=6)
            ax.text(xg[i], yg_bar, f"{ggm_sum[i]:.2f}x",
                    ha="center", va="center", fontsize=5.9, color="#FFFFFF",
                    fontweight="bold", rotation=90, zorder=6)

            # Median label cleanly above the higher of bar/diamond
            ya_lbl = max(abs_sum[i], abs_med[i]) + 0.45
            yg_lbl = max(ggm_sum[i], ggm_med[i]) + 0.45
            dx_a = -0.05 if i == 0 else 0.0
            dx_g = +0.05 if i == 0 else 0.0
            ax.text(xa[i] + dx_a, ya_lbl, f"{abs_med[i]:.2f}",
                    ha="center", va="bottom", fontsize=6.0, color="#164E63",
                    fontweight="bold", zorder=6)
            ax.text(xg[i] + dx_g, yg_lbl, f"{ggm_med[i]:.2f}",
                    ha="center", va="bottom", fontsize=6.0, color="#9A3412",
                    fontweight="bold", zorder=6)

        ax.axhline(1.0, color="#333333", linewidth=0.8, linestyle="-", zorder=2)
        ax.axvline(0.5, color="#888888", linewidth=0.9, linestyle=":", zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([c[3] for c in configs], fontsize=6.9)
        ax.set_ylim(0, 16.5)
        ax.set_title(title)
        if show_ylabel:
            ax.set_ylabel("Dense / Screened Ratio (x)")

        handles = [
            Patch(facecolor=c_abs, edgecolor="#164E63", label="ABSMAX sum(D)/sum(S)"),
            Patch(facecolor=c_ggml, edgecolor="#9A3412", label="GGML sum(D)/sum(S)"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF",
                   markeredgecolor="#222222", markersize=5.0, markeredgewidth=1.2,
                   label="med(D)/med(S) (hides tail)"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.95,
                  edgecolor="#CCCCCC", fontsize=6.4, handletextpad=0.45, borderpad=0.35)

    plot_ratio_panel(
        ax1, gb10_lut, "summed_ratio", "ratio_medians",
        "(a) GB10 (sm_121) All-128 Census", show_ylabel=True,
    )
    plot_ratio_panel(
        ax2, s120_lut, "abba20_sum_ratio", "abba20_median_ratio",
        "(b) RTX 5070 Ti (sm_120) 20-Pair AB/BA", show_ylabel=False,
    )

    # Panel (c): Cross-GPU identical census fallback rates (/128 states)
    fb_specs = [
        ("dp4a", 1,  "K=1\nDP4A"),
        ("fp32", 1,  "K=1\nFP32"),
        ("dp4a", 10, "K=10\nDP4A"),
        ("fp32", 10, "K=10\nFP32"),
    ]
    xf = np.arange(len(fb_specs))
    wf = 0.36
    abs_fb = [gb10_lut[("abs", m, 1, K)]["fallback"] for m, K, _ in fb_specs]
    ggm_fb = [gb10_lut[("ggml", m, 1, K)]["fallback"] for m, K, _ in fb_specs]
    # Sanity verify exact cross-GPU equality with sm_120
    for idx, (m, K, _) in enumerate(fb_specs):
        assert s120_lut[("abs", m, 1, K)]["census_fallbacks"] == abs_fb[idx]
        assert s120_lut[("ggml", m, 1, K)]["census_fallbacks"] == ggm_fb[idx]

    abs_pct = [100.0 * v / 128.0 for v in abs_fb]
    ggm_pct = [100.0 * v / 128.0 for v in ggm_fb]

    b_a = ax3.bar(xf - wf / 2, abs_pct, width=wf, color=c_abs, alpha=0.90,
                  edgecolor="#164E63", linewidth=0.6, label="ABSMAX_DIV7", zorder=3)
    b_g = ax3.bar(xf + wf / 2, ggm_pct, width=wf, color=c_ggml, alpha=0.90,
                  edgecolor="#9A3412", linewidth=0.6, label="Fixed GGML_Q4_0", zorder=3)

    for idx in range(len(fb_specs)):
        ax3.text(b_a[idx].get_x() + b_a[idx].get_width() / 2 - 0.02, abs_pct[idx] + 0.75,
                 f"{abs_fb[idx]}/128", ha="center", va="bottom",
                 fontsize=6.0, color="#164E63", fontweight="bold")
        ax3.text(b_g[idx].get_x() + b_g[idx].get_width() / 2 + 0.03, ggm_pct[idx] + 0.75,
                 f"{ggm_fb[idx]}/128", ha="center", va="bottom",
                 fontsize=6.0, color="#9A3412", fontweight="bold")

    # Highlight the 65% K=10 DP4A overflow cut cleanly without touching bars
    ax3.annotate(
        "-65.0%\n(40 -> 14)",
        xy=(2 + wf / 2, ggm_pct[2] + 3.4),
        xytext=(2.82, 26.8),
        ha="center", va="center", fontsize=6.3, fontweight="bold", color="#9A3412",
        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=0.95, connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF7ED", edgecolor="#D95F02", lw=0.7),
        zorder=6,
    )

    ax3.axvline(1.5, color="#888888", linewidth=0.9, linestyle=":", zorder=2)
    ax3.set_xticks(xf)
    ax3.set_xticklabels([s[2] for s in fb_specs], fontsize=7.0)
    ax3.set_ylabel("Census Overflow Fallbacks (% of 128 States)")
    ax3.set_title("(c) Exact Cross-GPU Fallback Parity")
    ax3.set_ylim(0, 41.5)
    ax3.set_xlim(-0.52, 3.55)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
               fontsize=6.6)
    ax3.text(
        0.50, 27.5, "Identical on\nsm_121 & sm_120\n(0 / 381.4M viol.)",
        ha="center", va="center", fontsize=6.1, color="#333333", style="italic",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFFFF", alpha=0.92, edgecolor="#CCCCCC"),
        zorder=5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Generate v1.0.1 (v3.3) pure-vector manuscript figures.")
    parser.add_argument("--timing-json", type=Path,
                        default=root / "repro" / "receipts" / "v101_gb10_timing.json")
    parser.add_argument("--real-gb10-json", type=Path,
                        default=root / "repro" / "receipts" / "v101_real_gb10_timing.json")
    parser.add_argument("--sm120-json", type=Path,
                        default=root / "repro" / "receipts" / "v101_sm120_receipt.json")
    parser.add_argument("--out-dir", type=Path,
                        default=root / "latex" / "figures")
    args = parser.parse_args()

    configure_style()
    with args.timing_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    with args.real_gb10_json.open("r", encoding="utf-8") as f:
        real_gb10 = json.load(f)
    with args.sm120_json.open("r", encoding="utf-8") as f:
        sm120 = json.load(f)

    f1 = args.out_dir / "fig1_v101_gb10_paired_timing.pdf"
    f2 = args.out_dir / "fig2_v101_version_parity_and_k10_fallback.pdf"
    f3 = args.out_dir / "fig3_v101_dual_gpu_real_weight_qwen4.pdf"
    make_fig1(data, f1)
    make_fig2(data, f2)
    make_fig3(real_gb10, sm120, f3)
    print(f"Generated: {f1}")
    print(f"Generated: {f2}")
    print(f"Generated: {f3}")


if __name__ == "__main__":
    main()

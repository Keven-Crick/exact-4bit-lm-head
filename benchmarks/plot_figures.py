#!/usr/bin/env python3
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Generate publication-grade vector PDF/SVG figures from sanitized benchmarks/results/*.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def _load(res_dir: Path, name: str) -> dict:
    with open(res_dir / name) as f:
        return json.load(f)


def plot_fig1_ablation(res_dir: Path, out_dir: Path) -> None:
    qwen = _load(res_dir, "ablation_qwen4_35b_a3b.json")["ablations"]
    ink  = _load(res_dir, "ablation_inkling2_mini.json")["ablations"]

    configs = [
        ("bf16_to_q4_0_g32_k1",              "BF16→Q4_0\n(g=32)"),
        ("bf16_to_per_row_int4_sym_k1",      "BF16→INT4\n(row sym)"),
        ("bf16_to_per_row_int4_asym_k1",     "BF16→INT4\n(row asym)"),
        ("q8_0_g32_4p4_k1",                  "Q8_0 (g=32)\n4+4 split"),
        ("per_row_i8_4p4_k1",                "Row INT8\n4+4 split"),
        ("per_row_i8_4p4_peel64_heldout_k1", "Row INT8\n4+4+Peel64"),
    ]
    arms = [
        ("arm_A_std_maxlb",        "Arm A: Std CS + max(lb)",      "#D55E00"),
        ("arm_C_orth_maxlb",       "Arm C: Orth CS + max(lb)",     "#E69F00"),
        ("arm_B_std_exactleader",  "Arm B: Std CS + exact_leader", "#0072B2"),
        ("arm_D_orth_exactleader", "Arm D: Orth CS + exact_leader","#009E73"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), sharey=True)
    panels = [
        (axes[0], qwen, "Qwen4-35B-A3B (V=248,320, D=2,048, real decode)"),
        (axes[1], ink,  "Inkling-2-Mini (V=200,058, D=2,304, real decode)"),
    ]

    x = np.arange(len(configs))
    width = 0.19

    for ax, data, title in panels:
        for ai, (akey, alabel, color) in enumerate(arms):
            vals = [max(data[ck][akey]["p50_pct"], 0.00045) for ck, _ in configs]
            bars = ax.bar(x + (ai - 1.5) * width, vals, width, label=alabel,
                          color=color, edgecolor="black", linewidth=0.35, alpha=0.92)
            # Annotate Arm B collapse factors directly above Arm B bars
            if akey == "arm_B_std_exactleader":
                for ci, (ck, _) in enumerate(configs):
                    v_a = data[ck]["arm_A_std_maxlb"]["p50"]
                    v_b = max(data[ck]["arm_B_std_exactleader"]["p50"], 1.0)
                    pct_b = data[ck]["arm_B_std_exactleader"]["p50_pct"]
                    ratio = v_a / v_b
                    lbl = f"{pct_b:.2f}%" if pct_b >= 0.01 else f"{int(v_b)} row"
                    ax.text(x[ci] + (ai - 1.5) * width, vals[ci] * 1.38, lbl,
                            ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#004c77", rotation=0)

        ax.set_yscale("log")
        ax.set_ylim(0.00025, 320.0)
        ax.axhline(100.0, color="#666666", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in configs], fontsize=7.2)
        ax.set_title(title, fontweight="bold", pad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))

    axes[0].set_ylabel("Median Vocabulary Retained (%, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True,
               facecolor="white", framealpha=0.95, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_ablation_collapse.pdf")
    fig.savefig(out_dir / "fig1_ablation_collapse.svg")
    plt.close(fig)


def plot_fig2_hardware(res_dir: Path, out_dir: Path) -> None:
    # Left: GB10 (sm_121, 273 GB/s spec / ~245 GB/s sustained STREAM)
    gb_items = [
        ("Qwen4 BF16→Q4\n(M=1, fp32)",     "gb10_qwen4_bf16_q4_fp32_m1_k1.json",      "cublas"),
        ("Qwen4 BF16→Q4\n(M=1, dp4a)",     "gb10_qwen4_bf16_q4_dp4a_m1_k1.json",      "cublas"),
        ("Qwen4 BF16→Q4\n(M=8, dp4a)",     "gb10_qwen4_bf16_q4_dp4a_m8_k1.json",      "cublas"),
        ("Inkling BF16→Q4\n(M=1, dp4a)",   "gb10_inkling2_bf16_q4_dp4a_m1_k1.json",   "cublas"),
        ("Qwen4 Q8_0\n(4+4 L1, M=1)",      "gb10_qwen4_q8_4p4_l1_0meta_m1_k1.json",   "custom"),
        ("Inkling Q8_0\n(4+4 L1, M=1)",    "gb10_inkling2_q8_4p4_l1_0meta_m1_k1.json","custom"),
        ("Qwen4 INT8\n(Peel64, M=1)",      "gb10_qwen4_i8_peel64_m1_k1.json",         "cublas"),
        ("Inkling INT8\n(Peel64, M=1)",    "gb10_inkling2_i8_peel64_m1_k1.json",      "cublas"),
    ]
    # Right: RTX 5070 Ti (sm_120, 896 GB/s nominal, fixed 65k prefix, 64 MiB flush)
    rtx_items = [
        ("Inkling BF16→Q4\n(65k, M=1)",    "rtx5070ti_inkling2_bf16_q4_m1_k1.json","cublas"),
        ("Inkling Q8_0\n(65k, M=1)",       "rtx5070ti_inkling2_q8_4p4_m1_k1.json", "custom"),
        ("Inkling INT8\n(Peel64, M=1)",    "rtx5070ti_inkling2_i8_peel64_m1_k1.json","cublas"),
        ("Qwen4 head_i8\n(Peel0, M=1)",    "rtx5070ti_qwen4_i8_peel0_m1_k1.json",  "cublas"),
        ("Qwen4 head_i8\n(Peel32, M=1)",   "rtx5070ti_qwen4_i8_peel32_m1_k1.json", "cublas"),
        ("Qwen4 head_i8\n(Peel64, M=1)",   "rtx5070ti_qwen4_i8_peel64_m1_k1.json", "cublas"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"width_ratios": [1.28, 1.0]})

    def _draw(ax, items, roof_gbs, roof_label, title):
        labels = [it[0] for it in items]
        x = np.arange(len(items))
        w = 0.36
        base_bws, ours_bws, spds = [], [], []
        for _, fn, btype in items:
            d = _load(res_dir, fn)
            if btype == "cublas" and d["baseline_cublas_ms"]["bw_gbs"] > 0:
                base_bws.append(d["baseline_cublas_ms"]["bw_gbs"])
                spds.append(d["speedup_vs_cublas"])
            else:
                base_bws.append(d["baseline_custom_ms"]["bw_gbs"])
                spds.append(d["speedup_vs_custom"])
            ours_bws.append(d["ours_ms"]["eff_bw_gbs"])

        ax.bar(x - w / 2, base_bws, w, label="Baseline (cuBLAS / Custom Q8_0)",
               color="#8C969E", edgecolor="black", linewidth=0.35)
        ax.bar(x + w / 2, ours_bws, w, label="Ours (exact_leader certified 4-bit)",
               color="#0072B2", edgecolor="black", linewidth=0.35)
        ax.axhline(roof_gbs, color="#D55E00", linestyle="--", linewidth=1.15,
                   label=roof_label)

        for i, (ob, sp) in enumerate(zip(ours_bws, spds)):
            ax.text(x[i] + w / 2, ob + roof_gbs * 0.035, f"{ob:.0f}\n({sp:.2f}×)",
                    ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#004c77")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.set_title(title, fontweight="bold", pad=6)
        ax.set_ylabel("Dense-Equivalent Throughput (GB/s)")
        ax.set_ylim(0, max(ours_bws) * 1.24)
        ax.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white")

    _draw(ax1, gb_items, 273, "GB10 LPDDR5X spec peak (273 GB/s)",
          "NVIDIA GB10 (sm_121, full 248k/200k, 24-pair 6-perm)")
    _draw(ax2, rtx_items, 896, "RTX 5070 Ti GDDR7 spec peak (896 GB/s)",
          "RTX 5070 Ti (sm_120, fixed 65k prefix, 64 MiB flush)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_blackwell_latency_bw.pdf")
    fig.savefig(out_dir / "fig2_blackwell_latency_bw.svg")
    plt.close(fig)


def plot_fig3_cliff_and_crossover(res_dir: Path, out_dir: Path) -> None:
    qwen = _load(res_dir, "ablation_qwen4_35b_a3b.json")["ablations"]
    ink  = _load(res_dir, "ablation_inkling2_mini.json")["ablations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.45))

    # Left panel: Real-state bit-split cliff (4+4 vs 3+5 vs 2+6, Arm B exact_leader)
    splits = ["4+4\n(4-bit)", "3+5\n(3-bit)", "2+6\n(2-bit)"]
    sx = np.arange(3)
    series = [
        ("Qwen4 Q8_0 (g=32)",    [qwen["q8_0_g32_4p4_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  qwen["q8_0_g32_3p5_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  qwen["q8_0_g32_2p6_k1"]["arm_B_std_exactleader"]["p50_pct"]], "#0072B2", "o-"),
        ("Qwen4 Per-Row INT8",   [qwen["per_row_i8_4p4_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  qwen["per_row_i8_3p5_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  qwen["per_row_i8_2p6_k1"]["arm_B_std_exactleader"]["p50_pct"]], "#D55E00", "s-"),
        ("Inkling Q8_0 (g=32)",  [max(ink["q8_0_g32_4p4_k1"]["arm_B_std_exactleader"]["p50_pct"], 0.001),
                                  ink["q8_0_g32_3p5_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  ink["q8_0_g32_2p6_k1"]["arm_B_std_exactleader"]["p50_pct"]],  "#009E73", "^--"),
        ("Inkling Per-Row INT8", [ink["per_row_i8_4p4_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  ink["per_row_i8_3p5_k1"]["arm_B_std_exactleader"]["p50_pct"],
                                  ink["per_row_i8_2p6_k1"]["arm_B_std_exactleader"]["p50_pct"]],  "#CC79A7", "D--"),
    ]
    for lbl, ys, col, fmt in series:
        ax1.plot(sx, ys, fmt, color=col, linewidth=1.8, markersize=5.5, label=lbl)
    ax1.set_yscale("log")
    ax1.set_ylim(0.0005, 180.0)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(splits)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
    ax1.set_ylabel("Median Vocabulary Retained (%, log scale)")
    ax1.set_title("Real-State Bit-Split Cliff (exact_leader, K=1)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white")

    # Right panel: Honest M=1..17 batch crossover vs cuBLAS Tensor Cores (Qwen4)
    ms = [1, 2, 4, 8, 12, 16, 17]
    gb_bf16 = [_load(res_dir, f"gb10_qwen4_bf16_q4_dp4a_m{m}_k1.json")["speedup_vs_cublas"] for m in ms]
    gb_i8   = [_load(res_dir, f"gb10_qwen4_i8_peel64_m{m}_k1.json")["speedup_vs_cublas"] for m in ms]
    rtx_i8  = [_load(res_dir, f"rtx5070ti_qwen4_i8_peel64_m{m}_k1.json")["speedup_vs_cublas"] for m in ms]

    ax2.plot(ms, gb_bf16, "o-", color="#0072B2", linewidth=1.8, markersize=5.2,
             label="GB10 248k: BF16→Q4_0 vs cuBLAS BF16 TC")
    ax2.plot(ms, gb_i8,   "s-", color="#009E73", linewidth=1.8, markersize=5.2,
             label="GB10 248k: INT8 Peel-64 vs cuBLAS INT8 TC")
    ax2.plot(ms, rtx_i8,  "D--", color="#D55E00", linewidth=1.8, markersize=5.2,
             label="RTX 5070 Ti 65k: head_i8 Peel-64 vs INT8 TC")
    ax2.axhline(1.0, color="#222222", linestyle=":", linewidth=1.1, label="Break-even (1.0×)")
    ax2.annotate("Honest INT8 TC\ncrossover (M=17:\n0.61× GB10, 0.35× 5070 Ti)",
                 xy=(17, 0.35), xytext=(10.2, 0.25),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
                 fontsize=6.8, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8EE", ec="#D55E00", lw=0.6))
    ax2.set_xticks(ms)
    ax2.set_xlabel("Batch Size M (tokens verified per step)")
    ax2.set_ylabel("Speedup vs cuBLAS Tensor Cores (×)")
    ax2.set_title("Batch Size Crossover M = 1..17 (Qwen4-35B-A3B)", fontweight="bold")
    ax2.set_ylim(0.1, 4.45)
    ax2.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_cliff_and_crossover.pdf")
    fig.savefig(out_dir / "fig3_cliff_and_crossover.svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="benchmarks/results")
    ap.add_argument("--out-dir", default="benchmarks/figures")
    args = ap.parse_args()
    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()
    plot_fig1_ablation(res_dir, out_dir)
    plot_fig2_hardware(res_dir, out_dir)
    plot_fig3_cliff_and_crossover(res_dir, out_dir)
    print("Generated 3 vector figures (PDF + SVG) in", out_dir)


if __name__ == "__main__":
    main()

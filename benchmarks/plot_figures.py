#!/usr/bin/env python3
# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Generate 4 publication-grade vector PDF/SVG figures from benchmarks/results/*.json."""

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
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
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
        ("bf16_to_q4_0_g32_k1",              "BF16→INT4\n(g=32)"),
        ("bf16_to_per_row_int4_sym_k1",      "BF16→INT4\n(row sym)"),
        ("bf16_to_per_row_int4_asym_k1",     "BF16→INT4\n(row asym)"),
        ("q8_0_g32_4p4_k1",                  "Q8_0 (g=32)\n4+4 split"),
        ("per_row_i8_4p4_heldout64_peel0_k1","Row INT8\n4+4 (Peel0)"),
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
        (axes[0], qwen, "Qwen4-35B-A3B (V=248,320, D=2,048, n=128)"),
        (axes[1], ink,  "Inkling-2-Mini (V=200,058, D=2,304, n=128)"),
    ]

    x = np.arange(len(configs))
    width = 0.19

    for ax, data, title in panels:
        for ai, (akey, alabel, color) in enumerate(arms):
            vals = [max(data[ck][akey]["p50_pct"], 0.00045) for ck, _ in configs]
            ax.bar(x + (ai - 1.5) * width, vals, width, label=alabel,
                   color=color, edgecolor="black", linewidth=0.35, alpha=0.92)
            if akey == "arm_B_std_exactleader":
                for ci, (ck, _) in enumerate(configs):
                    v_b = max(data[ck]["arm_B_std_exactleader"]["p50"], 1.0)
                    pct_b = data[ck]["arm_B_std_exactleader"]["p50_pct"]
                    lbl = f"{pct_b:.2f}%" if pct_b >= 0.01 else f"{int(v_b)} row"
                    ax.text(x[ci] + (ai - 1.5) * width, vals[ci] * 1.38, lbl,
                            ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#004c77")

        ax.set_yscale("log")
        ax.set_ylim(0.00025, 320.0)
        ax.axhline(100.0, color="#666666", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in configs], fontsize=7.1)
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
    # Refreshed 24-round race-free benchmarks, leading with matched same-contract custom reference!
    gb_items = [
        ("Qwen4 BF16→Q4\n(M=1, fp32)",     "gb10_qwen4_bf16_q4_fp32_m1_k1.json"),
        ("Qwen4 BF16→Q4\n(M=1, dp4a)",     "gb10_qwen4_bf16_q4_dp4a_m1_k1.json"),
        ("Qwen4 BF16→Q4\n(M=4, dp4a)",     "gb10_qwen4_bf16_q4_dp4a_m4_k1.json"),
        ("Inkling BF16→Q4\n(M=1, dp4a)",   "gb10_inkling2_bf16_q4_dp4a_m1_k1.json"),
        ("Qwen4 Q8_0\n(4+4 L1, M=1)",      "gb10_qwen4_q8_4p4_l1_m1_k1.json"),
        ("Inkling Q8_0\n(4+4 L1, M=1)",    "gb10_inkling2_q8_4p4_l1_m1_k1.json"),
        ("Qwen4 INT8\n(Peel64, M=1)",      "gb10_qwen4_i8_peel64_m1_k1.json"),
        ("Inkling INT8\n(Peel64, M=1)",    "gb10_inkling2_i8_peel64_m1_k1.json"),
    ]
    rtx_items = [
        ("Inkling BF16→Q4\n(65k, M=1)",    "rtx5070ti_inkling2_bf16_q4_m1_k1.json"),
        ("Inkling Q8_0\n(65k, M=1)",       "rtx5070ti_inkling2_q8_4p4_m1_k1.json"),
        ("Inkling INT8\n(Peel64, M=1)",    "rtx5070ti_inkling2_i8_peel64_m1_k1.json"),
        ("Qwen4 head_i8\n(Peel0, M=1)",    "rtx5070ti_qwen4_i8_peel0_m1_k1.json"),
        ("Qwen4 head_i8\n(Peel32, M=1)",   "rtx5070ti_qwen4_i8_peel32_m1_k1.json"),
        ("Qwen4 head_i8\n(Peel64, M=1)",   "rtx5070ti_qwen4_i8_peel64_m1_k1.json"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    def _draw(ax, items, roof_gbs, roof_label, title):
        labels = [it[0] for it in items]
        x = np.arange(len(items))
        w = 0.36
        base_bws, ours_bws, spds = [], [], []
        for _, fn in items:
            d = _load(res_dir, fn)
            base_bws.append(d["baseline_custom_ms"]["bw_gbs"])
            ours_bws.append(d["ours_ms"]["eff_bw_gbs"])
            spds.append(d["speedup_vs_custom"])

        ax.bar(x - w / 2, base_bws, w, label="Matched Same-Contract Dense Ref",
               color="#8C969E", edgecolor="black", linewidth=0.35)
        ax.bar(x + w / 2, ours_bws, w, label="Ours (exact_leader certified 4-bit)",
               color="#0072B2", edgecolor="black", linewidth=0.35)
        ax.axhline(roof_gbs, color="#D55E00", linestyle="--", linewidth=1.15, label=roof_label)

        for i, (ob, sp) in enumerate(zip(ours_bws, spds)):
            ax.text(x[i] + w / 2, ob + roof_gbs * 0.035, f"{ob:.0f}\n({sp:.2f}×)",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#004c77")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.7)
        ax.set_title(title, fontweight="bold", pad=6)
        ax.set_ylabel("Dense-Equivalent Throughput (GB/s)")
        ax.set_ylim(0, max(ours_bws) * 1.26)
        ax.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white")

    _draw(ax1, gb_items, 273, "GB10 LPDDR5X spec peak (273 GB/s)",
          "NVIDIA GB10 (sm_121, full 248K/200K, 24-round)")
    _draw(ax2, rtx_items, 896, "RTX 5070 Ti GDDR7 spec peak (896 GB/s)",
          "RTX 5070 Ti (sm_120, fixed 65K prefix, 64 MiB flush)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_blackwell_latency_bw.pdf")
    fig.savefig(out_dir / "fig2_blackwell_latency_bw.svg")
    plt.close(fig)


def plot_fig3_specpilot_3way(res_dir: Path, out_dir: Path) -> None:
    q_c16 = _load(res_dir, "specpilot_3way_qwen4_m1_cap16384.json")["arms"]
    q_gg  = _load(res_dir, "specpilot_3way_qwen4_m1_ggml_cap16384.json")["arms"]
    i_c16 = _load(res_dir, "specpilot_3way_inkling2_m1_cap16384.json")["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.55), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: Full pre-fallback survivor CDFs across 512 unseen decode tokens (Qwen4 + Inkling)
    cdf_series = [
        ("Qwen4: SpecPilot-INT8 max(lb)",    q_c16["specpilot_i8_maxlb"]["raw_survivor_counts"],      "#666666", "--"),
        ("Qwen4: Q4 (absmax/7) max(lb)",     q_c16["grouped_q4_maxlb"]["raw_survivor_counts"],        "#D55E00", ":"),
        ("Qwen4: Q4 (absmax/7) exact_leader",q_c16["grouped_q4_exact_leader"]["raw_survivor_counts"], "#0072B2", "-"),
        ("Qwen4: Q4 (ggml -8) exact_leader", q_gg["grouped_q4_exact_leader"]["raw_survivor_counts"],  "#56B4E9", "-."),
        ("Inkling: Q4 (absmax/7) max(lb)",   i_c16["grouped_q4_maxlb"]["raw_survivor_counts"],        "#E69F00", ":"),
        ("Inkling: Q4 exact_leader",         i_c16["grouped_q4_exact_leader"]["raw_survivor_counts"], "#009E73", "-"),
    ]
    for lbl, counts, col, ls in cdf_series:
        s = np.sort(np.maximum(np.array(counts, dtype=np.float64), 1.0))
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        ax1.plot(s, y, linestyle=ls, color=col, linewidth=1.65, label=lbl)

    for cap, clbl in [(4096, "4K"), (8192, "8K"), (16384, "16K"), (32768, "32K")]:
        ax1.axvline(cap, color="#888888", linestyle="--", linewidth=0.75, alpha=0.65)
        ax1.text(cap * 1.05, 8.0, clbl, fontsize=6.4, color="#555555", rotation=90, va="bottom")

    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 300000)
    ax1.set_ylim(0, 103)
    ax1.set_xlabel("Pre-Fallback Surviving Candidates (log scale)")
    ax1.set_ylabel("Cumulative Share of Unseen Tokens (%)")
    ax1.set_title("Full Pre-Fallback Survivor CDF (512 Unseen Tokens/Model)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.95)

    # Right: Matched 3-way GB10 latency across M=1, 4, 8 (cap=16384, same contract!)
    groups = [
        ("Qwen4\nM=1",   "specpilot_3way_qwen4_m1_cap16384.json"),
        ("Qwen4\nM=4",   "specpilot_3way_qwen4_m4_cap16384.json"),
        ("Qwen4\nM=8",   "specpilot_3way_qwen4_m8_cap16384.json"),
        ("Inkling\nM=1", "specpilot_3way_inkling2_m1_cap16384.json"),
        ("Inkling\nM=4", "specpilot_3way_inkling2_m4_cap16384.json"),
        ("Inkling\nM=8", "specpilot_3way_inkling2_m8_cap16384.json"),
    ]
    x = np.arange(len(groups))
    bw = 0.25
    t_ref, t_i8, t_q4 = [], [], []
    for _, fn in groups:
        a = _load(res_dir, fn)["arms"]
        t_ref.append(a["dense_bf16_ref"]["ms"]["p50"])
        t_i8.append(a["specpilot_i8_maxlb"]["ms"]["p50"])
        t_q4.append(a["grouped_q4_exact_leader"]["ms"]["p50"])

    ax2.bar(x - bw, t_ref, bw, label="Dense BF16 Ref (same contract)", color="#8C969E", edgecolor="black", linewidth=0.35)
    ax2.bar(x,      t_i8,  bw, label="SpecPilot-INT8 max(lb) (+50.4% VRAM)", color="#E69F00", edgecolor="black", linewidth=0.35)
    ax2.bar(x + bw, t_q4,  bw, label="Ours: Q4 exact_leader (+28.3% VRAM)", color="#0072B2", edgecolor="black", linewidth=0.35)

    for i in range(len(groups)):
        sp_vs_i8 = t_i8[i] / t_q4[i]
        ax2.text(x[i] + bw, t_q4[i] + 0.16, f"{t_q4[i]:.2f}\n({sp_vs_i8:.2f}×\nvs I8)",
                 ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#004c77")

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax2.set_ylabel("Median Latency p50 (ms, lower is better)")
    ax2.set_ylim(0, max(t_ref) * 1.18)
    ax2.set_title("Matched 3-Way GB10 Latency (cap=16,384, Randomized)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_specpilot_3way_cdf.pdf")
    fig.savefig(out_dir / "fig3_specpilot_3way_cdf.svg")
    plt.close(fig)


def plot_fig4_cliff_and_unseen(res_dir: Path, out_dir: Path) -> None:
    q_e2e = _load(res_dir, "e2e_unseen512_qwen4.json")["records"]
    i_e2e = _load(res_dir, "e2e_unseen512_inkling2.json")["records"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5))

    # Left: Batch-size crossover M=1..17 vs cuBLAS TC (Qwen4, refreshed 24-round!)
    ms = [1, 2, 4, 8, 12, 16, 17]
    gb_bf16 = [_load(res_dir, f"gb10_qwen4_bf16_q4_dp4a_m{m}_k1.json")["speedup_vs_cublas"] for m in ms]
    gb_i8   = [_load(res_dir, f"gb10_qwen4_i8_peel64_m{m}_k1.json")["speedup_vs_cublas"] for m in ms]
    rtx_i8  = [_load(res_dir, f"rtx5070ti_qwen4_i8_peel64_m{m}_k1.json")["speedup_vs_cublas"] for m in ms]

    ax1.plot(ms, gb_bf16, "o-", color="#0072B2", linewidth=1.8, markersize=5.0,
             label="GB10 248K: BF16→Q4 vs cuBLAS BF16 TC")
    ax1.plot(ms, gb_i8,   "s-", color="#009E73", linewidth=1.8, markersize=5.0,
             label="GB10 248K: INT8 Peel-64 vs cuBLAS INT8 TC")
    ax1.plot(ms, rtx_i8,  "D--", color="#D55E00", linewidth=1.8, markersize=5.0,
             label="RTX 5070 Ti 65K: head_i8 Peel-64 vs INT8 TC")
    ax1.axhline(1.0, color="#222222", linestyle=":", linewidth=1.1, label="Break-even (1.0×)")
    ax1.annotate(f"Honest INT8 TC crossover\n(M=17: {gb_i8[-1]:.2f}× GB10, {rtx_i8[-1]:.2f}× 5070 Ti)",
                 xy=(17, rtx_i8[-1]), xytext=(8.8, 0.28),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
                 fontsize=6.6, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8EE", ec="#D55E00", lw=0.6))
    ax1.set_xticks(ms)
    ax1.set_xlabel("Batch Size M (tokens verified per step)")
    ax1.set_ylabel("Speedup vs cuBLAS Tensor Cores (×)")
    ax1.set_title("Batch-Size Crossover M = 1..17 (Qwen4-35B-A3B)", fontweight="bold")
    ax1.set_ylim(0.1, 4.35)
    ax1.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white")

    # Right: Unseen-prompt genre-stratified survivor box/median+p95 across 4 genres (512 tokens/model)
    genres = ["code", "math", "prose", "json"]
    g_labels = ["Code\n(4 prompts)", "Math\n(4 prompts)", "Prose\n(4 prompts)", "JSON\n(4 prompts)"]
    gx = np.arange(len(genres))
    w = 0.34

    q_p50 = [np.median([r["raw_surv"] for r in q_e2e if r["genre"] == g]) for g in genres]
    q_p95 = [np.percentile([r["raw_surv"] for r in q_e2e if r["genre"] == g], 95) for g in genres]
    i_p50 = [np.median([r["raw_surv"] for r in i_e2e if r["genre"] == g]) for g in genres]
    i_p95 = [np.percentile([r["raw_surv"] for r in i_e2e if r["genre"] == g], 95) for g in genres]

    ax2.bar(gx - w / 2, q_p50, w, label="Qwen4-35B-A3B median (p50)", color="#0072B2", edgecolor="black", linewidth=0.35)
    ax2.bar(gx + w / 2, i_p50, w, label="Inkling-2-Mini median (p50)", color="#009E73", edgecolor="black", linewidth=0.35)
    # Plot p95 markers above each bar
    ax2.scatter(gx - w / 2, q_p95, marker="^", s=34, color="#003f66", zorder=5, label="Qwen4 p95")
    ax2.scatter(gx + w / 2, i_p95, marker="v", s=34, color="#005a40", zorder=5, label="Inkling p95")
    for idx in range(len(genres)):
        ax2.plot([gx[idx] - w / 2, gx[idx] - w / 2], [q_p50[idx], q_p95[idx]], color="#003f66", linewidth=1.0)
        ax2.plot([gx[idx] + w / 2, gx[idx] + w / 2], [i_p50[idx], i_p95[idx]], color="#005a40", linewidth=1.0)
        ax2.text(gx[idx] - w / 2, q_p95[idx] * 1.25, f"p95:{int(q_p95[idx])}", ha="center", va="bottom", fontsize=5.9, color="#003f66")
        ax2.text(gx[idx] + w / 2, i_p95[idx] * 1.25, f"p95:{int(i_p95[idx])}", ha="center", va="bottom", fontsize=5.9, color="#005a40")

    ax2.axhline(16384, color="#D55E00", linestyle="--", linewidth=0.95, label="Candidate cap (16,384)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.6, 55000)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_labels, fontsize=7.2)
    ax2.set_ylabel("Pre-Fallback Surviving Candidates (log scale)")
    ax2.set_title("Unseen-Prompt Genre Stratification (16 Prompts, 512 Tok/Model)", fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, fontsize=6.1, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_cliff_and_unseen_e2e.pdf")
    fig.savefig(out_dir / "fig4_cliff_and_unseen_e2e.svg")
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
    plot_fig3_specpilot_3way(res_dir, out_dir)
    plot_fig4_cliff_and_unseen(res_dir, out_dir)
    print("Generated 4 vector figures (PDF + SVG) in", out_dir)


if __name__ == "__main__":
    main()

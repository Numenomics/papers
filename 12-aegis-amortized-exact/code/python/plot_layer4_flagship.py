#!/usr/bin/env python3
"""Generate publication-grade SVG figures for the standalone Layer-4 paper from
results/layer4_flagship_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PAPER_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
    }
)


def main() -> None:
    data = json.loads((RESULTS_DIR / "layer4_flagship_results.json").read_text(encoding="utf-8"))
    k5 = data["k5_multiseed_and_anchor"]
    k12 = data["k12_sparse_vs_dense"]

    # -------------------------------------------------------------------------
    # Figure 1: K=5 Multi-Seed OOD AUROC + Condition E Anchored Coherent Shift
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    methods = [
        ("softmax_entropy", "Softmax\n(Entropy)"),
        ("evidential_vacuity", "Evidential\n(Vacuity)"),
        ("summary_mmd", "Summary\nMMD"),
        ("pairwise_raw", "Pairwise\nRaw"),
        ("hodge_holonomy", "Cycle-Reg\nH(y)"),
        ("hodge_hybrid", "Hybrid\n(H+MMD)"),
        ("anchored_holonomy", "Anchored\nH_anc (M0)"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    m6_m = [k5["agg_cond_b"][k]["roc_auc"]["mean"] for k, _ in methods]
    m6_s = [k5["agg_cond_b"][k]["roc_auc"]["sd"] for k, _ in methods]
    sh_m = [k5["agg_cond_c"][k]["roc_auc"]["mean"] for k, _ in methods]
    sh_s = [k5["agg_cond_c"][k]["roc_auc"]["sd"] for k, _ in methods]

    ax1.bar(x - w / 2, m6_m, w, yerr=m6_s, capsize=3, color="#2563EB", alpha=0.88, label="Cond. B: Unmodeled $M_6$")
    ax1.bar(x + w / 2, sh_m, w, yerr=sh_s, capsize=3, color="#D97706", alpha=0.88, label="Cond. C: 4.5x Scale / Shift")
    ax1.axhline(0.5, color="#6B7280", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods], fontsize=8.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("OOD Detection ROC-AUC (5 seeds, mean ± SD)")
    ax1.set_title("(A) K = 5 Multi-Seed OOD Detection", fontweight="bold", loc="left")
    ax1.legend(frameon=False, fontsize=8.0, loc="lower right")

    alphas = [1.0, 2.0, 3.0, 5.0]
    keys_e = ["alpha_1", "alpha_2", "alpha_3", "alpha_5"]
    unanc_m = [k5["agg_cond_e"][k]["unanchored_auroc"]["mean"] for k in keys_e]
    unanc_s = [k5["agg_cond_e"][k]["unanchored_auroc"]["sd"] for k in keys_e]
    anc_m = [k5["agg_cond_e"][k]["anchored_auroc"]["mean"] for k in keys_e]
    anc_s = [k5["agg_cond_e"][k]["anchored_auroc"]["sd"] for k in keys_e]
    theo_dh = [k5["agg_cond_e"][k]["theoretical_delta_h_anc"]["mean"] for k in keys_e]

    ax2.errorbar(alphas, anc_m, yerr=anc_s, marker="o", linewidth=2.2, capsize=4, color="#059669", label="Anchored $H_{\\mathrm{anc}}$ ($M_0$)")
    ax2.errorbar(alphas, unanc_m, yerr=unanc_s, marker="s", linewidth=2.0, linestyle="--", capsize=4, color="#DC2626", label="Unanchored $H(y)$ ($\\max|\\Delta H|\\sim 10^{-15}$)")
    for a, ym, dh in zip(alphas, anc_m, theo_dh):
        ax2.annotate(f"$\\Delta H={dh:.2f}$", (a, ym), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#065F46")
    ax2.set_xlabel("Coherent Shift Magnitude $\\alpha$ ($\\delta r_E = B[\\alpha, 0, 0, 0, 0]^\\top$)")
    ax2.set_ylabel("Condition E Detection ROC-AUC")
    ax2.set_ylim(0.42, 1.02)
    ax2.set_xticks(alphas)
    ax2.set_title("(B) Closing $\\ker(C)=\\mathrm{im}(B)$ via Anchor $M_0$", fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=8.0, loc="lower right")

    plt.tight_layout()
    fig1_path = FIG_DIR / "fig_l4_k5_multiseed_and_anchor.svg"
    fig.savefig(fig1_path, format="svg", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: K=12 Sparse 2-Edge-Connected vs Dense K_12 Scaling & Performance
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [0.95, 1.35]})

    # Panel A: Training Wall Time & Edge Count
    bar_labels = ["Dense $K_{12}$\n(66 edges, 197k)", "Sparse 2-EC $O(K)$\n(25 edges, 75k)", "Softmax\n(37k)"]
    walls_m = [k12["wall_dense_s"]["mean"], k12["wall_sparse_s"]["mean"], k12["wall_soft_s"]["mean"]]
    walls_s = [k12["wall_dense_s"]["sd"], k12["wall_sparse_s"]["sd"], k12["wall_soft_s"]["sd"]]
    colors = ["#4F46E5", "#059669", "#9CA3AF"]
    bars = ax1.bar(np.arange(3), walls_m, width=0.55, yerr=walls_s, capsize=4, color=colors, alpha=0.9)
    for b, wm in zip(bars, walls_m):
        ax1.text(b.get_x() + b.get_width() / 2, wm + 1.8, f"{wm:.1f} s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.annotate(
        f"2.64x fewer edges\n{k12['speedup_sparse_vs_dense']['mean']:.2f}x faster",
        xy=(1, walls_m[1] + 2.5),
        xytext=(1.35, walls_m[0] * 0.78),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.4),
        fontsize=8.5,
        color="#065F46",
        fontweight="bold",
        ha="center",
    )
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(bar_labels, fontsize=8.0)
    ax1.set_ylim(0, max(walls_m) * 1.22)
    ax1.set_ylabel("Training Wall Time (s, 5 seeds, mean ± SD)")
    ax1.set_title("(A) K = 12 Graph Scaling: Dense vs. Sparse 2-EC", fontweight="bold", loc="left")

    # Panel B: Quality metrics (ID Acc, M13 AUC, Shift AUC, Fault Loc SM-W)
    metrics_lbl = ["ID Acc\n(Oracle 54.2%)", "Unmodeled\n$M_{13}$ AUC", "Scale/Shift\nAUC", "SM-LOEO\nFault Loc."]
    x2 = np.arange(len(metrics_lbl))
    w2 = 0.25
    dn_vals = [
        k12["agg_dense"]["id_acc_w"]["mean"],
        k12["agg_dense"]["ood_b_hol_auc"]["mean"],
        k12["agg_dense"]["ood_c_hol_auc"]["mean"],
        k12["agg_dense"]["fault_loc_sm_w"]["mean"],
    ]
    dn_sds = [
        k12["agg_dense"]["id_acc_w"]["sd"],
        k12["agg_dense"]["ood_b_hol_auc"]["sd"],
        k12["agg_dense"]["ood_c_hol_auc"]["sd"],
        k12["agg_dense"]["fault_loc_sm_w"]["sd"],
    ]
    sp_vals = [
        k12["agg_sparse"]["id_acc_w"]["mean"],
        k12["agg_sparse"]["ood_b_hol_auc"]["mean"],
        k12["agg_sparse"]["ood_c_hol_auc"]["mean"],
        k12["agg_sparse"]["fault_loc_sm_w"]["mean"],
    ]
    sp_sds = [
        k12["agg_sparse"]["id_acc_w"]["sd"],
        k12["agg_sparse"]["ood_b_hol_auc"]["sd"],
        k12["agg_sparse"]["ood_c_hol_auc"]["sd"],
        k12["agg_sparse"]["fault_loc_sm_w"]["sd"],
    ]
    sf_vals = [
        k12["agg_softmax"]["id_acc"]["mean"],
        k12["agg_softmax"]["ood_b_auc"]["mean"],
        k12["agg_softmax"]["ood_c_auc"]["mean"],
        0.0,
    ]
    sf_sds = [
        k12["agg_softmax"]["id_acc"]["sd"],
        k12["agg_softmax"]["ood_b_auc"]["sd"],
        k12["agg_softmax"]["ood_c_auc"]["sd"],
        0.0,
    ]

    ax2.bar(x2 - w2, dn_vals, w2, yerr=dn_sds, capsize=3, color="#4F46E5", alpha=0.9, label="Dense $K_{12}$ (66 edges)")
    ax2.bar(x2, sp_vals, w2, yerr=sp_sds, capsize=3, color="#059669", alpha=0.9, label="Sparse 2-EC $O(K)$ (25 edges)")
    ax2.bar(x2[:3] + w2, sf_vals[:3], w2, yerr=sf_sds[:3], capsize=3, color="#9CA3AF", alpha=0.9, label="Softmax ($K$-way)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.2)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Score / Accuracy (5 seeds, mean ± SD)")
    ax2.set_title("(B) K = 12 Accuracy, OOD Detection & Fault Localization", fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper left")

    plt.tight_layout()
    fig2_path = FIG_DIR / "fig_l4_k12_sparse_scaling.svg"
    fig.savefig(fig2_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {fig1_path}")
    print(f"[Saved] {fig2_path}")


if __name__ == "__main__":
    main()

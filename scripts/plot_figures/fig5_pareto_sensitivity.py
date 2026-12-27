#!/usr/bin/env python3
"""Figure 5 (Sec. 4.5 Efficiency & Robustness): Upgraded Pareto Frontier with Residual Strip & Stability Atlas.

Double-column (6.85 x 3.30 in), locked to S12 Cohere Pine single-hue palette:
  (a) VS-U-Judge Compute-Accuracy Pareto (8B single-GPU vs 32B 2xA100) + Nature shared-X
      delta residual strip (8B - 32B) proving systematic single-GPU dominance across K >= 2.
  (b) Grouped 28-Config RF20-VL Hyperparameter Stability Ribbon (0.11 mAP plateau + LOO >= 0.40 cliff)
      + CD-FSOD VS-Guard Efficiency-Accuracy Horizon (26.5% images pruned with 0.00 drop).
"""
from __future__ import annotations

import csv
import numpy as np
import matplotlib.pyplot as plt

from kbs_style import (
    W_DOUBLE, PAPER_DATA,
    P_DARK, P_HERO, P_MID, P_TINT, P_WASH,
    PAPER, STD_BG, LIGHT_RULE, G_LIGHT, STD_BD, GRAY_MID, MUTED, CHARCOAL, INK,
    FS_PANEL, FS_TITLE, FS_LABEL, FS_TICK, FS_ANNO,
    apply_kbs_style, style_clean_axes, save_kbs_figure,
)


def main() -> None:
    apply_kbs_style()
    fig = plt.figure(figsize=(W_DOUBLE, 3.32))

    # =========================================================================
    # (a) VS-U-Judge Pareto Frontier + Shared-X Residual Strip (8B - 32B)
    # =========================================================================
    p_rows = list(csv.DictReader((PAPER_DATA / "table5_ujudge_pareto.csv").open(encoding="utf-8")))
    r8 = [r for r in p_rows if "8B" in r["vlm_model"]]
    r32 = [r for r in p_rows if "32B" in r["vlm_model"]]

    ks = [int(r["max_boxes_per_img"]) for r in r8]
    x_idx = np.arange(len(ks))
    m8 = np.array([float(r["mAP"]) for r in r8])
    m32 = np.array([float(r["mAP"]) for r in r32])
    crops8 = [int(r["total_vlm_crops"]) for r in r8]
    diff_8_32 = m8 - m32

    ax_a1 = fig.add_axes([0.078, 0.355, 0.405, 0.490])
    style_clean_axes(ax_a1, grid_axis="y")

    # Shaded advantage ribbon where 8B > 32B
    ax_a1.fill_between(x_idx, m32, m8, where=(m8 >= m32), interpolate=True, color=P_TINT, alpha=0.65, zorder=1)

    # Reference baselines
    ax_a1.axhline(36.88, color=MUTED, lw=0.80, ls="--", zorder=2)
    ax_a1.text(7.05, 36.79, "Vision-Only (36.88, 0 VLM)", ha="right", va="top", fontsize=6.1, color=MUTED)
    ax_a1.axhline(36.15, color=GRAY_MID, lw=0.75, ls=":", zorder=2)
    ax_a1.text(7.05, 36.06, "World #1 lababa (36.15)", ha="right", va="top", fontsize=6.1, color=MUTED)

    ax_a1.plot(x_idx, m32, color=CHARCOAL, lw=1.15, ls="--", marker="s", ms=4.2,
               mfc=PAPER, mec=CHARCOAL, mew=0.80, zorder=4, label="AdaProto-ICL (32B, 2\u00d7A100)")
    ax_a1.plot(x_idx, m8, color=P_HERO, lw=1.55, marker="o", ms=4.6,
               mfc=P_HERO, mec=PAPER, mew=0.45, zorder=5, label="AdaProto-ICL (8B, 1\u00d7GPU 23 GB)")

    # Highlight Unified Kcrop=16 elbow
    ax_a1.scatter([6], [m8[6]], s=92, fc="none", ec=P_DARK, lw=1.20, zorder=6)
    ax_a1.annotate("Unified Kcrop=16\n38.79 (+0.17 vs 32B)", xy=(6, m8[6] - 0.05), xytext=(5.15, 37.56),
                   ha="center", va="center", fontsize=6.2, fontweight="bold", color=P_DARK,
                   bbox=dict(boxstyle="round,pad=0.25", fc=P_WASH, ec=P_HERO, lw=0.60),
                   arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=P_HERO, lw=0.75),
                   zorder=7)
    ax_a1.annotate("Kcrop=4: 38.03", xy=(3, m8[3]), xytext=(1.60, 38.30), fontsize=6.1, color=P_DARK,
                   ha="center", arrowprops=dict(arrowstyle="-", color=P_MID, lw=0.50))
    ax_a1.annotate("Kcrop=8: 38.51", xy=(4, m8[4]), xytext=(4.85, 39.06), fontsize=6.1, color=P_DARK,
                   ha="center", arrowprops=dict(arrowstyle="-", color=P_MID, lw=0.50))

    ax_a1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=6.1,
                 handlelength=2.1, handletextpad=0.35, labelspacing=0.22, borderpad=0.15)
    ax_a1.set_xlim(-0.35, 7.35)
    ax_a1.set_ylim(35.80, 39.32)
    ax_a1.set_yticks([36, 37, 38, 39])
    ax_a1.set_xticks(x_idx)
    ax_a1.set_xticklabels([])
    ax_a1.set_ylabel("RF20-VL Mean mAP (%)")

    # Top twin-X axis: Total VLM crops evaluated (8B)
    ax_top = ax_a1.twiny()
    ax_top.set_xlim(ax_a1.get_xlim())
    ax_top.set_xticks([0, 2, 4, 6])
    ax_top.set_xticklabels(["0", f"{crops8[2]/1000:.1f}k", f"{crops8[4]/1000:.1f}k", f"{crops8[6]/1000:.1f}k"],
                           fontsize=6.1, color=MUTED)
    ax_top.set_xlabel("Total VLM Crops Evaluated (8B)", fontsize=6.3, color=MUTED, labelpad=3.0)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.spines["top"].set_color(STD_BD)
    ax_top.spines["top"].set_linewidth(0.45)
    ax_top.tick_params(axis="x", colors=MUTED, length=2.0, pad=1.5)

    # --- a2: Shared-X Residual Strip Delta(8B - 32B) ---
    ax_a2 = fig.add_axes([0.078, 0.140, 0.405, 0.175])
    style_clean_axes(ax_a2, grid_axis="y")
    bcols = [P_HERO if d > 0 else G_LIGHT for d in diff_8_32]
    ax_a2.bar(x_idx, diff_8_32, width=0.52, color=bcols, ec=CHARCOAL, lw=0.35, zorder=3)
    ax_a2.axhline(0.0, color=CHARCOAL, lw=0.60, zorder=4)
    for xi, dv in zip(x_idx, diff_8_32):
        if abs(dv) >= 0.04:
            ax_a2.text(xi, dv + (0.025 if dv > 0 else -0.025), f"{dv:+.2f}",
                       ha="center", va="bottom" if dv > 0 else "top", fontsize=6.05,
                       fontweight="bold" if xi == 6 else "normal", color=P_DARK if dv > 0 else MUTED)
    ax_a2.set_xlim(-0.35, 7.35)
    ax_a2.set_ylim(-0.14, 0.34)
    ax_a2.set_yticks([0.0, 0.2])
    ax_a2.set_yticklabels(["0", "+0.2"], fontsize=6.1)
    ax_a2.set_xticks(x_idx)
    ax_a2.set_xticklabels([str(k) for k in ks], fontsize=6.2)
    ax_a2.set_xlabel("Max VLM Budget per Image (Kcrop crops/img)")
    ax_a2.set_ylabel("\u0394(8B\u221232B)", fontsize=6.2, labelpad=2.0)

    fig.text(0.010, 0.940, "(a)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.044, 0.941, "VS-U-Judge Budget Pareto & 8B Advantage", fontsize=FS_TITLE, color=INK)

    # =========================================================================
    # (b) Grouped 28-Config Stability Plateau + CD-FSOD VS-Guard Pruning Horizon
    # =========================================================================
    s_rows = list(csv.DictReader((PAPER_DATA / "table6_sensitivity_sweeps.csv").open(encoding="utf-8")))
    rf_all = [r for r in s_rows if r["benchmark"] == "rf20vl"]
    cd_s = [r for r in s_rows if r["benchmark"] == "cdfsod"]

    # Group RF20-VL configs cleanly in exact table order (putting acc before loo cliff)
    rf_ord = [r for r in rf_all if not r["config_label"].startswith("ov_loo")] + \
             [r for r in rf_all if r["config_label"].startswith("ov_loo")]

    ax_b1 = fig.add_axes([0.568, 0.545, 0.382, 0.325])
    style_clean_axes(ax_b1, grid_axis="y")

    # Alternating vertical family bands
    families = [
        (0, 0, "Def."),
        (1, 6, "\u03c4vs"),
        (7, 10, "Tcal"),
        (11, 14, "gc"),
        (15, 16, "\u03b1ov"),
        (17, 18, "Tov"),
        (19, 21, "Acc"),
        (22, 27, "LOO"),
    ]
    for fi, (s0, s1, fname) in enumerate(families):
        if fi % 2 == 1:
            ax_b1.axvspan(s0 - 0.5, s1 + 0.5, color=STD_BG, alpha=0.80, zorder=0)
    # Plateau band 38.534 - 38.645
    ax_b1.axhspan(38.534, 38.645, color=P_TINT, alpha=0.65, zorder=1)
    ax_b1.axhline(38.634, color=P_MID, lw=0.70, ls=":", zorder=2)

    xs_r = np.arange(len(rf_ord))
    ys_r = np.array([float(r["mAP"]) for r in rf_ord])
    # Plot stable points vs cliff drops
    ok_idx = [i for i, r in enumerate(rf_ord) if r["config_label"] not in ("ov_loo_0.40", "ov_loo_0.50")]
    bad_idx = [i for i, r in enumerate(rf_ord) if r["config_label"] in ("ov_loo_0.40", "ov_loo_0.50")]
    ax_b1.plot(xs_r[22:], ys_r[22:], color=CHARCOAL, lw=0.95, ls="--", zorder=3)
    ax_b1.scatter([0], [ys_r[0]], s=24, marker="D", fc=P_DARK, ec=PAPER, lw=0.45, zorder=5)
    ax_b1.scatter(ok_idx[1:], ys_r[ok_idx[1:]], s=14, marker="o", fc=P_HERO, ec=PAPER, lw=0.35, zorder=4)
    ax_b1.scatter(bad_idx, ys_r[bad_idx], s=30, marker="X", fc=PAPER, ec=CHARCOAL, lw=1.00, zorder=6)

    ax_b1.text(0.02, 0.53, "26 configs: 38.534\u201338.645 (span 0.111)", transform=ax_b1.transAxes,
               ha="left", va="center", fontsize=6.1, fontweight="bold", color=P_DARK,
               bbox=dict(boxstyle="round,pad=0.22", fc=P_WASH, ec=P_MID, lw=0.50))
    ax_b1.annotate("LOO \u2265 0.40: 37.47 (\u22121.16)\n3 doms over-triggered",
                   xy=(bad_idx[0] - 0.25, ys_r[bad_idx[0]]), xytext=(13.5, 37.55),
                   ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK,
                   arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=CHARCOAL, lw=0.75))

    ax_b1.set_xticks([(s0 + s1) / 2.0 for s0, s1, _ in families])
    ax_b1.set_xticklabels([fn for _, _, fn in families], fontsize=6.1)
    ax_b1.tick_params(axis="x", length=0, pad=2.2)
    ax_b1.set_xlim(-0.8, len(rf_ord) - 0.2)
    ax_b1.set_ylim(37.15, 38.92)
    ax_b1.set_yticks([37.5, 38.0, 38.5])
    ax_b1.set_ylabel("RF20-VL mAP (32B)", fontsize=6.5)

    # --- b2: CD-FSOD VS-Guard Efficiency-Accuracy Horizon ---
    ax_b2 = fig.add_axes([0.568, 0.140, 0.382, 0.290])
    style_clean_axes(ax_b2, grid_axis="y")
    taus = [float(r["config_label"].replace("tau_vs_", "")) for r in cd_s]
    cd_maps = [float(r["mAP"]) for r in cd_s]
    pruned = [float(r["extra_info"].split("pruned=")[1].split("%")[0]) for r in cd_s]
    xc = np.arange(len(taus))

    # Shaded safe plateau [0.80, 0.95] -> indices 2..5
    ax_b2.axvspan(1.60, 5.40, color=P_WASH, alpha=0.90, zorder=0)

    ax_b2r = ax_b2.twinx()
    ax_b2r.bar(xc, pruned, width=0.46, color=G_LIGHT, ec=STD_BD, lw=0.45, alpha=0.90, zorder=1)
    ax_b2r.set_ylim(0, 48)
    ax_b2r.set_yticks([0, 20, 40])
    ax_b2r.set_yticklabels(["0%", "20%", "40%"], fontsize=6.1, color=MUTED)
    ax_b2r.set_ylabel("Pruned Imgs", fontsize=6.3, color=MUTED, labelpad=4.8)
    ax_b2r.spines["top"].set_visible(False)
    ax_b2r.spines["right"].set_color(STD_BD)
    ax_b2r.spines["right"].set_linewidth(0.45)

    # Keep curve above twin bars
    ax_b2.set_zorder(ax_b2r.get_zorder() + 1)
    ax_b2.patch.set_visible(False)
    ax_b2.plot(xc, cd_maps, color=P_DARK, lw=1.50, marker="o", ms=4.5, mfc=P_DARK, mec=PAPER, mew=0.45, zorder=5)
    ax_b2.text(3.5, 44.132, "44.12 mAP \u00b7 26.5% pruned (0.00 drop)",
               ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=P_DARK)

    ax_b2.set_xticks(xc)
    ax_b2.set_xticklabels([f"{t:.2f}" for t in taus], fontsize=6.1)
    ax_b2.set_xlim(-0.55, len(taus) - 0.45)
    ax_b2.set_ylim(44.02, 44.18)
    ax_b2.set_yticks([44.05, 44.10, 44.15])
    ax_b2.set_xlabel("CD-FSOD Vision-Saturation Threshold (\u03c4vs)")
    ax_b2.set_ylabel("CD-FSOD mAP", fontsize=6.5)

    fig.text(0.512, 0.940, "(b)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.546, 0.941, "Stability Plateau & VS-Guard Pruning", fontsize=FS_TITLE, color=INK)

    out = save_kbs_figure(fig, "fig5_pareto_sensitivity",
                          "Figure 5: VLM Budget Pareto Frontier and Hyperparameter Sensitivity")
    print("Saved upgraded Fig. 5:", out)


if __name__ == "__main__":
    main()

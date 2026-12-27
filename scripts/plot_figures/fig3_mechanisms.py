#!/usr/bin/env python3
"""Figure 3 (Sec. 4.3 Mechanism Verification): Streamlined Zero-Redundancy 3-Panel Mechanism Figure.

Double-column (6.85 x 2.86 in, exact 1:1 width), locked to S12 Cohere Pine single-hue palette:
  (a) PU-LOO-Gate 26-Domain Law: shaded dominance half-plane + vertical oracle-residual stems
      + embedded within-domain Spearman rho histogram (zero overlap with any main table).
  (b) S-BMA Localization Cliff Closure: focused AP50 vs AP75 dumbbell & AP75/AP50 tightening slope
      (pruned the redundant Table 4 5-module ablation bars!).
  (c) 0-Gradient Calibration vs. PriMP: upper ECE reduction dumbbell (3.3x-4.5x lower) + lower
      Prec@0.5 | FP@0.5 composition & confident detection yield (replaces Table 6 visually).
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
    fig = plt.figure(figsize=(W_DOUBLE, 2.88))

    # =========================================================================
    # (a) PU-LOO-Gate 26-Domain Law
    # =========================================================================
    ax_a = fig.add_axes([0.068, 0.160, 0.285, 0.720])
    style_clean_axes(ax_a, grid_axis="both")

    loo_rows = list(csv.DictReader((PAPER_DATA / "table6_loo_gate_26domains.csv").open(encoding="utf-8")))
    rhos = np.array([float(r["spearman_rho"]) for r in loo_rows])

    diag = np.linspace(0, 82, 100)
    ax_a.fill_between(diag, diag, 82, color=P_WASH, alpha=0.65, zorder=0)
    ax_a.fill_between(diag, 0, diag, color=STD_BG, alpha=0.45, zorder=0)
    ax_a.plot([0, 82], [0, 82], color=CHARCOAL, lw=0.80, ls="--", zorder=2)

    for r in loo_rows:
        x_or, y_fu, diff = float(r["oracle_solo_mAP"]), float(r["fused_mAP"]), float(r["fused_minus_oracle"])
        if diff >= 0:
            ax_a.plot([x_or, x_or], [x_or, y_fu], color=P_MID, lw=0.85, alpha=0.85, zorder=3)
        else:
            ax_a.plot([x_or, x_or], [x_or, y_fu], color=GRAY_MID, lw=0.80, ls=":", zorder=3)

    for r in loo_rows:
        x_or, y_fu, diff = float(r["oracle_solo_mAP"]), float(r["fused_mAP"]), float(r["fused_minus_oracle"])
        bm = r["benchmark"]
        mk = "o" if bm == "rf20vl" else "D"
        ms = 16 if bm == "rf20vl" else 18
        if diff >= 0:
            fc = P_HERO if bm == "rf20vl" else P_DARK
            ax_a.scatter(x_or, y_fu, s=ms, marker=mk, fc=fc, ec=PAPER, lw=0.45, zorder=5)
        else:
            ax_a.scatter(x_or, y_fu, s=ms + 4, marker=mk, fc=PAPER, ec=CHARCOAL, lw=0.90, zorder=5)

    h1 = ax_a.scatter([], [], s=15, marker="o", fc=P_HERO, ec=PAPER, lw=0.4, label="RF20-VL (20)")
    h2 = ax_a.scatter([], [], s=16, marker="D", fc=P_DARK, ec=PAPER, lw=0.4, label="CD-FSOD (6)")
    h3 = ax_a.scatter([], [], s=18, marker="o", fc=PAPER, ec=CHARCOAL, lw=0.85, label="Below oracle (4)")
    ax_a.legend(handles=[h1, h2, h3], loc="upper left", bbox_to_anchor=(0.01, 0.71),
                fontsize=6.2, handletextpad=0.32, labelspacing=0.22, borderpad=0.15)

    ax_a.text(
        0.03, 0.965,
        "Stream LOO \u03c1 = 0.868 (p = 6.2e-91)\nTop-3 hit: 26/26 (100%)\nBeats oracle: 22/26 (+2.08)",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.2, color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc=PAPER, ec=P_MID, lw=0.55, alpha=0.92),
        zorder=7,
    )

    ax_a.annotate("dreidel +6.0", xy=(48.7, 54.74), xytext=(33.0, 62.5),
                  fontsize=6.2, fontweight="bold", color=P_DARK, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color=P_HERO, lw=0.55))
    ax_a.annotate("waste +5.7", xy=(52.32, 57.99), xytext=(60.0, 48.0),
                  fontsize=6.2, color=P_HERO, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color=P_MID, lw=0.50))
    ax_a.annotate("water-meter\n(-2.4)", xy=(14.22, 11.85), xytext=(22.0, 4.5),
                  fontsize=6.2, color=MUTED, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.50))
    ax_a.text(74.5, 70.5, "y = x", fontsize=6.2, color=MUTED, rotation=45, ha="center", va="center")

    ax_a.set_xlim(0, 82)
    ax_a.set_ylim(0, 82)
    ax_a.set_xticks([0, 20, 40, 60, 80])
    ax_a.set_yticks([0, 20, 40, 60, 80])
    ax_a.set_xlabel("Hindsight Oracle Solo mAP (%)")
    ax_a.set_ylabel("Support-Gated Fused mAP (%)")

    ax_ins = ax_a.inset_axes([0.50, 0.18, 0.47, 0.29])
    ax_ins.set_facecolor(PAPER)
    bins = np.linspace(0.45, 1.0, 11)
    ax_ins.hist(rhos, bins=bins, color=P_MID, ec=PAPER, lw=0.45, alpha=0.90, zorder=3)
    med_rho = float(np.median(rhos))
    ax_ins.axvline(med_rho, color=P_DARK, lw=1.05, zorder=4)
    ax_ins.set_xlim(0.44, 1.02)
    ax_ins.set_xticks([0.5, 0.75, 1.0])
    ax_ins.set_xticklabels(["0.5", "0.75", "1.0"], fontsize=6.2)
    ax_ins.set_yticks([])
    ax_ins.set_xlabel("Within-domain \u03c1", fontsize=6.2, labelpad=1.0)
    ax_ins.text(0.47, 0.92, f"Med. {med_rho:.2f}\n21/26 \u2265 0.80", transform=ax_ins.transAxes,
                ha="right", va="top", fontsize=6.2, color=P_DARK)
    for sp in ("top", "right", "left"):
        ax_ins.spines[sp].set_visible(False)
    ax_ins.spines["bottom"].set_color(CHARCOAL)
    ax_ins.spines["bottom"].set_linewidth(0.45)
    ax_ins.tick_params(axis="x", length=1.6, pad=1.0)

    fig.text(0.010, 0.930, "(a)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.044, 0.931, "PU-LOO-Gate 26-Domain Law", fontsize=FS_TITLE, color=INK)

    # =========================================================================
    # (b) Streamlined S-BMA Localization Cliff Closure (Zero Table 4 duplication!)
    # =========================================================================
    abl_rows = list(csv.DictReader((PAPER_DATA / "table4_component_ablation.csv").open(encoding="utf-8")))
    abl_map = {r["variant"]: r for r in abl_rows}
    stages = [
        ("w/o\nS-BMA", abl_map["w/o S-BMA (No Box Margin Alignment)"]),
        ("Post-Only\nS-BMA", abl_map["Post-Fusion S-BMA Only"]),
        ("Full\nS-BMA", abl_map["Full AdaProto-ICL (Vision-Only)"]),
    ]
    xs = np.arange(3)
    ap50 = [float(s[1]["AP50"]) for s in stages]
    ap75 = [float(s[1]["AP75"]) for s in stages]
    ratio = [float(s[1]["mean_domain_AP75_over_AP50"]) for s in stages]

    ax_b = fig.add_axes([0.412, 0.160, 0.198, 0.665])
    style_clean_axes(ax_b, grid_axis="y")

    # Paired vertical bridge showing AP50 -> AP75 cliff narrowing!
    w_bar = 0.30
    ax_b.bar(xs - w_bar / 2, ap50, width=w_bar, color=G_LIGHT, ec=CHARCOAL, lw=0.45, zorder=2, label="AP50")
    ax_b.bar(xs + w_bar / 2, ap75, width=w_bar, color=P_HERO, ec=PAPER, lw=0.45, zorder=3, label="AP75")
    for xi, v50, v75 in zip(xs, ap50, ap75):
        v50_r = int(v50 * 10.0 + 0.5) / 10.0
        v75_r = int(v75 * 10.0 + 0.5) / 10.0
        ax_b.text(xi - w_bar / 2 - 0.02, v50 + 1.0, f"{v50_r:.1f}", ha="center", va="bottom", fontsize=6.2, color=MUTED)
        ax_b.text(xi + w_bar / 2 + 0.04, v75 + 1.0, f"{v75_r:.1f}", ha="center", va="bottom", fontsize=6.2,
                  fontweight="bold" if xi == 2 else "normal", color=P_DARK)

    # Horizontal jump arrow on AP75 (+2.14, exact AP75 Wilcoxon p=1.35e-3) comfortably clear of 37.3
    ax_b.annotate("", xy=(2.18, 47.5), xytext=(0.18, 47.5),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.30", color=P_DARK, lw=1.05), zorder=5)
    ax_b.text(1.18, 49.5, "+2.14 AP75 (p=1.3e-3)", ha="center", va="bottom",
              fontsize=6.2, fontweight="bold", color=P_DARK,
              bbox=dict(boxstyle="round,pad=0.18", fc=P_WASH, ec=P_MID, lw=0.45))

    ax_br = ax_b.twinx()
    l_r, = ax_br.plot(xs, ratio, color=P_DARK, lw=1.30, ls="-", marker="o", ms=4.5,
                      mfc=PAPER, mec=P_DARK, mew=1.05, zorder=6, label="AP75/50")
    for xi, rv in zip(xs, ratio):
        ax_br.text(xi, rv + 0.0055, f"{rv:.3f}", ha="center", va="bottom", fontsize=6.2,
                   fontweight="bold" if xi == 2 else "normal", color=P_DARK)

    # Combined clean single-row legend comfortably below panel title
    h_b, lbl_b = ax_b.get_legend_handles_labels()
    ax_b.legend(h_b + [l_r], lbl_b + ["Ratio"], loc="lower center", bbox_to_anchor=(0.48, 1.025),
                ncol=3, fontsize=6.2, handlelength=1.1, handletextpad=0.22, columnspacing=0.50, borderpad=0.0)

    ax_b.set_xlim(-0.52, 2.52)
    ax_b.set_ylim(0, 92)
    ax_b.set_yticks([0, 20, 40, 60])
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([s[0] for s in stages], fontsize=6.2)
    ax_b.set_ylabel("RF20-VL Detection AP (%)")
    # Lift Ratio curve cleanly above 60.0 bars (0.564 sits around left-y=70!)
    ax_br.set_ylim(0.410, 0.614)
    ax_br.set_yticks([0.55, 0.58, 0.61])
    ax_br.set_ylabel("AP75 / AP50", color=P_DARK, fontsize=6.4, labelpad=3.8)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_color(P_HERO)
    ax_br.spines["right"].set_linewidth(0.50)
    ax_br.tick_params(axis="y", labelsize=6.2, colors=P_DARK, length=2.0, pad=1.8)

    fig.text(0.372, 0.930, "(b)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.406, 0.931, "S-BMA Cliff Closure", fontsize=FS_TITLE, color=INK)

    # =========================================================================
    # (c) 0-Grad Calibration vs. PriMP (ECE Dumbbell + Prec/FP Split & Yield)
    # =========================================================================
    cal_rows = list(csv.DictReader((PAPER_DATA / "table6_calibration_ece.csv").open(encoding="utf-8")))
    cal = {(r["benchmark"], r["method"]): r for r in cal_rows}
    bm_rf, bm_cd = "Roboflow-20VL (20 doms)", "CD-FSOD (6 doms)"

    ax_c1 = fig.add_axes([0.752, 0.570, 0.218, 0.275])
    style_clean_axes(ax_c1, grid_axis="x")
    y_bm = np.array([1.0, 0.0])
    ece_uncal = [float(cal[(bm_rf, "Uncalibrated Visual Detector")]["ECE"]),
                 float(cal[(bm_cd, "Uncalibrated Visual Detector")]["ECE"])]
    ece_primp = [float(cal[(bm_rf, "PriMP (KBS 2026)")]["ECE"]),
                 float(cal[(bm_cd, "PriMP (KBS 2026)")]["ECE"])]
    ece_ours = [float(cal[(bm_rf, "AdaProto-ICL (Vision-Only, Calibrated)")]["ECE"]),
                float(cal[(bm_cd, "AdaProto-ICL (Vision-Only, Calibrated)")]["ECE"])]

    for yi, eu, ep, eo, tag in zip(y_bm, ece_uncal, ece_primp, ece_ours, ["3.3\u00d7\u2193", "4.5\u00d7\u2193"]):
        ax_c1.plot([eo, max(eu, ep)], [yi, yi], color=STD_BD, lw=0.95, zorder=2)
        ax_c1.annotate("", xy=(eo + 0.008, yi), xytext=(ep - 0.006, yi),
                       arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.30", color=P_HERO, lw=1.35),
                       zorder=4)
        ax_c1.text((ep + eo) / 2.0, yi + 0.23, tag, ha="center", va="bottom",
                   fontsize=6.3, fontweight="bold", color=P_DARK)
        ax_c1.text(eo, yi - 0.26, f"{eo:.3f}", ha="center", va="top", fontsize=6.2, fontweight="bold", color=P_HERO)
        ax_c1.text(ep, yi - 0.26, f"{ep:.3f}", ha="center", va="top", fontsize=6.2, color=CHARCOAL)

    ax_c1.scatter(ece_uncal, y_bm, s=18, marker="s", fc=G_LIGHT, ec=MUTED, lw=0.65, zorder=5, label="Uncal.")
    ax_c1.scatter(ece_primp, y_bm, s=22, marker="D", fc=CHARCOAL, ec=PAPER, lw=0.45, zorder=6, label="PriMP")
    ax_c1.scatter(ece_ours, y_bm, s=26, marker="o", fc=P_HERO, ec=PAPER, lw=0.50, zorder=7, label="Ours")

    ax_c1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.04), ncol=3,
                 fontsize=6.2, handletextpad=0.15, columnspacing=0.55, borderpad=0.0)
    ax_c1.set_yticks(y_bm)
    ax_c1.set_yticklabels(["RF20", "CD"], fontsize=6.3)
    ax_c1.set_ylim(-0.68, 1.68)
    ax_c1.set_xlim(0.0, 0.215)
    ax_c1.set_xticks([0.0, 0.1, 0.2])
    ax_c1.set_xlabel("ECE (lower is better)", fontsize=6.4)
    ax_c1.tick_params(axis="y", length=0, pad=2.5)

    ax_c2 = fig.add_axes([0.752, 0.160, 0.142, 0.280])
    style_clean_axes(ax_c2, grid_axis="x")
    rows_c2 = [
        ("RF20 Ours", float(cal[(bm_rf, "AdaProto-ICL (Vision-Only, Calibrated)")]["Precision_at_0.5"]) * 100,
         float(cal[(bm_rf, "AdaProto-ICL (Vision-Only, Calibrated)")]["FP_rate_at_0.5"]) * 100, "35.1k", True),
        ("RF20 PriMP", float(cal[(bm_rf, "PriMP (KBS 2026)")]["Precision_at_0.5"]) * 100,
         float(cal[(bm_rf, "PriMP (KBS 2026)")]["FP_rate_at_0.5"]) * 100, "14.2k", False),
        ("CD Ours", float(cal[(bm_cd, "AdaProto-ICL (Vision-Only, Calibrated)")]["Precision_at_0.5"]) * 100,
         float(cal[(bm_cd, "AdaProto-ICL (Vision-Only, Calibrated)")]["FP_rate_at_0.5"]) * 100, "35.8k", True),
        ("CD PriMP", float(cal[(bm_cd, "PriMP (KBS 2026)")]["Precision_at_0.5"]) * 100,
         float(cal[(bm_cd, "PriMP (KBS 2026)")]["FP_rate_at_0.5"]) * 100, "18.0k", False),
    ]
    yc2 = np.array([3.3, 2.4, 1.1, 0.2])
    for yi, (lbl, prec, fpr, ndet, is_ours) in zip(yc2, rows_c2):
        ax_c2.barh(yi, prec, height=0.62, color=P_HERO if is_ours else GRAY_MID, ec=PAPER, lw=0.4, zorder=3)
        ax_c2.barh(yi, fpr, left=prec, height=0.62,
                   color=P_TINT if is_ours else G_LIGHT,
                   ec=P_MID if is_ours else CHARCOAL, lw=0.45,
                   hatch="" if is_ours else "////", zorder=3)
        if prec >= 38:
            ax_c2.text(prec / 2.0, yi, f"{prec:.0f}%", ha="center", va="center",
                       fontsize=6.2, fontweight="bold" if is_ours else "normal",
                       color=PAPER if is_ours else INK, zorder=5)
        ax_c2.text(104.5, yi, f"{fpr:.0f}% ({ndet})", ha="left", va="center",
                   fontsize=6.2, fontweight="bold" if is_ours else "normal",
                   color=P_DARK if is_ours else MUTED, clip_on=False)

    ax_c2.text(104.5, 3.82, "FP% (N)", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=INK, clip_on=False)
    ax_c2.set_yticks(yc2)
    ax_c2.set_yticklabels([r[0] for r in rows_c2], fontsize=6.2)
    ax_c2.set_xlim(0, 100)
    ax_c2.set_xticks([0, 50, 100])
    ax_c2.set_xticklabels(["0", "50", "100"], fontsize=6.2)
    ax_c2.set_xlabel("Prec | FP@0.5 (%)", fontsize=6.4)
    ax_c2.tick_params(axis="y", length=0, pad=2.5)

    fig.text(0.704, 0.930, "(c)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.738, 0.931, "0-Grad Calibration vs. PriMP", fontsize=FS_TITLE, color=INK)

    out = save_kbs_figure(fig, "fig3_mechanisms", "Figure 3: Quantitative Verification of Core Mechanisms")
    print("Saved streamlined Fig. 3:", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Figure 4 (Sec. 4.4 Generalization & Multi-Shot): Upgraded Cross-Domain Dumbbell & 54-Episode Scaling.

Double-column (6.85 x 3.68 in, exact 1:1 width), locked to S12 Cohere Pine single-hue palette:
  (a) 20-Domain RF20-VL Paired Range Dumbbell (PriMP KBS'26 -> World #1 lababa -> AdaProto-ICL 8B):
      exposes simultaneously the massive 20/20 leap over PriMP and 12/20 victories over #1 lababa.
  (b) Stacked Multi-Shot & Symmetric PU Law (zero inset overlap!):
      - Upper: CD-FSOD 54-episode 3-seed (1/5/10-shot) scaling curves with Mean +/- SD bands + shaded
        0-grad advantage envelope over fine-tuned CD-ViTO (+13.9 mAP).
      - Lower: Complete 6-domain CD-FSOD (5s & 10s) vs exhaustive RF20-VL symmetric PU gain profile.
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

SHORT_DOM = {
    "aquarium-combined": "aquarium",
    "defect-detection": "defect-det",
    "flir-camera-objects": "flir-camera",
    "lacrosse-object-detection": "lacrosse-det",
    "new-defects-in-wood": "wood-defects",
    "the-dreidel-project": "dreidel-project",
}


def main() -> None:
    apply_kbs_style()
    fig = plt.figure(figsize=(W_DOUBLE, 3.68))

    # =========================================================================
    # (a) 20-Domain RF20-VL Paired Range Dumbbell (PriMP -> #1 lababa -> Ours 8B)
    # =========================================================================
    ax_a = fig.add_axes([0.140, 0.115, 0.345, 0.760])
    style_clean_axes(ax_a, grid_axis="x")

    rows1 = list(csv.DictReader((PAPER_DATA / "table1_rf20vl_per_domain.csv").open(encoding="utf-8")))
    items = []
    for r in rows1:
        dom = SHORT_DOM.get(r["domain"], r["domain"])
        primp = float(r["PriMP"])
        lab = float(r["lababa_1"])
        ours = float(r["Ours_8B_U16"])
        items.append((dom, primp, lab, ours, ours - lab))
    items.sort(key=lambda t: t[4], reverse=True)

    y_pos = np.arange(len(items))[::-1]
    for yi, (dom, primp, lab, ours, delta) in zip(y_pos, items):
        if yi % 2 == 0:
            ax_a.axhspan(yi - 0.45, yi + 0.45, color=STD_BG, alpha=0.55, zorder=0)
        lo_all, hi_all = min(primp, lab, ours), max(primp, lab, ours)
        ax_a.plot([lo_all, hi_all], [yi, yi], color=STD_BD, lw=0.80, zorder=2)
        if delta >= 0:
            ax_a.plot([lab, ours], [yi, yi], color=P_HERO, lw=2.05, zorder=3)
        else:
            ax_a.plot([ours, lab], [yi, yi], color=GRAY_MID, lw=1.35, ls="--", zorder=3)

        ax_a.scatter(primp, yi, s=15, marker="s", fc=PAPER, ec=MUTED, lw=0.65, zorder=4)
        ax_a.scatter(lab, yi, s=19, marker="D", fc=G_LIGHT, ec=CHARCOAL, lw=0.65, zorder=5)
        if delta >= 0:
            ax_a.scatter(ours, yi, s=24, marker="o", fc=P_HERO, ec=PAPER, lw=0.45, zorder=6)
        else:
            ax_a.scatter(ours, yi, s=22, marker="o", fc=PAPER, ec=CHARCOAL, lw=0.85, zorder=6)

        sgn = "+" if delta >= 0 else "-"
        d_abs = abs(delta)
        d_r1 = int(d_abs * 10.0 + 0.5000001) / 10.0
        dtxt = (f"{delta:+.2f}" if d_abs < 0.1 else f"{sgn}{d_r1:.1f}") + ("*" if dom == "water-meter" else "")
        ax_a.text(72.0, yi, dtxt, ha="left", va="center", fontsize=6.2,
                  fontweight="bold" if delta >= 5.0 else "normal",
                  color=P_DARK if delta >= 0 else MUTED, clip_on=False)

    h_p = ax_a.scatter([], [], s=15, marker="s", fc=PAPER, ec=MUTED, lw=0.65, label="PriMP")
    h_l = ax_a.scatter([], [], s=18, marker="D", fc=G_LIGHT, ec=CHARCOAL, lw=0.65, label="#1 lababa")
    h_o = ax_a.scatter([], [], s=22, marker="o", fc=P_HERO, ec=PAPER, lw=0.45, label="Ours (8B)")
    ax_a.legend(handles=[h_p, h_l, h_o], loc="lower center", bbox_to_anchor=(0.48, 1.015),
                ncol=3, fontsize=6.2, handletextpad=0.20, columnspacing=0.70, borderpad=0.0)

    ax_a.text(72.0, 19.75, "\u0394 vs #1", ha="left", va="bottom", fontsize=6.2,
              fontweight="bold", color=INK, clip_on=False)
    # Place summary pill in open middle-right cavity (y=3..7, x=40..70) with ZERO marker occlusion!
    ax_a.text(0.98, 0.255, "Wins: 12/20 vs #1\n20/20 vs PriMP\n+2.64 mAP (*VLM +30.9)",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.2, color=P_DARK,
              bbox=dict(boxstyle="round,pad=0.24", fc=P_WASH, ec=P_MID, lw=0.50, alpha=0.94),
              zorder=7)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([t[0] for t in items], fontsize=6.2)
    ax_a.set_ylim(-0.7, 19.7)
    ax_a.set_xlim(-2.0, 70.5)
    ax_a.set_xticks([0, 20, 40, 60])
    ax_a.set_xlabel("Roboflow-20VL Per-Domain mAP (%)")
    ax_a.tick_params(axis="y", length=0, pad=2.5)

    fig.text(0.010, 0.945, "(a)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.044, 0.946, "RF20-VL 20-Domain Leap: PriMP / #1 / Ours", fontsize=FS_TITLE, color=INK)

    # =========================================================================
    # (b) Stacked: CD-FSOD 54-Episode 3-Seed Scaling (top) + Symmetric PU Law (bottom)
    # =========================================================================
    ms_rows = {r["shot"]: r for r in csv.DictReader((PAPER_DATA / "table3_cdfsod_multishot_3seed.csv").open(encoding="utf-8"))}
    shots = ["1-shot", "5-shot", "10-shot"]

    m_vis = np.array([float(ms_rows[s]["Ours_Vision_w_PU_mean"]) for s in shots])
    s_vis = np.array([float(ms_rows[s]["Ours_Vision_w_PU_std"]) for s in shots])
    m_nopu = np.array([float(ms_rows[s]["Ours_Vision_wo_PU_mean"]) for s in shots])
    m_2bb = np.array([float(ms_rows[s]["Ours_2BB_mean"]) for s in shots])
    s_2bb = np.array([float(ms_rows[s]["Ours_2BB_std"]) for s in shots])
    m_vito = np.array([float(ms_rows[s]["CD_ViTO_FT"]) for s in shots])

    ax_b1 = fig.add_axes([0.630, 0.505, 0.352, 0.345])
    style_clean_axes(ax_b1, grid_axis="y")
    xs = np.array([0, 1, 2])

    ax_b1.fill_between(xs, m_vito, m_vis, color=P_WASH, alpha=0.65, zorder=1)
    ax_b1.fill_between(xs, m_vis - s_vis, m_vis + s_vis, color=P_TINT, alpha=0.72, zorder=2)
    ax_b1.fill_between(xs, m_2bb - s_2bb, m_2bb + s_2bb, color=G_LIGHT, alpha=0.55, zorder=2)

    ax_b1.plot(xs, m_vis, color=P_DARK, lw=1.55, marker="o", ms=4.5, mfc=P_DARK, mec=PAPER, mew=0.45,
               zorder=6, label="Vision-Only (w/ PU)")
    ax_b1.plot(xs, m_nopu, color=P_MID, lw=1.00, ls="--", marker="s", ms=3.8, mfc=PAPER, mec=P_HERO, mew=0.75,
               zorder=5, label="Vision-Only (w/o PU)")
    ax_b1.plot(xs, m_2bb, color=P_HERO, lw=1.15, ls="-.", marker="^", ms=4.2, mfc=P_MID, mec=P_DARK, mew=0.50,
               zorder=5, label="AdaProto-ICL (2-BB)")
    ax_b1.plot(xs, m_vito, color=CHARCOAL, lw=1.10, ls=":", marker="D", ms=4.0, mfc=PAPER, mec=CHARCOAL, mew=0.80,
               zorder=4, label="CD-ViTO (Fine-Tuned)")

    # Endpoint labels kept strictly INSIDE xlim (-0.18, 2.76) -> zero bbox expansion!
    ax_b1.text(2.07, m_vis[2] + 0.5, f"{m_vis[2]:.1f}\u00b1{s_vis[2]:.2f}", ha="left", va="center",
               fontsize=6.2, fontweight="bold", color=P_DARK)
    ax_b1.text(2.07, m_2bb[2], f"{m_2bb[2]:.1f}\u00b1{s_2bb[2]:.2f}", ha="left", va="center",
               fontsize=6.2, color=P_HERO)
    ax_b1.text(2.07, m_vito[2], f"{m_vito[2]:.1f}", ha="left", va="center", fontsize=6.2, color=CHARCOAL)

    ax_b1.annotate("", xy=(1.88, m_vis[2] - 0.8), xytext=(1.88, m_vito[2] + 0.8),
                   arrowprops=dict(arrowstyle="<->", color=P_HERO, lw=0.95), zorder=7)
    ax_b1.text(1.80, (m_vis[2] + m_vito[2]) / 2.0 + 1.8, "+13.9\n0-Grad", ha="right", va="center",
               fontsize=6.2, fontweight="bold", color=P_DARK)

    ax_b1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2,
                 fontsize=6.1, handlelength=1.9, handletextpad=0.30, columnspacing=0.70, labelspacing=0.18, borderpad=0.0)
    ax_b1.set_xticks(xs)
    ax_b1.set_xticklabels(shots, fontsize=6.3)
    ax_b1.set_xlim(-0.18, 2.82)
    ax_b1.set_ylim(14, 49.5)
    ax_b1.set_yticks([20, 30, 40])
    ax_b1.set_ylabel("CD-FSOD Mean mAP (%)")

    # --- b2: Dedicated Complete CD-FSOD + RF20-VL Symmetric PU Law ---
    ax_b2 = fig.add_axes([0.665, 0.115, 0.317, 0.285])
    style_clean_axes(ax_b2, grid_axis="x")

    pd_rows = list(csv.DictReader((PAPER_DATA / "table3_cdfsod_multishot_per_domain.csv").open(encoding="utf-8")))
    pu5 = {r["domain"]: float(r["PU_net_gain"]) for r in pd_rows if r["shot"] == "5-shot"}
    pu10 = {r["domain"]: float(r["PU_net_gain"]) for r in pd_rows if r["shot"] == "10-shot"}

    pu_items = [
        ("UODD (Sparse)", pu10["UODD"], pu5["UODD"]),
        ("DIOR (Sparse)", pu10["DIOR"], pu5["DIOR"]),
        ("ArTaxOr", pu10["ArTaxOr"], pu5["ArTaxOr"]),
        ("NEU-DET", pu10["NEU-DET"], pu5["NEU-DET"]),
        ("DeepFish", pu10["DeepFish"], pu5["DeepFish"]),
        ("Clipart1k", pu10["Clipart1k"], pu5["Clipart1k"]),
        ("RF20-VL (Exh.)", -0.25, None),
    ]
    yp = np.arange(len(pu_items))[::-1]
    h_b = 0.38
    for yi, (lbl, g10, g5) in zip(yp, pu_items):
        if g5 is not None:
            ax_b2.barh(yi + h_b / 2, g10, height=h_b * 0.86, color=P_DARK if g10 >= 0.5 else P_HERO,
                       ec=PAPER, lw=0.35, zorder=3)
            ax_b2.barh(yi - h_b / 2, g5, height=h_b * 0.86, color=P_MID, ec=PAPER, lw=0.35, zorder=3)
            if lbl.startswith("UODD"):
                ax_b2.text(g10 + 0.05, yi + 0.23, f"{g10:+.2f}", ha="left", va="center",
                           fontsize=6.1, fontweight="bold", color=P_DARK)
                ax_b2.text(g5 + 0.05, yi - 0.23, f"{g5:+.2f}", ha="left", va="center",
                           fontsize=6.1, color=P_HERO)
            elif lbl.startswith("DIOR"):
                ax_b2.text(max(g10, g5) + 0.06, yi, f"{g10:+.2f} / {g5:+.2f}", ha="left", va="center",
                           fontsize=6.1, fontweight="bold", color=P_DARK)
            elif abs(g10) >= 0.25:
                ax_b2.text(g10 + 0.06, yi + h_b / 2, f"{g10:+.2f}", ha="left", va="center",
                           fontsize=6.1, color=P_DARK)
            elif lbl == "DeepFish":
                ax_b2.text(0.06, yi, "0.00", ha="left", va="center", fontsize=6.0, color=MUTED)
        else:
            ax_b2.barh(yi, g10, height=0.52, color=G_LIGHT, ec=CHARCOAL, lw=0.45, zorder=3)
            ax_b2.text(g10 - 0.06, yi, f"{g10:+.2f}", ha="right", va="center", fontsize=6.1, color=MUTED)

    ax_b2.axvline(0.0, color=CHARCOAL, lw=0.70, zorder=4)
    p10 = plt.Rectangle((0, 0), 1, 1, fc=P_DARK, ec=PAPER, lw=0.3)
    p5 = plt.Rectangle((0, 0), 1, 1, fc=P_MID, ec=PAPER, lw=0.3)
    ax_b2.legend([p10, p5], ["10-shot", "5-shot"], loc="lower right", bbox_to_anchor=(0.99, 0.02),
                 fontsize=6.2, handlelength=1.1, handletextpad=0.3, labelspacing=0.18, borderpad=0.15)
    ax_b2.set_yticks(yp)
    ax_b2.set_yticklabels([t[0] for t in pu_items], fontsize=6.2)
    ax_b2.set_xlim(-0.80, 2.15)
    ax_b2.set_xticks([-0.5, 0, 0.5, 1.0, 1.5])
    ax_b2.set_xticklabels(["-0.5", "0", "+0.5", "+1.0", "+1.5"], fontsize=6.2)
    ax_b2.set_xlabel("Symmetric PU Gain \u0394mAP (12/12 sparse wins)", fontsize=6.3)
    ax_b2.tick_params(axis="y", length=0, pad=2.2)

    fig.text(0.562, 0.945, "(b)", fontsize=FS_PANEL, fontweight="bold", color=INK)
    fig.text(0.596, 0.946, "CD-FSOD 54-Ep. Scaling & PU Law", fontsize=FS_TITLE, color=INK)

    out = save_kbs_figure(fig, "fig4_generalization_shots",
                          "Figure 4: Cross-Domain Generalization, Multi-Shot Scaling, and Symmetric PU Law")
    print("Saved polished Fig. 4:", out)


if __name__ == "__main__":
    main()

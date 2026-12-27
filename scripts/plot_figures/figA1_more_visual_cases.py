#!/usr/bin/env python3
"""Appendix Figure A1: Extended 7-Domain SOTA Head-to-Head Gallery (Completing All 13 Curated Domains).

Double-column (6.85 x 8.32 in, exact 1:1 width), locked to S12 Cohere Pine + monochrome neutrals:
  - 5-column SOTA head-to-head matching main Fig. 6:
      GT | OWLv2-L (NeurIPS'23) | PriMP (KBS'26) | Vision-Only (Ours) | AdaProto-ICL 8B (Ours)
  - Covers the remaining 7 curated domains (including honest case GWHD2021 where PriMP reaches 0.80!).
"""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from kbs_style import (
    W_DOUBLE, VIS_RAW, VIS_BOXES,
    P_DARK, P_HERO, MUTED, CHARCOAL, INK,
    apply_kbs_style, save_kbs_figure,
)
from fig6_qualitative_gallery import (
    match_tp_flags, prepare_display_image, draw_panel,
)


def main() -> None:
    apply_kbs_style()
    bdata = json.loads(VIS_BOXES.read_text(encoding="utf-8"))["cases"]

    cases_spec = [
        dict(key="cdfsod_ArTaxOr_succ_01_id396f04c06c2df2788613ee746dba62ac",
             title="ArTaxOr", bm="CD-FSOD", mod="Macro Insect", mech="VS-Guard SKIP", show_tags=True),
        dict(key="rf20vl_the-dreidel-project_succ_01_id27",
             title="Dreidel", bm="RF20-VL", mod="Rare Object", mech="Mask + VLM", show_tags=True),
        dict(key="rf20vl_gwhd2021_succ_02_id336",
             title="GWHD2021", bm="RF20-VL", mod="Wheat Crowd", mech="2\u00d72 SAHI", show_tags=False),
        dict(key="rf20vl_recode-waste_succ_01_id162",
             title="Recode-Waste", bm="RF20-VL", mod="Recycling", mech="MP-DLDA+LOO", show_tags=False),
        dict(key="rf20vl_all-elements_succ_03_id55",
             title="All-Elements", bm="RF20-VL", mod="Dense GUI", mech="Crop-Zoom", show_tags=False),
        dict(key="rf20vl_dentalai_succ_01_id55",
             title="DentalAI", bm="RF20-VL", mod="Dental X-Ray", mech="Proto-Snap", show_tags=False),
        dict(key="cdfsod_NEU-DET_succ_02_id1722",
             title="NEU-DET", bm="CD-FSOD", mod="Steel Defect", mech="Proto-Snap", show_tags=False),
    ]

    fig_w = W_DOUBLE
    n_rows = len(cases_spec)
    left_m = 0.04
    spine_w = 0.82
    gap_spine = 0.05
    gap_c = 0.028
    right_m = 0.04
    cell_w = (fig_w - left_m - spine_w - gap_spine - 4 * gap_c - right_m) / 5.0  # 1.158 in
    cell_h = 1.06
    gap_r = 0.058
    top_h = 0.45
    bot_h = 0.04
    fig_h = top_h + n_rows * cell_h + (n_rows - 1) * gap_r + bot_h

    fig = plt.figure(figsize=(fig_w, fig_h))

    leg_handles = [
        Line2D([0], [0], color=INK, lw=1.20, label="Ground Truth"),
        Line2D([0], [0], color=P_HERO, lw=1.40, label="True Positive (IoU \u2265 0.50)"),
        Line2D([0], [0], color=CHARCOAL, lw=1.10, ls="--", label="False Positive / Wrong Class"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.54, 0.996),
               ncol=3, fontsize=6.3, handlelength=1.55, handletextpad=0.35, columnspacing=1.05, frameon=False)

    col_x = [left_m + spine_w + gap_spine + i * (cell_w + gap_c) for i in range(5)]
    hdr_y = (fig_h - top_h + 0.04) / fig_h
    col_titles = [
        ("Ground Truth", INK, False),
        ("OWLv2-L (NeurIPS'23)", CHARCOAL, False),
        ("PriMP (KBS'26)", CHARCOAL, False),
        ("Vision-Only (Ours)", INK, False),
        ("AdaProto-ICL 8B (Ours)", P_DARK, True),
    ]
    for cx, (ct, cc, cb) in zip(col_x, col_titles):
        fig.text((cx + cell_w / 2.0) / fig_w, hdr_y, ct, ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold" if cb else "normal", color=cc)

    for r_idx, spec in enumerate(cases_spec):
        c = bdata[spec["key"]]
        raw_p = VIS_RAW / f"{spec['key']}.png"
        img, iw, ih, pad_x, pad_y = prepare_display_image(raw_p, xray_stretch=False)
        orig_sz = tuple(c["orig_size"])

        y_bot = fig_h - top_h - (r_idx + 1) * cell_h - r_idx * gap_r
        y_mid = (y_bot + cell_h / 2.0) / fig_h

        gt, owl, pri, vis, f8 = c["gt"], c["owlv2"], c["primp"], c["vision_only"], c["full_8b"]
        tp_owl = match_tp_flags(gt, owl)
        tp_pri = match_tp_flags(gt, pri)
        tp_vis = match_tp_flags(gt, vis)
        tp_f8 = match_tp_flags(gt, f8)

        sp_x = (left_m + spine_w - 0.02) / fig_w
        fig.text(sp_x, y_mid + 0.028, spec["title"], ha="right", va="center",
                 fontsize=7.0, fontweight="bold", color=INK)
        fig.text(sp_x, y_mid + 0.008, f"{spec['bm']} \u00b7 {spec['mod']}", ha="right", va="center",
                 fontsize=6.22, color=MUTED)
        fig.text(sp_x, y_mid - 0.012, spec["mech"], ha="right", va="center",
                 fontsize=6.22, color=P_HERO)
        fig.text(sp_x, y_mid - 0.032, f"IoU {f8['mean_tp_iou']:.2f} \u00b7 {c['regime_8b']}", ha="right", va="center",
                 fontsize=6.22, color=CHARCOAL)

        ax0 = fig.add_axes([col_x[0] / fig_w, y_bot / fig_h, cell_w / fig_w, cell_h / fig_h])
        draw_panel(ax0, img, iw, ih, pad_x, pad_y, orig_sz, gt["boxes_xyxy"], gt["category_names"], None, None,
                   is_gt=True, hud_text=f"GT (n={gt['n_gt']})")

        ax1 = fig.add_axes([col_x[1] / fig_w, y_bot / fig_h, cell_w / fig_w, cell_h / fig_h])
        draw_panel(ax1, img, iw, ih, pad_x, pad_y, orig_sz, owl["boxes_xyxy"], owl["category_names"],
                   owl["scores"], tp_owl, show_tags=False, max_draw_boxes=12, fp_hatch=False,
                   hud_text=f"F1 {owl['f1_50']:.2f} ({owl['tp']}T/{owl['n_pred']-owl['tp']}F)")

        ax2 = fig.add_axes([col_x[2] / fig_w, y_bot / fig_h, cell_w / fig_w, cell_h / fig_h])
        draw_panel(ax2, img, iw, ih, pad_x, pad_y, orig_sz, pri["boxes_xyxy"], pri["category_names"],
                   pri["scores"], tp_pri, show_tags=spec["show_tags"], max_tags=1, max_draw_boxes=18,
                   hud_text=f"F1 {pri['f1_50']:.2f} ({pri['tp']}T/{pri['n_pred']-pri['tp']}F)")

        ax3 = fig.add_axes([col_x[3] / fig_w, y_bot / fig_h, cell_w / fig_w, cell_h / fig_h])
        draw_panel(ax3, img, iw, ih, pad_x, pad_y, orig_sz, vis["boxes_xyxy"], vis["category_names"],
                   vis["scores"], tp_vis, show_tags=spec["show_tags"], max_tags=1,
                   hud_text=f"F1 {vis['f1_50']:.2f} ({vis['tp']}T/{vis['n_pred']-vis['tp']}F)")

        ax4 = fig.add_axes([col_x[4] / fig_w, y_bot / fig_h, cell_w / fig_w, cell_h / fig_h])
        draw_panel(ax4, img, iw, ih, pad_x, pad_y, orig_sz, f8["boxes_xyxy"], f8["category_names"],
                   f8["scores"], tp_f8, is_hero_col=True, show_tags=spec["show_tags"], max_tags=1,
                   hud_text=f"F1 {f8['f1_50']:.2f} ({f8['tp']}T/{f8['n_pred']-f8['tp']}F)")

    out = save_kbs_figure(fig, "figA1_more_visual_cases",
                          "Appendix Figure A1: Extended Seven-Domain SOTA Head-to-Head Gallery", dpi=400)
    print("Saved 5-column SOTA Fig. A1:", out)


if __name__ == "__main__":
    main()

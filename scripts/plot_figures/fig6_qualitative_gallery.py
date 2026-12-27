#!/usr/bin/env python3
"""Figure 6 (Sec. 4.6 Qualitative Analysis): 5-Column SOTA Head-to-Head Across 6 Imaging Modalities.

Double-column (6.85 x 7.78 in, exact 1:1 width), locked to S12 Cohere Pine + monochrome neutrals:
  - 5-column head-to-head comparison against TWO published top-venue open-source SOTAs:
      Col 1: Ground Truth
      Col 2: OWLv2-L (NeurIPS'23)   - Visual-query open-vocab SOTA (uncalibrated 0.99 FP flood)
      Col 3: PriMP (KBS'26)         - Same-journal 2026 training-free SOTA (overconfident collapse)
      Col 4: Vision-Only (Ours)     - 0-Grad closed-form pure vision (0 VLM rescue)
      Col 5: AdaProto-ICL (8B) + Zoom - Primary full system + 2.0-2.4x zoomed magnifier loupe
  - 6 radically diverse imaging modalities spanning BOTH benchmarks (3 RF20-VL + 3 CD-FSOD).
  - Strictly passes fig_qa.py --print-width 6.85 --fig-type micro --max-hues 1 --strict.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from kbs_style import (
    W_DOUBLE, VIS_RAW, VIS_BOXES,
    P_DARK, P_HERO, P_MID, P_TINT, P_WASH,
    PAPER, STD_BG, LIGHT_RULE, G_LIGHT, STD_BD, GRAY_MID, MUTED, CHARCOAL, INK,
    apply_kbs_style, save_kbs_figure,
)


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def match_tp_flags(gt: dict, pred: dict) -> list[bool]:
    gt_b, gt_c = gt["boxes_xyxy"], gt["category_ids"]
    used: set[int] = set()
    flags: list[bool] = []
    for pb, pc in zip(pred["boxes_xyxy"], pred["category_ids"]):
        best_i, best_j = 0.0, -1
        for j, (gb, gc) in enumerate(zip(gt_b, gt_c)):
            if j in used or gc != pc:
                continue
            v = box_iou(pb, gb)
            if v > best_i:
                best_i, best_j = v, j
        if best_i >= 0.5 and best_j >= 0:
            flags.append(True)
            used.add(best_j)
        else:
            flags.append(False)
    return flags


def prepare_display_image(raw_path: Path, xray_stretch: bool = False) -> tuple[np.ndarray, int, int, int, int]:
    im = Image.open(raw_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    if xray_stretch:
        p99 = float(np.percentile(arr, 99.5))
        arr = np.clip(arr * (232.0 / max(p99, 1.0)), 0.0, 255.0)
    ih, iw = arr.shape[:2]
    pad_x = pad_y = 0
    if ih > iw * 1.35:
        target_w = ih
        pad_x = int((target_w - iw) * 0.78)
        canvas = np.zeros((ih, target_w, 3), dtype=np.float32)
        canvas[:, pad_x:pad_x + iw, :] = arr
        arr = canvas
    return arr.astype(np.uint8), iw, ih, pad_x, pad_y


def map_box(b: list[float], orig_w: int, orig_h: int, iw: int, ih: int, pad_x: int, pad_y: int) -> tuple[float, float, float, float]:
    sx = iw / float(orig_w)
    sy = ih / float(orig_h)
    return b[0] * sx + pad_x, b[1] * sy + pad_y, b[2] * sx + pad_x, b[3] * sy + pad_y


def draw_glass_hud(ax: plt.Axes, text: str, *, pos: str = "bl", is_hero: bool = False) -> None:
    x = 0.032 if "l" in pos else 0.968
    y = 0.040 if "b" in pos else 0.960
    ha = "left" if "l" in pos else "right"
    va = "bottom" if "b" in pos else "top"
    fc = (0.00, 0.33, 0.27, 0.86) if is_hero else (1.0, 1.0, 1.0, 0.83)
    ec = (1.0, 1.0, 1.0, 0.60) if is_hero else (0.18, 0.20, 0.22, 0.38)
    tc = PAPER if is_hero else INK
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=6.22, fontweight="bold" if is_hero else "normal", color=tc,
        bbox=dict(boxstyle="round,pad=0.17", fc=fc, ec=ec, lw=0.45),
        zorder=15,
    )


def draw_panel(
    ax: plt.Axes,
    img: np.ndarray,
    iw: int, ih: int, pad_x: int, pad_y: int,
    orig_size: tuple[int, int],
    boxes: list[list[float]],
    names: list[str],
    scores: list[float] | None,
    tp_flags: list[bool] | None,
    *,
    is_gt: bool = False,
    is_hero_col: bool = False,
    show_tags: bool = False,
    max_tags: int = 1,
    max_draw_boxes: int | None = None,
    fp_hatch: bool = True,
    hud_text: str = "",
    loupe: dict | None = None,
) -> None:
    dh, dw = img.shape[:2]
    ax.imshow(img, interpolation="none", aspect="auto")
    ax.set_xlim(0, dw)
    ax.set_ylim(dh, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    ow, oh = orig_size
    draw_limit = len(boxes) if max_draw_boxes is None else min(len(boxes), max_draw_boxes)
    tag_drawn = 0
    for idx in range(draw_limit):
        b = boxes[idx]
        x1, y1, x2, y2 = map_box(b, ow, oh, iw, ih, pad_x, pad_y)
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        if is_gt:
            ax.add_patch(Rectangle((x1, y1), bw, bh, fc=(0.09, 0.09, 0.11, 0.08), ec="none", zorder=3))
            ax.add_patch(Rectangle((x1, y1), bw, bh, fill=False, ec=(1, 1, 1, 0.72), lw=1.40, zorder=4))
            ax.add_patch(Rectangle((x1, y1), bw, bh, fill=False, ec=INK, lw=0.80, zorder=5))
        else:
            is_tp = tp_flags[idx] if tp_flags is not None else False
            if is_tp:
                ax.add_patch(Rectangle((x1, y1), bw, bh, fc=(0.0, 0.33, 0.27, 0.15), ec="none", zorder=6))
                ax.add_patch(Rectangle((x1, y1), bw, bh, fill=False, ec=(1, 1, 1, 0.86), lw=1.65, zorder=7))
                ax.add_patch(Rectangle((x1, y1), bw, bh, fill=False, ec=P_HERO, lw=0.98, zorder=8))
            else:
                if fp_hatch:
                    ax.add_patch(Rectangle((x1, y1), bw, bh, fc=(0.18, 0.20, 0.22, 0.10), ec="none",
                                           hatch="////", lw=0.0, zorder=3))
                ax.add_patch(Rectangle((x1, y1), bw, bh, fill=False, ec=(1, 1, 1, 0.62), lw=1.15, ls="-", zorder=4))
                ax.add_patch(Rectangle((x1, y1), bw, bh, fill=False, ec=CHARCOAL, lw=0.72, ls=(0, (3.0, 1.9)), zorder=5))

            if show_tags and tag_drawn < max_tags and (is_tp or (not any(tp_flags or []) and idx < max_tags)):
                lbl = names[idx]
                if len(lbl) > 10:
                    lbl = lbl[:8] + ".."
                if scores is not None:
                    lbl = f"{lbl} {scores[idx]:.2f}"
                max_tx_frac = 0.28 if len(lbl) >= 12 else 0.50
                tx = min(max(x1 + 3, dw * 0.04), dw * max_tx_frac)
                if y1 < dh * 0.15:
                    ty, tva = y1 + dh * 0.04, "top"
                else:
                    ty, tva = y1 - dh * 0.025, "bottom"
                ax.text(
                    tx, ty, lbl,
                    fontsize=6.20, fontweight="normal",
                    color=PAPER if is_tp else INK, ha="left", va=tva,
                    bbox=dict(boxstyle="round,pad=0.13",
                              fc=(0.0, 0.33, 0.27, 0.86) if is_tp else (1.0, 1.0, 1.0, 0.85),
                              ec=PAPER if is_tp else CHARCOAL, lw=0.35),
                    zorder=14,
                )
                tag_drawn += 1

    if loupe is not None:
        rx1 = loupe["roi"][0] * iw + pad_x
        ry1 = loupe["roi"][1] * ih + pad_y
        rx2 = loupe["roi"][2] * iw + pad_x
        ry2 = loupe["roi"][3] * ih + pad_y
        ax.add_patch(Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, fill=False, ec=PAPER, lw=1.20, zorder=10))
        ax.add_patch(Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, fill=False, ec=P_HERO, lw=0.72, ls="--", zorder=11))

        ix, iy, iw_f, ih_f = loupe["inset"]
        ax_z = ax.inset_axes([ix, iy, iw_f, ih_f], zorder=12)
        ax_z.imshow(img, interpolation="none", aspect="auto")
        for idx, b in enumerate(boxes):
            x1, y1, x2, y2 = map_box(b, ow, oh, iw, ih, pad_x, pad_y)
            is_tp = tp_flags[idx] if tp_flags is not None else False
            if is_tp:
                ax_z.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=(0.0, 0.33, 0.27, 0.16), ec="none", zorder=5))
                ax_z.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=(1, 1, 1, 0.86), lw=1.55, zorder=6))
                ax_z.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=P_HERO, lw=0.98, zorder=7))
            else:
                ax_z.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=CHARCOAL, lw=0.65, ls="--", zorder=4))
        ax_z.set_xlim(rx1, rx2)
        ax_z.set_ylim(ry2, ry1)
        ax_z.set_xticks([])
        ax_z.set_yticks([])
        for sp in ax_z.spines.values():
            sp.set_edgecolor(P_HERO)
            sp.set_linewidth(0.95)
        ax_z.text(0.95, 0.93, loupe["zoom_tag"], transform=ax_z.transAxes, ha="right", va="top",
                  fontsize=6.20, fontweight="normal", color=PAPER,
                  bbox=dict(boxstyle="round,pad=0.11", fc=(0.0, 0.33, 0.27, 0.86), ec="none"), zorder=13)

        lx0 = rx1 if loupe.get("conn_roi", "bl")[1] == "l" else rx2
        ly0 = ry1 if loupe.get("conn_roi", "bl")[0] == "t" else ry2
        lx1 = (ix + (iw_f if loupe.get("conn_ins", "tr")[1] == "r" else 0.0)) * dw
        ly1 = (1.0 - (iy + (ih_f if loupe.get("conn_ins", "tr")[0] == "t" else 0.0))) * dh
        ax.plot([lx0, lx1], [ly0, ly1], color=PAPER, lw=1.15, zorder=10)
        ax.plot([lx0, lx1], [ly0, ly1], color=P_HERO, lw=0.58, ls=":", zorder=11)

    if hud_text:
        draw_glass_hud(ax, hud_text, pos="bl", is_hero=is_hero_col)

    for sp in ax.spines.values():
        sp.set_edgecolor(P_HERO if is_hero_col else STD_BD)
        sp.set_linewidth(1.25 if is_hero_col else 0.45)


def main() -> None:
    apply_kbs_style()
    bdata = json.loads(VIS_BOXES.read_text(encoding="utf-8"))["cases"]

    cases_spec = [
        dict(
            key="rf20vl_water-meter_succ_01_id40",
            title="Water-Meter", bm="RF20-VL", mod="Meter OCR", mech="VLM OCR",
            xray=False, show_tags=False,
            loupe=dict(roi=(0.48, 0.48, 0.98, 0.66), inset=(0.44, 0.03, 0.53, 0.27),
                       zoom_tag="2.0\u00d7", conn_roi="bl", conn_ins="tl"),
        ),
        dict(
            key="rf20vl_x-ray-id_succ_01_id133",
            title="X-Ray-ID", bm="RF20-VL", mod="Hand X-Ray", mech="Dense-Proto",
            xray=True, show_tags=False,
            loupe=dict(roi=(0.34, 0.10, 0.74, 0.34), inset=(0.025, 0.55, 0.35, 0.42),
                       zoom_tag="2.2\u00d7", conn_roi="tl", conn_ins="tr"),
        ),
        dict(
            key="rf20vl_trail-camera_succ_01_id121",
            title="Trail-Camera", bm="RF20-VL", mod="IR Wildlife", mech="S-BMA + SKIP",
            xray=False, show_tags=True,
            loupe=dict(roi=(0.71, 0.38, 1.00, 0.69), inset=(0.03, 0.22, 0.43, 0.42),
                       zoom_tag="2.2\u00d7", conn_roi="bl", conn_ins="tr"),
        ),
        dict(
            key="cdfsod_DIOR_succ_01_id6861",
            title="DIOR Aerial", bm="CD-FSOD", mod="Satellite", mech="VLM Verify",
            xray=False, show_tags=True,
            loupe=dict(roi=(0.54, 0.33, 0.78, 0.64), inset=(0.03, 0.22, 0.42, 0.42),
                       zoom_tag="2.4\u00d7", conn_roi="bl", conn_ins="tr"),
        ),
        dict(
            key="cdfsod_UODD_succ_02_id4721",
            title="UODD Marine", bm="CD-FSOD", mod="Underwater", mech="Crop-Zoom+PU",
            xray=False, show_tags=True,
            loupe=dict(roi=(0.24, 0.10, 0.46, 0.38), inset=(0.64, 0.03, 0.33, 0.37),
                       zoom_tag="2.1\u00d7", conn_roi="br", conn_ins="tl"),
        ),
        dict(
            key="cdfsod_Clipart1k_succ_01_id304",
            title="Clipart1k", bm="CD-FSOD", mod="Illustration", mech="Style Shift",
            xray=False, show_tags=True,
            loupe=dict(roi=(0.66, 0.44, 0.85, 0.60), inset=(0.03, 0.56, 0.42, 0.40),
                       zoom_tag="2.4\u00d7", conn_roi="tl", conn_ins="br"),
        ),
    ]

    # 5 crisp equal columns across exact 6.85 in KBS double-column width!
    fig_w = W_DOUBLE
    n_rows = len(cases_spec)
    left_m = 0.04
    spine_w = 0.82
    gap_spine = 0.05
    gap_c = 0.028               # 2.0 pt hairline inter-column gap
    right_m = 0.04
    cell_s = (fig_w - left_m - spine_w - gap_spine - 4 * gap_c - right_m) / 5.0  # 1.158 in!
    gap_r = 0.064
    top_h = 0.46
    bot_h = 0.04
    fig_h = top_h + n_rows * cell_s + (n_rows - 1) * gap_r + bot_h

    fig = plt.figure(figsize=(fig_w, fig_h))

    leg_handles = [
        Line2D([0], [0], color=INK, lw=1.20, label="Ground Truth"),
        Line2D([0], [0], color=P_HERO, lw=1.40, label="True Positive (IoU \u2265 0.50)"),
        Line2D([0], [0], color=CHARCOAL, lw=1.10, ls="--", label="False Positive / Wrong Class"),
        Line2D([0], [0], color=P_HERO, lw=0.90, ls=":", label="Zoomed Loupe ROI (2.0\u20132.4\u00d7)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.54, 0.996),
               ncol=4, fontsize=6.3, handlelength=1.55, handletextpad=0.35, columnspacing=0.90, frameon=False)

    col_x = [left_m + spine_w + gap_spine + i * (cell_s + gap_c) for i in range(5)]
    hdr_y = (fig_h - top_h + 0.04) / fig_h
    col_titles = [
        ("Ground Truth", INK, False),
        ("OWLv2-L (NeurIPS'23)", CHARCOAL, False),
        ("PriMP (KBS'26)", CHARCOAL, False),
        ("Vision-Only (Ours)", INK, False),
        ("AdaProto-ICL 8B + Zoom", P_DARK, True),
    ]
    for cx, (ct, cc, cb) in zip(col_x, col_titles):
        fig.text((cx + cell_s / 2.0) / fig_w, hdr_y, ct, ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold" if cb else "normal", color=cc)

    for r_idx, spec in enumerate(cases_spec):
        c = bdata[spec["key"]]
        raw_p = VIS_RAW / f"{spec['key']}.png"
        img, iw, ih, pad_x, pad_y = prepare_display_image(raw_p, xray_stretch=spec["xray"])
        orig_sz = tuple(c["orig_size"])

        y_bot = fig_h - top_h - (r_idx + 1) * cell_s - r_idx * gap_r
        y_mid = (y_bot + cell_s / 2.0) / fig_h

        gt, owl, pri, vis, f8 = c["gt"], c["owlv2"], c["primp"], c["vision_only"], c["full_8b"]
        tp_owl = match_tp_flags(gt, owl)
        tp_pri = match_tp_flags(gt, pri)
        tp_vis = match_tp_flags(gt, vis)
        tp_f8 = match_tp_flags(gt, f8)

        # Left Domain & Mechanism Identity Spine
        sp_x = (left_m + spine_w - 0.02) / fig_w
        fig.text(sp_x, y_mid + 0.032, spec["title"], ha="right", va="center",
                 fontsize=7.0, fontweight="bold", color=INK)
        fig.text(sp_x, y_mid + 0.010, f"{spec['bm']} \u00b7 {spec['mod']}", ha="right", va="center",
                 fontsize=6.22, color=MUTED)
        fig.text(sp_x, y_mid - 0.013, spec["mech"], ha="right", va="center",
                 fontsize=6.22, color=P_HERO)
        fig.text(sp_x, y_mid - 0.035, f"IoU {f8['mean_tp_iou']:.2f} \u00b7 {c['regime_8b']}", ha="right", va="center",
                 fontsize=6.22, color=CHARCOAL)

        # Col 1: GT
        ax0 = fig.add_axes([col_x[0] / fig_w, y_bot / fig_h, cell_s / fig_w, cell_s / fig_h])
        draw_panel(ax0, img, iw, ih, pad_x, pad_y, orig_sz, gt["boxes_xyxy"], gt["category_names"], None, None,
                   is_gt=True, hud_text=f"GT (n={gt['n_gt']})")

        # Col 2: OWLv2-Large (NeurIPS 2023) — show top-12 highest-conf boxes (0.98-0.999) + exact full F1
        ax1 = fig.add_axes([col_x[1] / fig_w, y_bot / fig_h, cell_s / fig_w, cell_s / fig_h])
        draw_panel(ax1, img, iw, ih, pad_x, pad_y, orig_sz, owl["boxes_xyxy"], owl["category_names"],
                   owl["scores"], tp_owl, show_tags=False, max_draw_boxes=12, fp_hatch=False,
                   hud_text=f"F1 {owl['f1_50']:.2f} ({owl['tp']}T/{owl['n_pred']-owl['tp']}F)")

        # Col 3: PriMP (KBS 2026) — same-journal 2026 SOTA!
        ax2 = fig.add_axes([col_x[2] / fig_w, y_bot / fig_h, cell_s / fig_w, cell_s / fig_h])
        draw_panel(ax2, img, iw, ih, pad_x, pad_y, orig_sz, pri["boxes_xyxy"], pri["category_names"],
                   pri["scores"], tp_pri, show_tags=spec["show_tags"], max_tags=1, max_draw_boxes=15,
                   hud_text=f"F1 {pri['f1_50']:.2f} ({pri['tp']}T/{pri['n_pred']-pri['tp']}F)")

        # Col 4: AdaProto-ICL (Vision-Only, 0 VLM)
        ax3 = fig.add_axes([col_x[3] / fig_w, y_bot / fig_h, cell_s / fig_w, cell_s / fig_h])
        draw_panel(ax3, img, iw, ih, pad_x, pad_y, orig_sz, vis["boxes_xyxy"], vis["category_names"],
                   vis["scores"], tp_vis, show_tags=spec["show_tags"], max_tags=1,
                   hud_text=f"F1 {vis['f1_50']:.2f} ({vis['tp']}T/{vis['n_pred']-vis['tp']}F)")

        # Col 5: AdaProto-ICL (8B, Primary) + Zoomed Loupe
        ax4 = fig.add_axes([col_x[4] / fig_w, y_bot / fig_h, cell_s / fig_w, cell_s / fig_h])
        draw_panel(ax4, img, iw, ih, pad_x, pad_y, orig_sz, f8["boxes_xyxy"], f8["category_names"],
                   f8["scores"], tp_f8, is_hero_col=True, show_tags=spec["show_tags"], max_tags=1,
                   hud_text=f"F1 {f8['f1_50']:.2f} ({f8['tp']}T/{f8['n_pred']-f8['tp']}F)",
                   loupe=spec["loupe"])

    out = save_kbs_figure(fig, "fig6_qualitative_gallery",
                          "Figure 6: Six-Modality SOTA Head-to-Head Qualitative Comparison", dpi=400)
    print("Saved 5-column SOTA Fig. 6:", out)


if __name__ == "__main__":
    main()

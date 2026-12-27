#!/usr/bin/env python3
"""Figure 7 (Sec. 5 Discussion): 3-Second Spotlight Failure Anatomy (Zero-Clutter Visual Explanation).

Double-column (6.85 x 4.65 in, exact 1:1 width), locked to S12 Cohere Pine + monochrome neutrals:
  - Completely redesigned for INSTANT 3-second reader comprehension:
      Each quadrant pairs [Left: Full Scene Context] | [Right: Spotlight Culprit Zoom]
      where ALL background boxes fade to subtle ghost alpha (0.16) and ONLY 1-2 real culprit
      GT vs. AdaProto-ICL 8B pairs are highlighted in crisp Pine/Dashed Charcoal with exact
      real class names, real IoU values, and plain-English root-cause callouts:
        (a) all-elements (id36) - Box OK (IoU 0.85), Wrong Class (Text box -> Button)
        (b) x-ray-id (id9)      - Class OK (PIP 0.95 / Wrist 0.89), Oversized Box (IoU 0.35-0.40)
        (c) dentalai (id56)     - Adjacent Teeth Merged & Swapped (Fillings -> Implant / Merged)
        (d) NEU-DET (id512)     - Class OK (pitted_surface), 2.2x Stretched Boundary (IoU 0.42)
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
    FS_PANEL, FS_TITLE,
    apply_kbs_style, save_kbs_figure,
)


def load_image(raw_path: Path, xray_stretch: bool = False) -> tuple[np.ndarray, int, int]:
    im = Image.open(raw_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    if xray_stretch:
        p99 = float(np.percentile(arr, 99.5))
        arr = np.clip(arr * (232.0 / max(p99, 1.0)), 0.0, 255.0)
    ih, iw = arr.shape[:2]
    return arr.astype(np.uint8), iw, ih


def scale_box(b: list[float], ow: int, oh: int, iw: int, ih: int) -> tuple[float, float, float, float]:
    return b[0] * iw / ow, b[1] * ih / oh, b[2] * iw / ow, b[3] * ih / oh


def draw_context_panel(ax: plt.Axes, img: np.ndarray, orig_sz: tuple[int, int],
                       gt_boxes: list[list[float]], roi: tuple[float, float, float, float],
                       hud: str) -> None:
    """Left panel: clean full scene with soft GT reference boxes + pine spotlight ROI box."""
    ih, iw = img.shape[:2]
    ow, oh = orig_sz
    ax.imshow(img, interpolation="none", aspect="auto")
    for b in gt_boxes:
        x1, y1, x2, y2 = scale_box(b, ow, oh, iw, ih)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=(0.0, 0.33, 0.27, 0.55), lw=0.65, zorder=3))

    rx1, ry1, rx2, ry2 = roi[0] * iw, roi[1] * ih, roi[2] * iw, roi[3] * ih
    ax.add_patch(Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, fill=False, ec=PAPER, lw=1.65, zorder=6))
    ax.add_patch(Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, fill=False, ec=P_HERO, lw=1.05, ls="--", zorder=7))

    ax.set_xlim(0, iw)
    ax.set_ylim(ih, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.035, 0.045, hud, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=6.15, color=INK,
            bbox=dict(boxstyle="round,pad=0.18", fc=(1, 1, 1, 0.85), ec=STD_BD, lw=0.45), zorder=10)
    for sp in ax.spines.values():
        sp.set_edgecolor(STD_BD)
        sp.set_linewidth(0.50)


def draw_spotlight_panel(
    ax: plt.Axes,
    img: np.ndarray,
    orig_sz: tuple[int, int],
    gt_boxes: list[list[float]],
    pred_boxes: list[list[float]],
    roi: tuple[float, float, float, float],
    focus_gt_ids: list[int],
    focus_pred_ids: list[int],
    callouts: list[dict],
    hud: str,
    arrows: list[dict] | None = None,
) -> None:
    """Right panel: zoomed spotlight fading clutter boxes to alpha=0.18 & highlighting 1-2 real culprits."""
    ih, iw = img.shape[:2]
    ow, oh = orig_sz
    ax.imshow(img, interpolation="none", aspect="auto")

    # 1) Ghosted background boxes (keep full honesty without creating visual spaghetti!)
    for gi, b in enumerate(gt_boxes):
        if gi in focus_gt_ids:
            continue
        x1, y1, x2, y2 = scale_box(b, ow, oh, iw, ih)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=(0.0, 0.33, 0.27, 0.22), lw=0.50, zorder=2))
    for pi, b in enumerate(pred_boxes):
        if pi in focus_pred_ids:
            continue
        x1, y1, x2, y2 = scale_box(b, ow, oh, iw, ih)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=(0.18, 0.20, 0.22, 0.16), lw=0.45, ls="--", zorder=2))

    # 2) Crisp spotlighted GT boxes (solid pine + subtle glow)
    for gi in focus_gt_ids:
        x1, y1, x2, y2 = scale_box(gt_boxes[gi], ow, oh, iw, ih)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fc=(0.0, 0.33, 0.27, 0.16), ec="none", zorder=4))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=(1, 1, 1, 0.88), lw=1.95, zorder=5))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=P_HERO, lw=1.25, zorder=6))

    # 3) Crisp spotlighted 8B culprit boxes (bold white-haloed dashed charcoal)
    for pi in focus_pred_ids:
        x1, y1, x2, y2 = scale_box(pred_boxes[pi], ow, oh, iw, ih)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=(1, 1, 1, 0.88), lw=1.80, zorder=7))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=CHARCOAL, lw=1.10, ls=(0, (3.6, 2.0)), zorder=8))

    # Optional crisp spatial shift / stretch arrows (in normalized image coords!)
    if arrows:
        for ar in arrows:
            x0, y0 = ar["xy0"][0] * iw, ar["xy0"][1] * ih
            x1, y1 = ar["xy1"][0] * iw, ar["xy1"][1] * ih
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                                        color=PAPER, lw=2.0), zorder=9)
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.26",
                                        color=P_DARK, lw=1.1), zorder=10)

    # Set zoomed viewport first so axes-fraction callouts land cleanly inside!
    ax.set_xlim(roi[0] * iw, roi[2] * iw)
    ax.set_ylim(roi[3] * ih, roi[1] * ih)
    ax.set_xticks([])
    ax.set_yticks([])

    # Direct plain-English glass callouts placed cleanly inside zoomed panel
    for co in callouts:
        is_gt_lbl = co.get("kind") == "gt"
        fc = (0.0, 0.33, 0.27, 0.88) if is_gt_lbl else (1.0, 1.0, 1.0, 0.90)
        ec = (1.0, 1.0, 1.0, 0.65) if is_gt_lbl else CHARCOAL
        tc = PAPER if is_gt_lbl else INK
        ax.text(
            co["x"], co["y"], co["text"], transform=ax.transAxes,
            ha=co.get("ha", "left"), va=co.get("va", "center"),
            fontsize=6.15, fontweight="normal", color=tc,
            bbox=dict(boxstyle="round,pad=0.16", fc=fc, ec=ec, lw=0.45),
            zorder=13,
        )

    ax.text(0.965, 0.045, hud, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.15, fontweight="bold", color=P_DARK,
            bbox=dict(boxstyle="round,pad=0.17", fc=(0.94, 0.97, 0.96, 0.92), ec=P_HERO, lw=0.50), zorder=14)

    for sp in ax.spines.values():
        sp.set_edgecolor(P_HERO)
        sp.set_linewidth(1.25)


def main() -> None:
    apply_kbs_style()
    bdata = json.loads(VIS_BOXES.read_text(encoding="utf-8"))["cases"]

    specs = [
        # (a) all-elements: Box OK (IoU 0.85), Wrong Class (Text box -> Button)!
        dict(
            letter="a", key="rf20vl_all-elements_hone_05_id36",
            title="all-elements \u00b7 Box OK, Wrong Class",
            xray=False,
            roi=(0.49, 0.56, 0.99, 0.97),
            focus_gt=[8], focus_pred=[5],
            hud_left="Full UI (F1 0.00)", hud_right="IoU 0.85 (Swap)",
            callouts=[
                dict(x=0.06, y=0.91, text="GT: Text box", kind="gt", ha="left", va="top"),
                dict(x=0.06, y=0.50, text="8B: Button (0.47)", kind="pred", ha="left", va="top"),
            ],
            arrows=None,
            summary="Localized tightly (IoU 0.85), but 'Text box' misread as 'Button'  |  Fix: OCR-coupled cue",
        ),
        # (b) x-ray-id: Class OK (PIP 0.95 & Wrist 0.89), Oversized Box under small hand scale!
        dict(
            letter="b", key="rf20vl_x-ray-id_hone_05_id9",
            title="x-ray-id \u00b7 Class OK, Oversized Box",
            xray=True,
            roi=(0.56, 0.24, 0.92, 0.70),
            focus_gt=[9, 0], focus_pred=[7, 10],
            hud_left="Full X-Ray (F1 0.00)", hud_right="IoU 0.35\u20130.38",
            callouts=[
                dict(x=0.04, y=0.92, text="GT: PIP vs 8B: PIP (0.95)", kind="gt", ha="left", va="top"),
                dict(x=0.04, y=0.22, text="GT: Wrist vs 8B: Wrist (0.89)", kind="pred", ha="left", va="bottom"),
            ],
            arrows=[
                dict(xy0=(0.755, 0.315), xy1=(0.785, 0.355)),
                dict(xy0=(0.755, 0.580), xy1=(0.640, 0.470)),
            ],
            summary="Correct joint class (0.89\u20130.95), but small hand scale oversizes boxes  |  Fix: Scale-equivariant RoI",
        ),
        # (c) dentalai: Adjacent occluded teeth merged + Filling/Implant confusion!
        dict(
            letter="c", key="rf20vl_dentalai_hone_05_id56",
            title="dentalai \u00b7 Occluded Teeth Merged",
            xray=False,
            roi=(0.20, 0.33, 0.50, 0.77),
            focus_gt=[10, 8, 7], focus_pred=[0, 13],
            hud_left="Dental X-Ray (F1 0.00)", hud_right="Merged & Swapped",
            callouts=[
                dict(x=0.96, y=0.93, text="2 GT Fillings merged (IoU 0.49)", kind="gt", ha="right", va="top"),
                dict(x=0.04, y=0.14, text="GT Filling \u2192 8B Implant", kind="pred", ha="left", va="bottom"),
            ],
            arrows=None,
            summary="Overlapping roots blur tooth borders & swap Filling/Implant  |  Fix: Multi-plane mask head",
        ),
        # (d) NEU-DET: Class OK (pitted_surface), boundary stretched 2.2x on faint steel grain!
        dict(
            letter="d", key="cdfsod_NEU-DET_hone_05_id512",
            title="NEU-DET \u00b7 Texture Over-Expansion",
            xray=False,
            roi=(0.00, 0.08, 0.72, 1.00),
            focus_gt=[0], focus_pred=[3],
            hud_left="Steel Surface (F1 0.00)", hud_right="2.2\u00d7 Wider (IoU 0.42)",
            callouts=[
                dict(x=0.05, y=0.92, text="GT: pitted_surface", kind="gt", ha="left", va="top"),
                dict(x=0.95, y=0.30, text="8B: pitted_surface (0.44)", kind="pred", ha="right", va="center"),
            ],
            arrows=[
                dict(xy0=(0.32, 0.54), xy1=(0.62, 0.54)),
            ],
            summary="Correct defect class, but faint steel grain stretches box 2.2\u00d7  |  Fix: High-freq texture gate",
        ),
    ]

    fig_w = W_DOUBLE
    fig_h = 4.86
    fig = plt.figure(figsize=(fig_w, fig_h))

    leg_handles = [
        Line2D([0], [0], color=P_HERO, lw=1.55, label="Spotlighted Ground Truth (Solid Pine)"),
        Line2D([0], [0], color=CHARCOAL, lw=1.30, ls="--", label="Spotlighted 8B Prediction (Dashed)"),
        Line2D([0], [0], color=GRAY_MID, lw=0.80, ls="--", alpha=0.55, label="Other Faded Boxes (Context)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.996),
               ncol=3, fontsize=6.3, handlelength=1.8, handletextpad=0.35, columnspacing=1.05, frameon=False)

    # Spacious 2-panel quadrant layout: [Left Full Context 1.56 in | Right Spotlight Zoom 1.56 in]
    pad_l = 0.06
    gap_qx = 0.21
    quad_w = (fig_w - 2 * pad_l - gap_qx) / 2.0  # 3.26 in per quadrant!
    gap_img = 0.06
    img_w = (quad_w - gap_img) / 2.0             # 1.60 in wide! (+51% wider than old 3-col!)
    img_h = 1.44

    top_m = 0.34
    hdr_h = 0.22
    cap_gap = 0.045
    cap_h = 0.35
    gap_qy = 0.22
    row_h = hdr_h + img_h + cap_gap + cap_h

    for idx, sp in enumerate(specs):
        rq, cq = idx // 2, idx % 2
        qx = pad_l + cq * (quad_w + gap_qx)
        q_top = fig_h - top_m - rq * (row_h + gap_qy)

        fig.text(qx / fig_w, (q_top - 0.14) / fig_h, f"({sp['letter']})",
                 fontsize=FS_PANEL, fontweight="bold", color=INK, ha="left", va="bottom")
        fig.text((qx + 0.23) / fig_w, (q_top - 0.135) / fig_h, sp["title"],
                 fontsize=FS_TITLE, color=INK, ha="left", va="bottom")

        c = bdata[sp["key"]]
        raw_p = VIS_RAW / f"{sp['key']}.png"
        img, iw, ih = load_image(raw_p, xray_stretch=sp["xray"])
        orig_sz = tuple(c["orig_size"])
        gt_b = c["gt"]["boxes_xyxy"]
        p8_b = c["full_8b"]["boxes_xyxy"]

        y_img = q_top - hdr_h - img_h
        ax_l = fig.add_axes([qx / fig_w, y_img / fig_h, img_w / fig_w, img_h / fig_h])
        draw_context_panel(ax_l, img, orig_sz, gt_b, sp["roi"], sp["hud_left"])

        ax_r = fig.add_axes([(qx + img_w + gap_img) / fig_w, y_img / fig_h, img_w / fig_w, img_h / fig_h])
        draw_spotlight_panel(
            ax_r, img, orig_sz, gt_b, p8_b, sp["roi"],
            sp["focus_gt"], sp["focus_pred"], sp["callouts"], sp["hud_right"], arrows=sp["arrows"],
        )

        # Clean 1-line diagnosis + mitigation banner directly beneath each quadrant
        y_cap = y_img - cap_gap - cap_h
        ax_c = fig.add_axes([qx / fig_w, y_cap / fig_h, quad_w / fig_w, cap_h / fig_h])
        ax_c.set_facecolor(STD_BG)
        for sp_ in ax_c.spines.values():
            sp_.set_edgecolor(LIGHT_RULE)
            sp_.set_linewidth(0.45)
        ax_c.set_xlim(0, 1)
        ax_c.set_ylim(0, 1)
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        # Clean 2-line card: Line 1 = plain-English diagnosis, Line 2 = concrete mitigation (0 overlap!)
        diag_part, fix_part = sp["summary"].split("  |  ")
        ax_c.text(0.025, 0.72, diag_part, ha="left", va="center", fontsize=6.1, color=INK)
        ax_c.text(0.025, 0.26, fix_part, ha="left", va="center", fontsize=6.1, fontweight="bold", color=P_DARK)

    out = save_kbs_figure(fig, "fig7_honest_failures",
                          "Figure 7: Spotlight Failure Anatomy and Root-Cause Diagnosis", dpi=400)
    print("Saved 3-second readable Fig. 7:", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Figure 1 (Sec. 1 Introduction): 2.5D Blender Matte-Clay + Transparent SVG + draw.io 4-Layer Teaser (v2).

Intuitive, self-explanatory visual storytelling of AdaProto-ICL's 4 core advantages:
  - Upper 2.5D Matte-Clay Stage (600 DPI Cycles Metal):
      Left:   Uncalibrated Collapse (DIOR raw FP boxes, F1=0.00) + K=10 Support Reference Deck
      Center: 3 Self-Explanatory Physical Instruments:
              (1) 3-Channel Support Reliability Equalizer (MP-DLDA + PU-LOO-Gate)
              (2) 3D Nested Box-Tightening Aperture with corner-snap arrows (S-BMA: AP75 +2.14)
              (3) 2-Way Selective Switch: 0-VLM Express Bypass (SKIP) vs Compact Single-GPU 8B Prism
      Right:  Unoccluded Dual Recovery: DIOR (F1 1.00) + Water-Meter (F1 0.61, +30.9 mAP)
  - Lower Translucent Mist (3 Floating Borderless Transparent SVGs, strictly <= 1 chromatic hue S12):
      Left:   3.3x-4.5x Calibration Error Reduction (PriMP ECE 0.129/0.175 -> Ours 0.039/0.039)
      Center: Fair-Backbone & Lightweight Dominance (Same 2-BB 1.87x/2.53x PriMP; 23x smaller Lite; 0-VLM > #1)
      Right:  Dual-Benchmark Zero-Gradient SOTA (38.79 RF20-VL +2.64 vs #1; 44.03 CD-FSOD +14.41 vs FT)
"""
from __future__ import annotations

import base64
import csv
import json
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pypdf

from kbs_style import (
    FIG_DIR, PAPER_DATA,
    P_DARK, P_HERO, P_MID, P_TINT, P_WASH,
    PAPER, STD_BG, LIGHT_RULE, G_LIGHT, STD_BD, GRAY_MID, MUTED, CHARCOAL, INK,
)

DRAWIO_BIN = "/Applications/draw.io.app/Contents/MacOS/draw.io"
COMP_DIR = FIG_DIR / "fig1_components"
CW, CH = 1370, 750


def apply_svg_mpl_style() -> None:
    """Pure Helvetica transparent SVG style (0 Type 3, 0 fallback fonts)."""
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial"],
        "svg.fonttype": "none",
        "font.size": 6.5,
        "axes.linewidth": 0.48,
        "axes.edgecolor": CHARCOAL,
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
    })


def apply_cosine_mist(raw_png: Path, out_png: Path, y_start: float = 0.44, y_full: float = 0.59, max_alpha: float = 0.87) -> None:
    im = Image.open(raw_png).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    H, W, _ = arr.shape
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)
    t = np.clip((ys - y_start) / max(1e-6, y_full - y_start), 0.0, 1.0)
    alpha = max_alpha * 0.5 * (1.0 - np.cos(np.pi * t))
    alpha = alpha[:, None, None]
    blended = arr * (1.0 - alpha) + 255.0 * alpha
    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8)).save(out_png, optimize=True)


def build_scene_overlay_svg(anchors: dict, out_svg: Path) -> None:
    """1:1 perspective-projected pure-vector boxes, S-BMA corner-snap arrows, and Y-fork routing arcs."""
    def xy(pt):
        return pt[0] * CW, pt[1] * CH

    def poly_str(pts):
        return " ".join(f"{x*CW:.2f},{y*CH:.2f}" for x, y in pts)

    rd_corners = anchors["slabs"]["right_dior_corners"]
    rd_right_x = max(rd_corners[1][0], rd_corners[2][0]) + 0.006

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}">',
        '<defs>',
        f'  <marker id="arr_pine" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{P_HERO}"/></marker>',
        f'  <marker id="arr_char" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{CHARCOAL}"/></marker>',
        f'  <marker id="arr_snap" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        f'    <path d="M 0 1.8 L 9 5 L 0 8.2 z" fill="{P_DARK}"/></marker>',
        '</defs>',
    ]

    # 1. Left DIOR Slab: 6 real false-alarm boxes (white halo + dashed charcoal)
    for quad in anchors["projected_boxes"]["left_dior_raw_fp"]:
        ps = poly_str(quad)
        parts.append(f'  <polygon points="{ps}" fill="none" stroke="#FFFFFF" stroke-width="3.0" stroke-opacity="0.84"/>')
        parts.append(f'  <polygon points="{ps}" fill="none" stroke="{CHARCOAL}" stroke-width="1.55" stroke-dasharray="6,4"/>')

    # 2. Right DIOR Slab: 1 real surgical TP bridge box (solid pine)
    for quad in anchors["projected_boxes"]["right_dior_8b_tp"]:
        ps = poly_str(quad)
        parts.append(f'  <polygon points="{ps}" fill="{P_HERO}" fill-opacity="0.16" stroke="#FFFFFF" stroke-width="3.8" stroke-opacity="0.90"/>')
        parts.append(f'  <polygon points="{ps}" fill="none" stroke="{P_HERO}" stroke-width="2.1"/>')

    # 3. Right Water-Meter Slab (fully exposed!): real 8B localized digit boxes
    for quad in anchors["projected_boxes"]["right_wm_8b_tp"]:
        if min(p[0] for p in quad) >= rd_right_x:
            ps = poly_str(quad)
            parts.append(f'  <polygon points="{ps}" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-opacity="0.82"/>')
            parts.append(f'  <polygon points="{ps}" fill="none" stroke="{P_HERO}" stroke-width="1.25"/>')

    # 4. S-BMA Aperture inward corner-snap arrows (visibly cinching outer charcoal frame -> inner pine frame!)
    kp = anchors["key_points"]
    for o_key, i_key in [("cal_outer_tr", "cal_inner_tr"), ("cal_outer_bl", "cal_inner_bl")]:
        ox, oy = xy(kp[o_key])
        ix, iy = xy(kp[i_key])
        # Trim slightly off frame edge for crisp optical precision
        sx, sy = ox + 0.14 * (ix - ox), oy + 0.14 * (iy - oy)
        ex, ey = ox + 0.84 * (ix - ox), oy + 0.84 * (iy - oy)
        parts.append(f'  <line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{P_DARK}" stroke-width="1.75" marker-end="url(#arr_snap)"/>')

    # 5. Main causal flow connectors: Left -> Equalizer -> Caliper -> Y-Fork (Bypass vs 8B Prism) -> Right
    def draw_arrow(p1, p2, col, dashed=False, sw=1.7, curve_dy=0.0):
        x1, y1 = xy(p1)
        x2, y2 = xy(p2)
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0 + curve_dy
        dash_attr = ' stroke-dasharray="5,3"' if dashed else ""
        mk = "arr_char" if col == CHARCOAL else "arr_pine"
        parts.append(
            f'  <path d="M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} marker-end="url(#{mk})"/>'
        )

    draw_arrow(kp["flow_in_to_eq"][0], kp["flow_in_to_eq"][1], CHARCOAL, dashed=True, sw=1.65, curve_dy=-6.0)
    draw_arrow(kp["flow_eq_to_cal"][0], kp["flow_eq_to_cal"][1], P_HERO, dashed=False, sw=1.75)
    # Lower Y-fork: ambiguous/OCR path dipping cleanly through compact 8B Prism
    draw_arrow(kp["flow_cal_to_judge"][0], kp["flow_cal_to_judge"][1], P_HERO, dashed=False, sw=1.75, curve_dy=6.0)
    draw_arrow(kp["flow_judge_to_out"][0], kp["flow_judge_to_out"][1], P_HERO, dashed=False, sw=1.85, curve_dy=4.0)

    # Upper Y-fork: 0-VLM Express Bypass Highway (VS-Guard SKIP, 26.5% pruned, 0 drop)
    s0, s1, s2 = [xy(p) for p in kp["skip_highway"]]
    parts.append(
        f'  <path d="M {s0[0]:.1f} {s0[1]:.1f} Q {s1[0]:.1f} {s1[1]-14:.1f} {s2[0]:.1f} {s2[1]:.1f}" '
        f'fill="none" stroke="{P_HERO}" stroke-width="1.65" stroke-dasharray="4,3" marker-end="url(#arr_pine)"/>'
    )

    parts.append("</svg>\n")
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def build_hud_left_calib(out_svg: Path, w_px: float, h_px: float) -> None:
    """Bottom-left transparent SVG: Why Baselines Collapse (PriMP ECE 0.129/0.175 -> Ours 0.039)."""
    apply_svg_mpl_style()
    cal_rows = list(csv.DictReader((PAPER_DATA / "table6_calibration_ece.csv").open(encoding="utf-8")))
    lu = {(r["benchmark"], r["method"]): r for r in cal_rows}

    rf_p = float(lu[("Roboflow-20VL (20 doms)", "PriMP (KBS 2026)")]["ECE"])
    rf_o = float(lu[("Roboflow-20VL (20 doms)", "AdaProto-ICL (Vision-Only, Calibrated)")]["ECE"])
    cd_p = float(lu[("CD-FSOD (6 doms)", "PriMP (KBS 2026)")]["ECE"])
    cd_o = float(lu[("CD-FSOD (6 doms)", "AdaProto-ICL (Vision-Only, Calibrated)")]["ECE"])
    rf_fp_p = float(lu[("Roboflow-20VL (20 doms)", "PriMP (KBS 2026)")]["FP_rate_at_0.5"]) * 100
    rf_fp_o = float(lu[("Roboflow-20VL (20 doms)", "AdaProto-ICL (Vision-Only, Calibrated)")]["FP_rate_at_0.5"]) * 100
    cd_fp_p = float(lu[("CD-FSOD (6 doms)", "PriMP (KBS 2026)")]["FP_rate_at_0.5"]) * 100
    cd_fp_o = float(lu[("CD-FSOD (6 doms)", "AdaProto-ICL (Vision-Only, Calibrated)")]["FP_rate_at_0.5"]) * 100

    fig = plt.figure(figsize=(w_px / 200.0, h_px / 200.0))
    ax = fig.add_axes([0.26, 0.25, 0.70, 0.56])
    ax.set_facecolor("none")

    for yi, vp, vo, fold in [(1.0, rf_p, rf_o, "3.3\u00d7 lower"), (0.0, cd_p, cd_o, "4.5\u00d7 lower")]:
        ax.annotate("", xy=(vo + 0.008, yi), xytext=(vp - 0.008, yi),
                    arrowprops=dict(arrowstyle="->", color=P_HERO, lw=1.30), zorder=3)
        ax.plot(vp, yi, marker="o", ms=5.0, mfc=PAPER, mec=CHARCOAL, mew=1.1, zorder=4)
        ax.plot(vo, yi, marker="o", ms=5.4, mfc=P_HERO, mec=PAPER, mew=0.45, zorder=5)
        ax.text(vp + 0.008, yi, f"{vp:.3f}", ha="left", va="center", fontsize=6.2, color=CHARCOAL)
        ax.text(vo - 0.008, yi, f"{vo:.3f}", ha="right", va="center", fontsize=6.2, fontweight="bold", color=P_DARK)
        ax.text((vp + vo) / 2, yi + 0.20, fold, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=P_DARK)

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["CD-FSOD", "RF20-VL"], fontsize=6.3, color=INK)
    ax.tick_params(axis="y", length=0, pad=4.0)
    ax.set_xlim(-0.018, 0.232)
    ax.set_xticks([0.0, 0.08, 0.16])
    ax.set_ylim(-0.55, 1.88)
    l_o, = ax.plot([], [], marker="o", ls="none", ms=4.8, mfc=P_HERO, mec=PAPER, mew=0.45, label="Ours")
    l_p, = ax.plot([], [], marker="o", ls="none", ms=4.6, mfc=PAPER, mec=CHARCOAL, mew=1.0, label="PriMP")
    ax.legend(handles=[l_o, l_p], loc="upper right", bbox_to_anchor=(1.02, 1.06),
              ncol=2, fontsize=6.2, handletextpad=0.15, columnspacing=0.60, frameon=False)
    ax.set_xlabel("Calibration Error ECE (lower is better)", fontsize=6.3, labelpad=2.4)
    ax.grid(True, axis="x", color=LIGHT_RULE, lw=0.35, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

    fig.text(0.54, 0.90, f"FP@0.5: {rf_fp_p:.1f}%/{cd_fp_p:.1f}% (PriMP) vs. {rf_fp_o:.1f}%/{cd_fp_o:.1f}%",
             ha="center", va="center", fontsize=6.2, color=MUTED)

    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)


def build_hud_center_fair_lite(out_svg: Path, w_px: float, h_px: float) -> None:
    """Bottom-center transparent SVG: Fair Same-Backbone & Lightweight 0-VLM Dominance (no Fig. 3 dup!)."""
    apply_svg_mpl_style()
    t1 = list(csv.DictReader((PAPER_DATA / "table1_rf20vl_main.csv").open(encoding="utf-8")))
    t2 = list(csv.DictReader((PAPER_DATA / "table2_cdfsod_main.csv").open(encoding="utf-8")))

    def gm(rows, sub):
        return float([r for r in rows if sub in r["method"]][0]["mAP"])

    labels = ["PriMP (2-BB)", "Ours (2-BB)", "Lite (300M)", "Vision-Only"]
    rf_v = [gm(t1, "PriMP"), gm(t1, "AdaProto-ICL (2-BB"), gm(t1, "AdaProto-ICL-Lite"), gm(t1, "AdaProto-ICL (Vision-Only")]
    cd_v = [gm(t2, "PriMP"), gm(t2, "AdaProto-ICL (2-BB"), gm(t2, "AdaProto-ICL-Lite"), gm(t2, "AdaProto-ICL (Vision-Only")]

    fig = plt.figure(figsize=(w_px / 200.0, h_px / 200.0))
    ax = fig.add_axes([0.30, 0.24, 0.66, 0.62])
    ax.set_facecolor("none")

    y = np.arange(len(labels))
    bh = 0.34
    # Grouped clean horizontal bars: top sub-bar = RF20-VL, bottom sub-bar = CD-FSOD
    rf_cols = [G_LIGHT, P_MID, P_MID, P_HERO]
    cd_cols = [CHARCOAL, P_HERO, P_HERO, P_DARK]
    for i in range(len(labels)):
        ec_rf = CHARCOAL if i == 0 else "none"
        ax.barh(y[i] + bh / 2, rf_v[i], height=bh * 0.90, color=rf_cols[i], edgecolor=ec_rf, lw=0.45 if i == 0 else 0.0, zorder=3)
        ax.barh(y[i] - bh / 2, cd_v[i], height=bh * 0.90, color=cd_cols[i], edgecolor="none", zorder=3)

    # Punchy fold & efficiency callouts on right of bars
    ax.text(cd_v[1] + 1.0, y[1] - bh / 2, "2.53\u00d7 PriMP", ha="left", va="center", fontsize=6.1, fontweight="bold", color=P_DARK)
    ax.text(rf_v[1] + 1.0, y[1] + bh / 2, "1.87\u00d7", ha="left", va="center", fontsize=6.1, color=P_HERO)
    ax.text(cd_v[2] + 1.0, y[2] - bh / 2, "43.6 (1.7 GB)", ha="left", va="center", fontsize=6.1, color=P_DARK)
    ax.text(cd_v[3] + 1.0, y[3] - bh / 2 - 0.06, "43.9 (0 VLM)", ha="left", va="center", fontsize=6.1, fontweight="bold", color=P_DARK)
    ax.text(rf_v[3] + 1.0, y[3] + bh / 2 + 0.06, "36.9 > #1", ha="left", va="center", fontsize=6.1, fontweight="bold", color=P_HERO)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.2, color=INK)
    ax.tick_params(axis="y", length=0, pad=3.5)
    ax.set_xlim(0, 68)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_ylim(-0.55, 4.48)
    h_rf = plt.Rectangle((0, 0), 1, 1, fc=P_MID, ec="none")
    h_cd = plt.Rectangle((0, 0), 1, 1, fc=P_DARK, ec="none")
    ax.legend([h_rf, h_cd], ["RF20-VL", "CD-FSOD"], loc="upper right", bbox_to_anchor=(1.00, 1.05),
              ncol=2, fontsize=6.2, handlelength=1.0, handletextpad=0.25, columnspacing=0.65, frameon=False)
    ax.set_xlabel("0-VLM mAP (RF20-VL / CD-FSOD)", fontsize=6.2, labelpad=2.4)
    ax.grid(True, axis="x", color=LIGHT_RULE, lw=0.35, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)


def build_hud_right_leap(out_svg: Path, w_px: float, h_px: float) -> None:
    """Bottom-right transparent SVG: Dual-Benchmark SOTA vs Fine-Tuned CD-ViTO & World #1 lababa."""
    apply_svg_mpl_style()
    t1 = list(csv.DictReader((PAPER_DATA / "table1_rf20vl_main.csv").open(encoding="utf-8")))
    t2 = list(csv.DictReader((PAPER_DATA / "table2_cdfsod_main.csv").open(encoding="utf-8")))

    def gm(rows, sub):
        return float([r for r in rows if sub in r["method"]][0]["mAP"])

    rf_vals = [gm(t1, "PriMP"), gm(t1, "AdaProto-ICL (2-BB"), gm(t1, "AdaProto-ICL (Vision-Only"), gm(t1, "AdaProto-ICL (8B")]
    cd_vals = [gm(t2, "PriMP"), gm(t2, "AdaProto-ICL (2-BB"), gm(t2, "AdaProto-ICL (Vision-Only"), gm(t2, "AdaProto-ICL (8B")]
    rf_ref = gm(t1, "lababa")
    cd_ref = gm(t2, "CD-ViTO")

    fig = plt.figure(figsize=(w_px / 200.0, h_px / 200.0))
    ax = fig.add_axes([0.20, 0.24, 0.76, 0.62])
    ax.set_facecolor("none")

    x = np.arange(4)
    ax.axhline(rf_ref, color=GRAY_MID, lw=0.65, ls=":", zorder=1)
    ax.text(-0.20, rf_ref + 2.2, "#1 (36.2)", fontsize=6.2, color=MUTED, ha="left", va="bottom")
    ax.axhline(cd_ref, color=CHARCOAL, lw=0.65, ls="--", zorder=1)
    ax.text(3.75, cd_ref - 1.9, f"CD-ViTO ({cd_ref:.1f})", fontsize=6.2, color=CHARCOAL, ha="right", va="top")

    l_cd, = ax.plot(x, cd_vals, color=P_DARK, lw=1.40, ls="-", marker="D", ms=4.3, mfc=P_DARK, mec=PAPER, mew=0.4, zorder=5, label="CD-FSOD")
    l_rf, = ax.plot(x, rf_vals, color=P_HERO, lw=1.20, ls="-.", marker="o", ms=4.2, mfc=PAPER, mec=P_HERO, mew=1.05, zorder=4, label="RF20-VL")
    ax.legend(handles=[l_cd, l_rf], loc="upper left", bbox_to_anchor=(-0.02, 1.04),
              ncol=2, fontsize=6.2, handlelength=1.4, handletextpad=0.25, columnspacing=0.65, frameon=False)

    ax.text(3.18, cd_vals[-1] + 2.6, f"{cd_vals[-1]:.2f} (+14.4)", fontsize=6.2, fontweight="bold", color=P_DARK, ha="left", va="center")
    ax.text(3.18, rf_vals[-1] - 1.2, f"{rf_vals[-1]:.2f} (+2.6)", fontsize=6.2, fontweight="bold", color=P_HERO, ha="left", va="center")

    ax.set_xlim(-0.25, 4.95)
    ax.set_ylim(8.0, 56.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["PriMP", "2-BB", "Vis-Only", "8B"], fontsize=6.2)
    ax.set_yticks([15, 30, 45])
    ax.set_ylabel("10-Shot mAP", fontsize=6.3, labelpad=2.2)
    ax.set_xlabel("0-Grad Scaling (1\u00d7 23 GB GPU)", fontsize=6.3, labelpad=2.2)
    ax.grid(True, axis="y", color=LIGHT_RULE, lw=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)


class Teaser4LayerDrawio:
    """Strict 4-layer draw.io XML assembler per teaser-25d-guide.md."""

    def __init__(self, cw: int, ch: int) -> None:
        self.cw, self.ch, self._id = cw, ch, 10
        self.layers = [
            "00_Backdrop_3D",
            "01_Scene_Vector_Overlays",
            "02_Translucent_HUD_SVGs",
            "03_Connectors_Callouts",
        ]
        self.layer_ids = {n: str(i) for i, n in enumerate(self.layers, start=2)}
        self.cells = [f'<mxCell id="{lid}" value="{escape(n)}" parent="0"/>' for n, lid in self.layer_ids.items()]

    def _nid(self) -> str:
        self._id += 1
        return str(self._id)

    def image_png(self, layer: str, x: float, y: float, w: float, h: float, png_path: Path) -> None:
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        st = f"shape=image;html=1;imageAspect=1;aspect=fixed;image=data:image/png,{b64};strokeColor=none;fillColor=none;"
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="" style="{st}" vertex="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )

    def image_svg(self, layer: str, x: float, y: float, w: float, h: float, svg_path: Path) -> None:
        b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
        st = f"shape=image;html=1;imageAspect=1;aspect=fixed;image=data:image/svg+xml,{b64};strokeColor=none;fillColor=none;"
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="" style="{st}" vertex="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )

    def mist_label(self, x: float, y: float, w: float, h: float, text: str, *, tc: str = INK,
                   fs: float = 18.0, bold: bool = False, align: str = "center",
                   bg_opacity: int = 0) -> None:
        fc_part = f"fillColor={PAPER};fillOpacity={bg_opacity};rounded=1;absoluteArcSize=1;arcSize=5;" if bg_opacity > 0 else "fillColor=none;"
        st = (f"text;html=1;strokeColor=none;{fc_part}whiteSpace=wrap;fontFamily=Helvetica;"
              f"fontSize={fs:.2f};fontColor={tc};fontStyle={1 if bold else 0};align={align};"
              f"verticalAlign=middle;spacing=2;lineHeight=1.15;")
        html_val = escape(text).replace("\n", "&lt;br&gt;")
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="{html_val}" style="{st}" vertex="1" parent="{self.layer_ids["03_Connectors_Callouts"]}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )

    def hairline(self, layer: str, pts: list[tuple[float, float]], *, ec: str = CHARCOAL,
                 sw: float = 1.35, dashed: bool = False, dash_pattern: str = "4 3",
                 arrow: bool = False) -> None:
        end_s = "endArrow=block;endFill=1;endSize=4.2;" if arrow else "endArrow=none;endFill=0;"
        dash_s = f"dashed=1;dashPattern={dash_pattern};" if dashed else ""
        st = f"edgeStyle=none;rounded=0;html=1;strokeColor={ec};strokeWidth={sw};{dash_s}{end_s}startArrow=none;"
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="" style="{st}" edge="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]:.1f}" y="{pts[0][1]:.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{pts[-1][0]:.1f}" y="{pts[-1][1]:.1f}" as="targetPoint"/></mxGeometry></mxCell>'
        )

    def to_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net">\n'
            '  <diagram id="adaproto_teaser" name="AdaProto-ICL 2.5D Teaser">\n'
            f'    <mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
            f'fold="1" page="1" pageScale="1" pageWidth="{self.cw}" pageHeight="{self.ch}" math="0" shadow="0">\n'
            '      <root>\n        <mxCell id="0"/>\n        <mxCell id="1" parent="0"/>\n'
            + "\n".join(f"        {c}" for c in self.cells)
            + "\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n"
        )


def main() -> None:
    raw_bg = COMP_DIR / "backdrop_raw.png"
    assert raw_bg.is_file(), f"Missing 600 DPI render: {raw_bg}"
    mist_bg = COMP_DIR / "backdrop_mist.png"
    apply_cosine_mist(raw_bg, mist_bg, y_start=0.45, y_full=0.60, max_alpha=0.87)

    anchors = json.loads((COMP_DIR / "scene_anchors.json").read_text(encoding="utf-8"))

    overlay_svg = COMP_DIR / "scene_overlay.svg"
    hud_l_svg = COMP_DIR / "hud_left_calib.svg"
    hud_c_svg = COMP_DIR / "hud_center_fair.svg"
    hud_r_svg = COMP_DIR / "hud_right_leap.svg"

    build_scene_overlay_svg(anchors, overlay_svg)
    build_hud_left_calib(hud_l_svg, 418, 266)
    build_hud_center_fair_lite(hud_c_svg, 430, 266)
    build_hud_right_leap(hud_r_svg, 438, 266)

    d = Teaser4LayerDrawio(CW, CH)

    # Layer 00: Full-bleed 600 DPI Blender mist backdrop
    d.image_png("00_Backdrop_3D", 0, 0, CW, CH, mist_bg)

    # Layer 01: 1:1 perspective-projected vector detection boxes, S-BMA snap arrows & Y-fork arcs
    d.image_svg("01_Scene_Vector_Overlays", 0, 0, CW, CH, overlay_svg)

    # Layer 02: 3 Translucent Floating Pure-Vector HUD SVGs + whisper-thin hairline dividers
    HUD_Y = 468.0
    d.image_svg("02_Translucent_HUD_SVGs", 16, HUD_Y, 418, 266, hud_l_svg)
    d.image_svg("02_Translucent_HUD_SVGs", 464, HUD_Y, 430, 266, hud_c_svg)
    d.image_svg("02_Translucent_HUD_SVGs", 918, HUD_Y, 438, 266, hud_r_svg)
    d.hairline("02_Translucent_HUD_SVGs", [(450, 474), (450, 728)], ec=STD_BD, sw=0.95)
    d.hairline("02_Translucent_HUD_SVGs", [(908, 474), (908, 728)], ec=STD_BD, sw=0.95)

    # Layer 03: Frameless Soft-Mist Callouts punching our 4 killer advantages in 3 seconds!
    d.mist_label(30, 12, 350, 26, "Uncalibrated Baseline Collapse", tc=CHARCOAL, fs=19.6, bold=True)
    d.mist_label(30, 38, 350, 22, "Raw / PriMP  \u00b7  FP@0.5 52.5%\u201375.9%", tc=MUTED, fs=17.4)

    d.mist_label(402, 12, 526, 26, "Zero-Gradient Self-Audit & Selective Routing", tc=P_DARK, fs=19.6, bold=True)
    d.mist_label(402, 38, 526, 22, "K=10 Support Only  \u00b7  0 Training  \u00b7  1\u00d7 GPU (23 GB)", tc=P_HERO, fs=17.4)

    d.mist_label(946, 12, 404, 26, "Calibrated Dual-Benchmark SOTA", tc=P_DARK, fs=19.6, bold=True)
    d.mist_label(946, 38, 404, 22, "38.79 RF20-VL (#1 +2.64)  \u00b7  44.03 CD-FSOD", tc=P_HERO, fs=17.4)

    # Intuitive scene-anchored labels directly explaining every 3D instrument!
    d.mist_label(282, 86, 152, 24, "K=10 Support", tc=P_DARK, fs=17.0, bg_opacity=78)
    d.mist_label(732, 108, 240, 24, "0-VLM Bypass (26.5% CD)", tc=P_HERO, fs=17.0, bg_opacity=78)

    # Bottom-of-plinth intuitive stage tags (1-to-1 aligned directly underneath each 3D sculpture!)
    d.mist_label(72, 354, 248, 24, "DIOR Raw Text: F1 0.00", tc=CHARCOAL, fs=17.2, bg_opacity=80)
    d.mist_label(408, 348, 174, 38, "1. Self-Audit Gate\n(Drop Noisy Branch)", tc=P_DARK, fs=16.8, bg_opacity=80)
    d.mist_label(590, 348, 178, 38, "2. Box Tightening\nS-BMA (AP75 +2.14)", tc=P_DARK, fs=16.8, bg_opacity=80)
    d.mist_label(776, 348, 144, 38, "3. Selective 8B\n(OCR / Ambig.)", tc=P_DARK, fs=16.8, bg_opacity=80)
    d.mist_label(942, 354, 412, 24, "DIOR: F1 1.00  \u00b7  Water-Meter: +30.9 mAP (F1 0.61)", tc=P_DARK, fs=16.8, bold=True, bg_opacity=82)

    # Frameless captions directly above the 3 floating bottom SVG proofs
    d.mist_label(20, 428, 412, 28, "3.3\u00d7\u20134.5\u00d7 Calibration Error Reduction", tc=INK, fs=18.0, bold=False)
    d.mist_label(468, 428, 424, 28, "Same-Backbone & 23\u00d7 Smaller Efficiency", tc=INK, fs=18.0, bold=False)
    d.mist_label(922, 428, 428, 28, "Beats #1 & Gradient Fine-Tuned CD-ViTO", tc=P_DARK, fs=18.0, bold=False)

    drawio_p = FIG_DIR / "fig1_teaser.drawio"
    pdf_p = FIG_DIR / "fig1_teaser.pdf"
    eps_p = FIG_DIR / "fig1_teaser.eps"
    png_p = FIG_DIR / "fig1_teaser.png"
    gray_p = FIG_DIR / "fig1_teaser_grayscale.png"

    drawio_p.write_text(d.to_xml(), encoding="utf-8")
    subprocess.run([DRAWIO_BIN, "-x", "-f", "pdf", "--crop", "-b", "0", "-o", str(pdf_p), str(drawio_p)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([DRAWIO_BIN, "-x", "-f", "png", "-s", "2.4", "-b", "0", "-o", str(png_p), str(drawio_p)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    rd, wr = pypdf.PdfReader(str(pdf_p)), pypdf.PdfWriter()
    for p in rd.pages:
        wr.add_page(p)
    wr.add_metadata({"/Title": "Figure 1: AdaProto-ICL 2.5D Teaser"})
    with pdf_p.open("wb") as f:
        wr.write(f)

    subprocess.run(["pdftops", "-eps", str(pdf_p), str(eps_p)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with Image.open(png_p) as im:
        im.convert("L").save(gray_p)

    # Clean old superseded component files
    (COMP_DIR / "backdrop_preview.png").unlink(missing_ok=True)
    (COMP_DIR / "hud_center_loo.svg").unlink(missing_ok=True)
    print("Assembled v2 FINAL 600 DPI 2.5D Teaser:", drawio_p, pdf_p, eps_p)


if __name__ == "__main__":
    main()

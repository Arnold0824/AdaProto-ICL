#!/usr/bin/env python3
"""Figure 2 (Sec. 3 Methodology): Redesigned Minimalist Transformer/Swin-Style Architecture (v2.1 Polish).

High-whitespace (>= 75% pure white) single-spine architecture with symmetric bilateral real-data
anchors, pixel-aligned Support-Only Closed-Form Fit rail, one-way Zero-Leakage Firewall, flat 2D
morphological primitives, unclipped 450 DPI PAV curve, 4-port Saturation Gate, and LaTeX vectors:
  - Canvas: 1370 x 536 px -> 6.85 x 2.68 in (174 x 68.1 mm) at 200 px/in (scale = 0.500)
  - Strictly locked single-hue S12 (Cohere Pine) + archival monochrome neutrals (hue_count <= 1)
  - 0 Type 3 fonts (100% embedded Helvetica + dvisvgm --no-fonts math paths)
  - Pure Pipeline design: zero duplicated benchmark tables/charts inside methodology architecture
  - Deliverables: fig2_architecture.drawio, .pdf, .eps, .png, _grayscale.png
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import pypdf

from kbs_style import (
    FIG_DIR, VIS_RAW, VIS_BOXES,
    P_DARK, P_HERO, P_MID, P_TINT, P_WASH,
    PAPER, STD_BG, G_LIGHT, STD_BD, GRAY_MID, MUTED, CHARCOAL, INK,
)

DRAWIO_BIN = "/Applications/draw.io.app/Contents/MacOS/draw.io"
CW, CH = 1370, 536
MATH_PX_PER_PT = 1.90


def apply_mini_mpl_style() -> None:
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial"],
        "font.size": 6.0,
        "axes.linewidth": 0.48,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "text.color": INK,
    })


def compile_latex_svg(expr: str, color_hex: str = INK, fontsize_pt: float = 8.9, sans: bool = False) -> tuple[str, float, float]:
    hx = color_hex if color_hex.startswith("#") else f"#{color_hex}"
    body = (r"\sffamily " + expr) if sans else expr
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tex = (
            r"\documentclass[border=0.35pt]{standalone}" "\n"
            r"\usepackage[T1]{fontenc}\usepackage[scaled=0.95]{helvet}\usepackage{amsmath,amssymb}" "\n"
            rf"\begin{{document}}\fontsize{{{fontsize_pt}}}{{{fontsize_pt*1.15}}}\selectfont {body}\end{{document}}" "\n"
        )
        (td_p / "m.tex").write_text(tex, encoding="utf-8")
        subprocess.run(["latex", "-interaction=nonstopmode", "m.tex"], cwd=td_p, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "m.dvi", "-o", "m.svg"], cwd=td_p, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        svg = (td_p / "m.svg").read_text(encoding="utf-8").replace("<g id='page1'>", f"<g id='page1' fill='{hx}'>")
    m = re.search(r"viewBox=['\"][-\d.]+ [-\d.]+ ([\d.]+) ([\d.]+)['\"]", svg)
    assert m, f"Missing viewBox for {expr}"
    return base64.b64encode(svg.encode("utf-8")).decode("ascii"), float(m.group(1)) * MATH_PX_PER_PT, float(m.group(2)) * MATH_PX_PER_PT


def render_photo_anchor(out_png: Path, raw_path: Path, w_px: float, h_px: float,
                        boxes: list[list[float]] | None = None, orig_size: tuple[int, int] | None = None,
                        box_color: str = P_HERO, dashed: bool = False, max_boxes: int = 6) -> None:
    im = Image.open(raw_path).convert("RGB")
    iw, ih = im.size
    fig = plt.figure(figsize=(w_px / 200.0, h_px / 200.0), dpi=450)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(im, interpolation="none", aspect="auto")
    if boxes and orig_size:
        sx = iw / float(orig_size[0])
        sy = ih / float(orig_size[1])
        for b in boxes[:max_boxes]:
            x1, y1, x2, y2 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=PAPER, lw=1.7, ls="-", alpha=0.85, zorder=4))
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=box_color, lw=1.05,
                                   ls="--" if dashed else "-", zorder=5))
    ax.set_xlim(0, iw)
    ax.set_ylim(ih, 0)
    ax.axis("off")
    fig.savefig(out_png, dpi=450, facecolor=PAPER)
    plt.close(fig)


def render_real_pav_mini(out_png: Path, w_px: float, h_px: float) -> None:
    """450 DPI crisp monotonic PAV step curve inside PU-LOO-Gate with ample margins (0 clipping)."""
    apply_mini_mpl_style()
    fig = plt.figure(figsize=(w_px / 200.0, h_px / 200.0), dpi=450)
    # Generous left=0.38, bottom=0.43 guarantees both 'Prob.' and 'Score s' are 100% unclipped
    ax = fig.add_axes([0.38, 0.43, 0.56, 0.51])
    xs = np.array([0.04, 0.22, 0.22, 0.44, 0.44, 0.66, 0.66, 0.84, 0.84, 0.98])
    ys = np.array([0.04, 0.04, 0.20, 0.20, 0.48, 0.48, 0.78, 0.78, 0.94, 0.94])
    ax.plot([0, 1], [0, 1], color=STD_BD, lw=0.55, ls=":", zorder=1)
    ax.fill_between(xs, 0, ys, color=P_TINT, alpha=0.62, zorder=2)
    ax.step(xs, ys, where="post", color=P_HERO, lw=1.35, zorder=4)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.06)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0", "1"], fontsize=5.0, color=MUTED)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"], fontsize=5.0, color=MUTED)
    ax.tick_params(length=1.4, pad=1.0, color=STD_BD)
    ax.set_xlabel("Score s", fontsize=5.2, color=MUTED, labelpad=0.8)
    ax.set_ylabel("Prob.", fontsize=5.2, color=P_DARK, labelpad=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    fig.savefig(out_png, dpi=450, facecolor=PAPER)
    plt.close(fig)


class ArchDrawioV2:
    def __init__(self, cw: int, ch: int) -> None:
        self.cw, self.ch, self._id = cw, ch, 10
        self.layers = [
            "00_Canvas_Rules",
            "01_Block_Frames",
            "02_Connections",
            "03_Cards_Operators",
            "04_Real_Images",
            "05_Typography",
        ]
        self.layer_ids = {n: str(i) for i, n in enumerate(self.layers, start=2)}
        self.cells = [f'<mxCell id="{lid}" value="{escape(n)}" parent="0"/>' for n, lid in self.layer_ids.items()]

    def _nid(self) -> str:
        self._id += 1
        return str(self._id)

    def rect(self, layer: str, x: float, y: float, w: float, h: float, *, fc: str = PAPER, ec: str = STD_BD,
             sw: float = 1.10, rounded: bool = True, arc_px: float = 7.0, dashed: bool = False,
             dash_pattern: str = "4 3", opacity: int | None = None) -> str:
        cid = self._nid()
        st = [f"rounded={1 if rounded else 0}", "whiteSpace=wrap", "html=1",
              f"fillColor={fc}", f"strokeColor={ec}", f"strokeWidth={sw}"]
        if rounded:
            st += ["absoluteArcSize=1", f"arcSize={arc_px:.1f}"]
        if dashed:
            st += ["dashed=1", f"dashPattern={dash_pattern}"]
        if opacity is not None:
            st += [f"fillOpacity={opacity}"]
        self.cells.append(
            f'<mxCell id="{cid}" value="" style="{";".join(st)};" vertex="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )
        return cid

    def diamond(self, layer: str, cx: float, cy: float, w: float, h: float, *, fc: str = P_TINT, ec: str = P_HERO,
                sw: float = 1.25) -> str:
        cid = self._nid()
        st = f"rhombus;whiteSpace=wrap;html=1;fillColor={fc};strokeColor={ec};strokeWidth={sw};"
        self.cells.append(
            f'<mxCell id="{cid}" value="" style="{st}" vertex="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry x="{cx - w/2:.1f}" y="{cy - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )
        return cid

    def circle_op(self, cx: float, cy: float, sym: str = "+", r: float = 11.0, *, fc: str = PAPER,
                  ec: str = CHARCOAL, layer: str = "03_Cards_Operators") -> str:
        cid = self._nid()
        st = (f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fc};strokeColor={ec};"
              f"strokeWidth=1.25;fontFamily=Helvetica;fontSize=19.50;fontColor={INK};fontStyle=0;"
              f"align=center;verticalAlign=middle;spacing=0;")
        self.cells.append(
            f'<mxCell id="{cid}" value="{escape(sym)}" style="{st}" vertex="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2*r:.1f}" height="{2*r:.1f}" as="geometry"/></mxCell>'
        )
        return cid

    def label(self, x: float, y: float, w: float, h: float, text: str, *, tc: str = INK,
              fs: float = 17.4, bold: bool = False, align: str = "center") -> str:
        cid = self._nid()
        html_v = escape(text).replace("\n", "&lt;br&gt;")
        st = (f"text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;fontFamily=Helvetica;"
              f"fontSize={fs:.2f};fontColor={tc};fontStyle={1 if bold else 0};align={align};"
              f"verticalAlign=middle;spacing=0;lineHeight=1.15;")
        self.cells.append(
            f'<mxCell id="{cid}" value="{html_v}" style="{st}" vertex="1" parent="{self.layer_ids["05_Typography"]}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )
        return cid

    def math_svg(self, cx: float, cy: float, expr: str, *, tc: str = INK, fontsize_pt: float = 8.4,
                 align: str = "center", sans: bool = False) -> None:
        b64, w, h = compile_latex_svg(expr, color_hex=tc, fontsize_pt=fontsize_pt, sans=sans)
        x = cx - w / 2.0 if align == "center" else (cx - w if align == "right" else cx)
        st = f"shape=image;html=1;imageAspect=1;aspect=fixed;image=data:image/svg+xml,{b64};strokeColor=none;fillColor=none;"
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="" style="{st}" vertex="1" parent="{self.layer_ids["05_Typography"]}">'
            f'<mxGeometry x="{x:.1f}" y="{cy - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )

    def image_png(self, x: float, y: float, w: float, h: float, png_path: Path) -> None:
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        st = f"shape=image;html=1;imageAspect=1;aspect=fixed;image=data:image/png,{b64};strokeColor=none;fillColor=none;"
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="" style="{st}" vertex="1" parent="{self.layer_ids["04_Real_Images"]}">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>'
        )

    def line(self, pts: list[tuple[float, float]], *, ec: str = CHARCOAL, sw: float = 1.40,
             dashed: bool = False, dash_pattern: str = "4 3", arrow: bool = True,
             end_size: float = 4.5, rounded: bool = True, layer: str = "02_Connections") -> None:
        end_s = f"endArrow=block;endFill=1;endSize={end_size};" if arrow else "endArrow=none;endFill=0;"
        dash_s = f"dashed=1;dashPattern={dash_pattern};" if dashed else ""
        st = f"edgeStyle=none;rounded={1 if rounded else 0};html=1;strokeColor={ec};strokeWidth={sw};{dash_s}{end_s}startArrow=none;"
        mid = "" if len(pts) <= 2 else '<Array as="points">' + "".join(
            f'<mxPoint x="{px:.1f}" y="{py:.1f}"/>' for px, py in pts[1:-1]
        ) + "</Array>"
        self.cells.append(
            f'<mxCell id="{self._nid()}" value="" style="{st}" edge="1" parent="{self.layer_ids[layer]}">'
            f'<mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]:.1f}" y="{pts[0][1]:.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{pts[-1][0]:.1f}" y="{pts[-1][1]:.1f}" as="targetPoint"/>{mid}</mxGeometry></mxCell>'
        )

    def to_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net">\n'
            '  <diagram id="adaproto_arch_v2" name="AdaProto-ICL Architecture v2">\n'
            f'    <mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
            f'fold="1" page="1" pageScale="1" pageWidth="{self.cw}" pageHeight="{self.ch}" math="0" shadow="0">\n'
            '      <root>\n        <mxCell id="0"/>\n        <mxCell id="1" parent="0"/>\n'
            + "\n".join(f"        {c}" for c in self.cells)
            + "\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n"
        )


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="fig2_v2p_"))
    sup_png = tmp_dir / "sup.png"
    qry_png = tmp_dir / "qry.png"
    out_png = tmp_dir / "out.png"
    pav_png = tmp_dir / "pav.png"

    bdata = json.loads(VIS_BOXES.read_text(encoding="utf-8"))["cases"]
    c_dior = bdata["cdfsod_DIOR_succ_01_id6861"]
    c_sup = bdata["cdfsod_ArTaxOr_succ_02_idc67d407fa0323e44f29df100e8339b94"]

    render_photo_anchor(sup_png, VIS_RAW / "cdfsod_ArTaxOr_succ_02_idc67d407fa0323e44f29df100e8339b94.png",
                        108, 72, boxes=c_sup["gt"]["boxes_xyxy"], orig_size=tuple(c_sup["orig_size"]), box_color=P_HERO)
    render_photo_anchor(qry_png, VIS_RAW / "cdfsod_DIOR_succ_01_id6861.png",
                        122, 122, boxes=c_dior["raw_text"]["boxes_xyxy"], orig_size=tuple(c_dior["orig_size"]),
                        box_color=CHARCOAL, dashed=True, max_boxes=5)
    render_photo_anchor(out_png, VIS_RAW / "cdfsod_DIOR_succ_01_id6861.png",
                        122, 122, boxes=c_dior["full_8b"]["boxes_xyxy"], orig_size=tuple(c_dior["orig_size"]),
                        box_color=P_HERO, dashed=False, max_boxes=3)
    render_real_pav_mini(pav_png, 124, 98)

    b = ArchDrawioV2(CW, CH)
    b.rect("00_Canvas_Rules", 0, 0, CW, CH, fc=PAPER, ec="none", sw=0, rounded=False)

    # Typography constants: 2 crisp main tiers (17.4 px = 6.26 pt body, 18.4 px = 6.62 pt titles)
    FS_BODY = 17.4
    FS_TITLE = 18.4

    # =========================================================================
    # TOP SLIM SUPPORT-ONLY CALIBRATION RAIL (y = 12..136) & ZERO-LEAKAGE FIREWALL
    # Every top chip aligns pixel-for-pixel with its downstream column center!
    # =========================================================================
    FW_Y = 148.0
    b.rect("01_Block_Frames", 16, 12, CW - 32, FW_Y - 22, fc=STD_BG, ec="none", sw=0, arc_px=10, opacity=60)
    b.line([(16, FW_Y), (CW - 16, FW_Y)], ec=CHARCOAL, sw=1.45, dashed=True, dash_pattern="6 4", arrow=False)
    b.rect("03_Cards_Operators", 434, FW_Y - 13, 490, 26, fc=PAPER, ec=CHARCOAL, sw=1.0, arc_px=13)
    b.label(440, FW_Y - 13, 478, 26, "Zero-Leakage Firewall  \u00b7  One-Way Support Fit (0-Grad)",
            tc=INK, fs=FS_BODY, bold=True)

    # Support-Only mini photo anchor at top-left (x=16..160, exact mirror of Unseen Query)
    b.rect("01_Block_Frames", 16, 22, 144, 108, fc=PAPER, ec=P_MID, sw=1.05, arc_px=7)
    b.label(20, 25, 136, 22, "K-Shot Support", tc=P_DARK, fs=FS_BODY)
    b.image_png(34, 50, 108, 72, sup_png)

    b.label(194, 18, 660, 22, "SUPPORT-ONLY CLOSED-FORM FIT (Fit Once, 0-Grad)",
            tc=P_DARK, fs=FS_BODY, bold=True, align="left")

    SUP_H = 54.0
    SUP_Y = 48.0
    # Aligned centers: 281 (Multi-Source), 488 (MP-DLDA), 654 (PU-LOO-Gate), 844 (S-BMA), 1050 (Audit -> Sat.?)
    sup_chips = [
        (194, 174, "Area + LOO Trigger", "Rescue flags", PAPER, STD_BD, INK),
        (416, 144, "Mask + LW Fit", None, P_WASH, P_MID, P_DARK),
        (582, 144, "PU-LOO + PAV", None, P_WASH, P_MID, P_DARK),
        (774, 140, "OOF Margin", None, PAPER, STD_BD, INK),
        (950, 200, "VLM Support Audit", None, PAPER, CHARCOAL, INK),
    ]
    b.line([(160, SUP_Y + SUP_H / 2), (194, SUP_Y + SUP_H / 2)], ec=P_HERO, sw=1.35)
    for idx_s, (sx, sw, stitle, ssub, sfc, sec, stc) in enumerate(sup_chips):
        b.rect("03_Cards_Operators", sx, SUP_Y, sw, SUP_H, fc=sfc, ec=sec, sw=1.1, arc_px=7)
        b.label(sx + 5, SUP_Y + 5, sw - 10, 22, stitle, tc=stc, fs=FS_BODY)
        if ssub:
            b.label(sx + 5, SUP_Y + 28, sw - 10, 20, ssub, tc=MUTED, fs=FS_BODY)
        if idx_s < len(sup_chips) - 1:
            nx = sup_chips[idx_s + 1][0]
            b.line([(sx + sw, SUP_Y + SUP_H / 2), (nx, SUP_Y + SUP_H / 2)], ec=P_HERO, sw=1.25)

    b.math_svg(488, SUP_Y + 40, r"$\{\boldsymbol{\mu}_c\},\,\boldsymbol{\Sigma}_{\mathrm{lw}}^{-1}$", tc=P_DARK, fontsize_pt=7.9)
    b.math_svg(654, SUP_Y + 40, r"$w_b,\ g_b(\cdot)$", tc=P_DARK, fontsize_pt=8.1)
    b.math_svg(844, SUP_Y + 40, r"$\Delta_b$", tc=INK, fontsize_pt=8.2)
    b.math_svg(1050, SUP_Y + 40, r"$\max\mathrm{LOO} \ge \tau_{\mathrm{vs}}$?", tc=P_DARK, fontsize_pt=8.0)

    # =========================================================================
    # MAIN UNIFIED FROZEN 0-GRADIENT QUERY SPINE (y = 198..516, symmetric anchors)
    # =========================================================================
    # Header terminates at x=258, cleanly clearing x=281 downward dashed arrow
    b.label(16, FW_Y + 14, 242, 22, "FROZEN QUERY (0-Grad)", tc=CHARCOAL, fs=FS_BODY, bold=True, align="left")
    SPINE_Y = 348.0

    # --- COL 0: Far-Left Bilateral Input Anchor (x=16..160, y=198..516) ---
    b.rect("01_Block_Frames", 16, 198, 144, 318, fc=PAPER, ec=STD_BD, sw=1.1, arc_px=8)
    b.label(20, 208, 136, 22, "Unseen Query", tc=INK, fs=FS_TITLE, bold=True)
    b.image_png(27, 240, 122, 122, qry_png)
    b.label(20, 374, 136, 22, "Raw: F1 0.00", tc=CHARCOAL, fs=FS_BODY)
    b.rect("03_Cards_Operators", 26, 408, 124, 92, fc=STD_BG, ec=STD_BD, sw=0.85, arc_px=6)
    b.label(30, 416, 116, 44, "Uncalibrated\nproposals", tc=MUTED, fs=FS_BODY)
    b.math_svg(88, 478, r"$\{(b_i, s_i)\}$", tc=CHARCOAL, fontsize_pt=8.0)
    b.line([(160, SPINE_Y), (194, SPINE_Y)], ec=CHARCOAL, sw=1.45)

    # --- STAGE 1: Multi-Source Proposals + Support-Triggered Rescue (x=194..368) ---
    S1X, S1Y, S1W, S1H = 194.0, 198.0, 174.0, 318.0
    b.rect("01_Block_Frames", S1X, S1Y, S1W, S1H, fc=PAPER, ec=STD_BD, sw=1.15, arc_px=9)
    b.label(S1X + 6, S1Y + 10, S1W - 12, 24, "Multi-Source", tc=INK, fs=FS_TITLE, bold=True)
    b.label(S1X + 6, S1Y + 36, S1W - 12, 20, "9\u201317 Streams", tc=MUTED, fs=FS_BODY)

    # 2D Primitive A: Tapered Multi-Scale Feature Pyramid Slabs
    b.rect("03_Cards_Operators", S1X + 14, S1Y + 66, S1W - 28, 76, fc=STD_BG, ec=STD_BD, sw=0.95, arc_px=6)
    b.label(S1X + 18, S1Y + 70, S1W - 36, 20, "Text + SAM3", tc=INK, fs=FS_BODY)
    for si, sh_ in enumerate([38, 30, 22, 16]):
        sx_ = S1X + 34 + si * 28
        sy_ = S1Y + 114 - sh_ / 2.0
        fc_ = [G_LIGHT, GRAY_MID, P_MID, P_HERO][si]
        b.rect("03_Cards_Operators", sx_, sy_, 16, sh_, fc=fc_, ec=PAPER, sw=0.6, arc_px=2)

    # 2D Primitive B: Conditional Support-Triggered Rescue
    b.rect("03_Cards_Operators", S1X + 12, S1Y + 160, S1W - 24, 106, fc=P_WASH, ec=P_MID, sw=1.05, dashed=True, arc_px=6)
    b.label(S1X + 14, S1Y + 165, S1W - 28, 20, "Triggered Rescue", tc=P_DARK, fs=FS_BODY)
    for rr in range(2):
        for cc in range(2):
            b.rect("03_Cards_Operators", S1X + 24 + cc * 20, S1Y + 195 + rr * 18, 17, 15,
                   fc=P_TINT, ec=P_HERO, sw=0.75, arc_px=2)
    b.label(S1X + 18, S1Y + 236, 52, 22, "SAHI", tc=P_DARK, fs=FS_BODY)
    b.rect("03_Cards_Operators", S1X + 102, S1Y + 195, 46, 34, fc=PAPER, ec=P_MID, sw=0.9, arc_px=2)
    b.rect("03_Cards_Operators", S1X + 113, S1Y + 203, 24, 18, fc=P_TINT, ec=P_HERO, sw=1.1, arc_px=2)
    b.label(S1X + 86, S1Y + 236, 78, 22, "Zoom/896", tc=P_DARK, fs=FS_BODY)

    b.circle_op(S1X + S1W / 2, S1Y + 292, "+", r=11.0, fc=PAPER, ec=P_HERO)
    b.line([(S1X + S1W / 2, S1Y + 266), (S1X + S1W / 2, S1Y + 281)], ec=P_HERO, sw=1.25, end_size=3.8)
    b.line([(281, SUP_Y + SUP_H), (281, S1Y)], ec=P_HERO, sw=1.40, dashed=True)
    b.line([(S1X + S1W, SPINE_Y), (402, SPINE_Y)], ec=CHARCOAL, sw=1.45)

    # --- STAGE 2: MP-DLDA + PU-LOO-Gate Unified Closed-Form Visual Core (x=402..740) ---
    S2X, S2Y, S2W, S2H = 402.0, 198.0, 338.0, 318.0
    b.rect("01_Block_Frames", S2X, S2Y, S2W, S2H, fc=P_WASH, ec=P_HERO, sw=1.25, arc_px=10)
    b.label(S2X + 10, S2Y + 10, S2W - 20, 24, "Closed-Form Visual Core", tc=P_DARK, fs=FS_TITLE, bold=True)

    # Inner Card 2A: MP-DLDA (x=416..560, center 488)
    M1X, M1Y, M1W, M1H = 416.0, S2Y + 46, 144.0, 256.0
    b.rect("03_Cards_Operators", M1X, M1Y, M1W, M1H, fc=PAPER, ec=P_MID, sw=1.05, arc_px=7)
    b.label(M1X + 6, M1Y + 10, M1W - 12, 22, "MP-DLDA", tc=P_DARK, fs=FS_TITLE, bold=True)
    b.label(M1X + 6, M1Y + 35, M1W - 12, 20, "DINOv3 Bank", tc=MUTED, fs=FS_BODY)
    gx0, gy0 = M1X + 34, M1Y + 68
    fg_cells = {(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 2)}
    for r_ in range(5):
        for c_ in range(5):
            is_fg = (r_, c_) in fg_cells
            b.rect("03_Cards_Operators", gx0 + c_ * 15, gy0 + r_ * 15, 13, 13,
                   fc=P_HERO if is_fg else STD_BG, ec=PAPER, sw=0.5, arc_px=2)
    # Single clean line (zero wrapping!) with generous gap before formula box
    b.label(M1X + 6, M1Y + 154, M1W - 12, 22, "FG mask + LW", tc=MUTED, fs=FS_BODY)
    b.rect("03_Cards_Operators", M1X + 8, M1Y + 190, M1W - 16, 44, fc=P_TINT, ec=P_MID, sw=0.9, arc_px=5)
    b.math_svg(M1X + M1W / 2, M1Y + 212, r"$s_b = \mathbf{z}^\top \boldsymbol{\Sigma}_{\mathrm{lw}}^{-1}\boldsymbol{\mu}_c$",
               tc=P_DARK, fontsize_pt=8.0)

    # Inner Card 2B: PU-LOO-Gate (x=582..726, center 654)
    M2X, M2Y, M2W, M2H = 582.0, S2Y + 46, 144.0, 256.0
    b.rect("03_Cards_Operators", M2X, M2Y, M2W, M2H, fc=PAPER, ec=P_MID, sw=1.05, arc_px=7)
    b.label(M2X + 6, M2Y + 10, M2W - 12, 22, "PU-LOO-Gate", tc=P_DARK, fs=FS_TITLE, bold=True)
    b.label(M2X + 6, M2Y + 35, M2W - 12, 20, "0-Grad PAV", tc=MUTED, fs=FS_BODY)
    b.image_png(M2X + 10, M2Y + 56, 124, 98, pav_png)
    b.label(M2X + 6, M2Y + 158, M2W - 12, 22, "Branch weight", tc=MUTED, fs=FS_BODY)
    b.rect("03_Cards_Operators", M2X + 8, M2Y + 190, M2W - 16, 44, fc=P_TINT, ec=P_MID, sw=0.9, arc_px=5)
    b.math_svg(M2X + M2W / 2, M2Y + 212, r"$p_b = g_b(s_b),\ w_b$", tc=P_DARK, fontsize_pt=8.1)

    b.line([(M1X + M1W, M1Y + M1H / 2), (M2X, M1Y + M1H / 2)], ec=P_HERO, sw=1.40, layer="05_Typography")

    # Pixel-aligned firewall arrows terminating cleanly on top border S2Y=198 (0 title crossing!)
    b.line([(488, SUP_Y + SUP_H), (488, S2Y)], ec=P_HERO, sw=1.40, dashed=True)
    b.line([(654, SUP_Y + SUP_H), (654, S2Y)], ec=P_HERO, sw=1.40, dashed=True)
    b.line([(S2X + S2W, SPINE_Y), (774, SPINE_Y)], ec=CHARCOAL, sw=1.45)

    # --- STAGE 3: S-BMA + WBF (x=774..914, center 844) ---
    S3X, S3Y, S3W, S3H = 774.0, 218.0, 140.0, 270.0
    b.rect("03_Cards_Operators", S3X, S3Y, S3W, S3H, fc=PAPER, ec=P_MID, sw=1.15, arc_px=8)
    b.label(S3X + 6, S3Y + 12, S3W - 12, 22, "S-BMA + WBF", tc=P_DARK, fs=FS_TITLE, bold=True)
    bx0, by0 = S3X + 24, S3Y + 48
    b.rect("03_Cards_Operators", bx0, by0, 92, 68, fc=STD_BG, ec=CHARCOAL, sw=1.25, dashed=True, arc_px=3)
    b.rect("03_Cards_Operators", bx0 + 16, by0 + 13, 60, 42, fc=P_TINT, ec=P_HERO, sw=1.55, arc_px=3)
    b.label(bx0 + 16, by0 + 13, 60, 42, "AP75+", tc=P_DARK, fs=FS_BODY)
    b.line([(bx0 + 3, by0 + 3), (bx0 + 15, by0 + 12)], ec=P_DARK, sw=1.2, end_size=3.5, layer="05_Typography")
    b.line([(bx0 + 89, by0 + 65), (bx0 + 77, by0 + 56)], ec=P_DARK, sw=1.2, end_size=3.5, layer="05_Typography")

    b.label(S3X + 6, S3Y + 128, S3W - 12, 22, "Box Fusion", tc=MUTED, fs=FS_BODY)
    b.circle_op(S3X + S3W / 2, S3Y + 174, "+", r=11.0, fc=P_WASH, ec=P_HERO, layer="05_Typography")
    b.label(S3X + 6, S3Y + 198, S3W - 12, 22, "Vision-Only", tc=P_DARK, fs=FS_BODY)
    b.math_svg(S3X + S3W / 2, S3Y + 236, r"$\{(b_i', p_i)\}$", tc=P_DARK, fontsize_pt=8.2)
    b.line([(844, SUP_Y + SUP_H), (844, S3Y)], ec=P_HERO, sw=1.40, dashed=True)

    # --- STAGE 4: 4-Port Saturation Gate (0 shared vertices!) + Upper SKIP + Lower VS-U-Judge ---
    GX, GY = 974.0, SPINE_Y
    b.line([(S3X + S3W, SPINE_Y), (GX - 34, SPINE_Y)], ec=CHARCOAL, sw=1.45)

    b.diamond("03_Cards_Operators", GX, GY, 68, 60, fc=P_TINT, ec=P_HERO, sw=1.30)
    b.label(GX - 26, GY - 15, 52, 30, "Sat.?", tc=P_DARK, fs=FS_BODY, bold=True)

    # Port Top (974, 318): Dedicated one-way dashed Support Audit input
    b.line([(1050, SUP_Y + SUP_H), (1050, 178), (GX, 178), (GX, GY - 30)], ec=CHARCOAL, sw=1.35, dashed=True)

    # Port Right (1008, 348): Dedicated upper SKIP (0 VLM) bypass highway -> top of merge '+'
    MERGE_X, MERGE_Y = 1182.0, SPINE_Y
    b.line([(GX + 34, GY), (1016, GY), (1016, 244), (MERGE_X, 244), (MERGE_X, MERGE_Y - 12)],
           ec=P_HERO, sw=1.45, dashed=True, dash_pattern="5 3")
    b.rect("03_Cards_Operators", 1024, 230, 136, 28, fc=PAPER, ec=P_MID, sw=1.0, arc_px=6)
    b.label(1028, 230, 128, 28, "SKIP (0 VLM)", tc=P_DARK, fs=FS_BODY)

    # Port Bottom (974, 378): Dedicated lower path -> VS-U-Judge (8B, K=16) -> bottom of merge '+'
    V_X, V_Y, V_W, V_H = 1024.0, 362.0, 136.0, 154.0
    b.line([(GX, GY + 30), (GX, 439), (V_X, 439)], ec=CHARCOAL, sw=1.45)
    b.rect("03_Cards_Operators", V_X, V_Y, V_W, V_H, fc=PAPER, ec=CHARCOAL, sw=1.20, arc_px=8)
    b.label(V_X + 4, V_Y + 8, V_W - 8, 22, "VS-U-Judge", tc=INK, fs=FS_TITLE, bold=True)
    b.label(V_X + 4, V_Y + 30, V_W - 8, 20, "8B (K=16)", tc=MUTED, fs=FS_BODY)
    for ri, (rtag, rfc, rec) in enumerate([
        ("CALIB_EX", P_WASH, P_MID),
        ("CALIB_CLS", P_TINT, P_HERO),
        ("OVERRIDE", P_TINT, P_DARK),
    ]):
        ry = V_Y + 56 + ri * 31
        b.rect("03_Cards_Operators", V_X + 9, ry, V_W - 18, 25, fc=rfc, ec=rec, sw=0.95, arc_px=4)
        b.label(V_X + 11, ry, V_W - 22, 25, rtag, tc=P_DARK, fs=FS_BODY)

    b.line([(V_X + V_W, 439), (MERGE_X, 439), (MERGE_X, MERGE_Y + 12)], ec=CHARCOAL, sw=1.45)
    b.circle_op(MERGE_X, MERGE_Y, "+", r=11.0, fc=PAPER, ec=CHARCOAL)

    # --- COL 5: Far-Right Bilateral Output Anchor (x=1210..1354, exact mirror of Col 0!) ---
    OUT_X = 1210.0
    b.line([(MERGE_X + 11, SPINE_Y), (OUT_X, SPINE_Y)], ec=P_HERO, sw=1.55)
    b.rect("01_Block_Frames", OUT_X, 198, 144, 318, fc=PAPER, ec=P_HERO, sw=1.25, arc_px=8)
    b.label(OUT_X + 4, 208, 136, 22, "Calibrated Out", tc=P_DARK, fs=FS_TITLE, bold=True)
    b.image_png(OUT_X + 11, 240, 122, 122, out_png)
    b.label(OUT_X + 4, 374, 136, 22, "DIOR: F1 1.00", tc=P_DARK, fs=FS_BODY)
    b.rect("03_Cards_Operators", OUT_X + 10, 408, 124, 92, fc=P_WASH, ec=P_MID, sw=0.95, arc_px=6)
    b.label(OUT_X + 14, 416, 116, 44, "Calibrated\ndetections", tc=P_DARK, fs=FS_BODY)
    b.math_svg(OUT_X + 72, 478, r"$\{(b_i^*, c_i, p_i)\}$", tc=P_DARK, fontsize_pt=8.0)

    drawio_p = FIG_DIR / "fig2_architecture.drawio"
    pdf_p = FIG_DIR / "fig2_architecture.pdf"
    eps_p = FIG_DIR / "fig2_architecture.eps"
    png_p = FIG_DIR / "fig2_architecture.png"
    gray_p = FIG_DIR / "fig2_architecture_grayscale.png"

    drawio_p.write_text(b.to_xml(), encoding="utf-8")
    subprocess.run([DRAWIO_BIN, "-x", "-f", "pdf", "--crop", "-b", "0", "-o", str(pdf_p), str(drawio_p)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([DRAWIO_BIN, "-x", "-f", "png", "-s", "2.4", "-b", "0", "-o", str(png_p), str(drawio_p)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    rd, wr = pypdf.PdfReader(str(pdf_p)), pypdf.PdfWriter()
    for p in rd.pages:
        wr.add_page(p)
    wr.add_metadata({"/Title": "Figure 2: AdaProto-ICL Zero-Gradient Architecture"})
    with pdf_p.open("wb") as f:
        wr.write(f)

    subprocess.run(["pdftops", "-eps", str(pdf_p), str(eps_p)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with Image.open(png_p) as im:
        im.convert("L").save(gray_p)

    for tp in (sup_png, qry_png, out_png, pav_png):
        tp.unlink(missing_ok=True)
    tmp_dir.rmdir()
    print("Saved v2.1 polished Fig. 2:", drawio_p, pdf_p, eps_p)


if __name__ == "__main__":
    main()

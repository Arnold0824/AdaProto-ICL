"""Shared publication styling and export kit for AdaProto-ICL figures.

Single-Hue Editorial System (deep pine green + archival grayscale):
  - Strictly <= 1 chromatic hue (deep pine green) + archival neutral grayscale staircase
  - 100% colorblind-safe and grayscale-print distinguishable (solid/dashed + filled/hollow dual coding)
  - 1:1 double-column native print width: 174 mm = 6.85 in
  - Zero Type 3 fonts (TrueType Arial / Helvetica + custom Arial mathtext)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image
import pypdf

# ---------------------------------------------------------------------------
# 1. Exact KBS Print Geometry
# ---------------------------------------------------------------------------
W_DOUBLE_MM = 174.0
W_SINGLE_MM = 84.0
W_DOUBLE = W_DOUBLE_MM / 25.4   # 6.8504 in
W_SINGLE = W_SINGLE_MM / 25.4   # 3.3071 in

ROOT = Path(__file__).resolve().parents[2]
PAPER_DATA = ROOT / "experiments" / "paper_data"
VIS_RAW = ROOT / "experiments" / "visual_cases" / "raw"
VIS_BOXES = ROOT / "experiments" / "visual_cases" / "visual_cases_boxes.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Locked Single-Hue Palette: S12 Cohere Pine + Archival Neutrals
# ---------------------------------------------------------------------------
P_DARK = "#00332B"      # Deepest pine (Primary 8B, darkest emphasis)
P_HERO = "#005446"      # Brand hero pine (WCAG 8.91 on white)
P_MID = "#6FA69C"       # Medium sage-pine (Lite / 2-BB / secondary our tier)
P_TINT = "#D8EAE7"      # Soft pine tint (pastel fill, CI band, plateau shading)
P_WASH = "#F0F7F6"      # Whisper pine wash (subtle card/region highlight)

# Pure neutral grayscale (saturation ~ 0 -> adds ZERO chromatic hue bins)
PAPER = "#FFFFFF"
STD_BG = "#F5F5F6"
LIGHT_RULE = "#E4E5E7"
G_LIGHT = "#DBDCDE"
STD_BD = "#C9CBCE"
GRAY_MID = "#9A9EA4"
STD_TX = "#676A70"
MUTED = "#5A5D63"
CHARCOAL = "#2F3237"
INK = "#17171C"

# Disciplined 4-tier print typography (all >= 6.2 pt, ceiling <= 10.5 pt)
FS_PANEL = 9.2
FS_TITLE = 7.6
FS_LABEL = 7.0
FS_TICK = 6.3
FS_ANNO = 6.4


def apply_kbs_style() -> None:
    """Apply uniform KBS / Nature-grade Matplotlib rcParams (zero Type 3, zero DejaVu)."""
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "font.size": FS_LABEL,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": CHARCOAL,
        "axes.linewidth": 0.52,
        "axes.labelcolor": INK,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "axes.titlecolor": INK,
        "axes.grid": False,
        "grid.color": LIGHT_RULE,
        "grid.linewidth": 0.35,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "xtick.major.width": 0.48,
        "ytick.major.width": 0.48,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "legend.frameon": False,
        "legend.fontsize": FS_ANNO,
        "text.color": INK,
        "lines.linewidth": 1.05,
        "lines.markersize": 4.2,
        "patch.linewidth": 0.50,
    })


def style_clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Remove top/right spines and apply subtle archival gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    ax.spines["left"].set_linewidth(0.52)
    ax.spines["bottom"].set_linewidth(0.52)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=LIGHT_RULE, lw=0.35, zorder=0)
        ax.set_axisbelow(True)


def panel_tag(ax: plt.Axes, letter: str, title: str, x: float = -0.11, y: float = 1.07) -> None:
    """Consistent bold panel letter + regular concise title (keeps bold_ratio low)."""
    ax.text(
        x, y, f"({letter})", transform=ax.transAxes,
        fontsize=FS_PANEL, fontweight="bold", color=INK,
        ha="left", va="bottom", clip_on=False,
    )
    ax.text(
        x + 0.085, y + 0.004, title, transform=ax.transAxes,
        fontsize=FS_TITLE, fontweight="normal", color=INK,
        ha="left", va="bottom", clip_on=False,
    )


def save_kbs_figure(fig: plt.Figure, stem: str, title: str, dpi: int = 350, pad_inches: float = 0.03) -> dict[str, Path]:
    """Save clean vector PDF (scrubbed metadata), high-res PNG, and grayscale QA PNG."""
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    gray_path = FIG_DIR / f"{stem}_grayscale.png"

    fig.savefig(pdf_path, dpi=dpi, facecolor=PAPER, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png_path, dpi=dpi, facecolor=PAPER, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)

    # Scrub PDF metadata cleanly (zero NullObject info keys)
    reader = pypdf.PdfReader(str(pdf_path))
    writer = pypdf.PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.add_metadata({"/Title": title})
    with pdf_path.open("wb") as f:
        writer.write(f)

    # Re-save PNG without extra metadata + generate grayscale print preview
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(png_path, dpi=(dpi, dpi), optimize=True)
        rgb.convert("L").save(gray_path, dpi=(dpi, dpi), optimize=True)

    return {"pdf": pdf_path, "png": png_path, "gray": gray_path}

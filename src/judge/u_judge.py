"""U-Judge: Selective Cross-Modal Disagreement VLM Visual Verification (Module 3).

Implements:
  1. Uncertainty & cross-modal disagreement scoring:
       U(b) = 4 * s_bar(b) * (1 - s_bar(b)) + beta_dis * |s_tilde_T(b) - s_tilde_P(b)|
  2. Selective Top-rho routing (default rho = 20%, supports Pareto sweep rho in [0, 1])
  3. Standardized 2x2 visual comparison grid composer:
       [ TL: Candidate tight crop | TR: Local context (2.2x) with thin target box ]
       [ BL: Top-2 support positives | BR: Hardest support negative (or 2nd positive) ]
  4. Bayesian Log-Odds calibration update from frozen VLM first-token Yes/No probability:
       logit(s_final(b)) = logit(s_bar(b)) + gamma_judge * (logit(p_VLM(b)) - logit(0.5))
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from src.utils import clip_boxes_xyxy, expand_boxes_xyxy, logit_np, sigmoid_np


@dataclass
class UJudgeConfig:
    trigger_ratio: float = 0.20
    beta_disagreement: float = 1.0
    gamma_judge: float = 0.65
    tile_size: int = 224
    context_expand_ratio: float = 2.2
    min_score_to_judge: float = 0.02
    max_boxes_per_image: int = 30


def compute_uncertainty_scores(
    fused_scores: np.ndarray,
    text_scores: np.ndarray,
    proto_scores: np.ndarray,
    beta_disagreement: float = 1.0,
) -> np.ndarray:
    """Compute U(b) = 4*s*(1-s) + beta_dis * |s_T - s_P| for every fused candidate box."""
    s_bar = np.clip(np.asarray(fused_scores, dtype=np.float32), 0.0, 1.0)
    s_t = np.clip(np.asarray(text_scores, dtype=np.float32), 0.0, 1.0)
    s_p = np.clip(np.asarray(proto_scores, dtype=np.float32), 0.0, 1.0)
    boundary_ambiguity = 4.0 * s_bar * (1.0 - s_bar)
    modal_disagreement = np.abs(s_t - s_p)
    return (boundary_ambiguity + float(beta_disagreement) * modal_disagreement).astype(np.float32)


def select_uncertain_indices(
    uncertainty: np.ndarray,
    fused_scores: np.ndarray,
    trigger_ratio: float = 0.20,
    min_score: float = 0.02,
    max_boxes: int = 30,
) -> np.ndarray:
    """Select Top-rho candidate box indices eligible for selective VLM verification."""
    u = np.asarray(uncertainty, dtype=np.float32).reshape(-1)
    s = np.asarray(fused_scores, dtype=np.float32).reshape(-1)
    n = u.shape[0]
    rho = float(np.clip(trigger_ratio, 0.0, 1.0))
    if n == 0 or rho <= 0.0:
        return np.zeros((0,), dtype=np.int64)

    eligible = np.where(s >= float(min_score))[0]
    if eligible.size == 0:
        return np.zeros((0,), dtype=np.int64)

    k = int(np.ceil(rho * eligible.size))
    k = max(1, min(k, eligible.size, int(max_boxes)))
    order = eligible[np.argsort(-u[eligible])]
    return order[:k].astype(np.int64)


def apply_bayesian_log_odds(
    fused_scores: np.ndarray,
    judged_indices: np.ndarray,
    vlm_yes_probs: np.ndarray,
    gamma_judge: float = 0.65,
    eps: float = 1e-5,
) -> np.ndarray:
    """Update judged box scores via exact Bayesian Log-Odds linear pooling.

    Note: logit(0.5) == 0.0, so logit(s_final) = logit(s_bar) + gamma * logit(p_VLM).
    When p_VLM == 0.5 (neutral), the score is strictly unchanged.
    """
    out = np.asarray(fused_scores, dtype=np.float64).copy()
    idxs = np.asarray(judged_indices, dtype=np.int64).reshape(-1)
    probs = np.asarray(vlm_yes_probs, dtype=np.float64).reshape(-1)
    if idxs.size == 0:
        return out.astype(np.float32)
    if idxs.size != probs.size:
        raise ValueError(f"Mismatch: {idxs.size} indices vs {probs.size} vlm_yes_probs")

    base_logit = logit_np(out[idxs], eps=eps)
    delta_logit = logit_np(probs, eps=eps) - logit_np(0.5, eps=eps)
    updated_logit = base_logit + float(gamma_judge) * delta_logit
    out[idxs] = sigmoid_np(updated_logit)
    return out.astype(np.float32)


def _crop_and_letterbox(
    image: Image.Image,
    box_xyxy: Sequence[float],
    target_size: int = 224,
    bg_color: Tuple[int, int, int] = (18, 18, 18),
) -> Tuple[Image.Image, Tuple[float, float, float, float]]:
    """Crop box_xyxy from PIL image and letterbox cleanly into square target_size x target_size.

    Returns (tile_image, transform=(scale, pad_x, pad_y, x1, y1)) for optional box projection.
    """
    w, h = image.size
    b = clip_boxes_xyxy(np.asarray([box_xyxy], dtype=np.float32), w, h)[0]
    x1, y1, x2, y2 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    cw, ch = crop.size
    scale = float(target_size) / float(max(cw, ch, 1))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.BICUBIC)

    canvas = Image.new("RGB", (target_size, target_size), bg_color)
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, (scale, float(pad_x), float(pad_y), float(x1), float(y1))


def render_comparison_grid_2x2(
    query_image: Image.Image,
    candidate_box_xyxy: Sequence[float],
    positive_crops: Sequence[Image.Image],
    hard_negative_crop: Optional[Image.Image] = None,
    tile_size: int = 224,
    context_expand_ratio: float = 2.2,
) -> Image.Image:
    """Compose standardized 2x2 visual comparison grid for frozen VLM Yes/No verification.

    Layout (2*tile_size x 2*tile_size):
      - Top-Left  (A): Tight candidate crop
      - Top-Right (B): Local context crop (expanded 2.2x) with thin cyan box on candidate
      - Bot-Left  (C): Top-2 nearest support positive examples (side-by-side or single)
      - Bot-Right (D): Hardest support negative patch (or 2nd positive fallback)
    """
    ts = int(tile_size)
    grid = Image.new("RGB", (2 * ts, 2 * ts), (24, 24, 24))

    # TL: Tight candidate crop
    tl_tile, _ = _crop_and_letterbox(query_image, candidate_box_xyxy, target_size=ts)
    grid.paste(tl_tile, (0, 0))

    # TR: Local context with thin candidate box overlay
    w, h = query_image.size
    ctx_box = expand_boxes_xyxy(np.asarray([candidate_box_xyxy], dtype=np.float32), context_expand_ratio, w, h)[0]
    tr_tile, (sc, px, py, cx1, cy1) = _crop_and_letterbox(query_image, ctx_box, target_size=ts)
    draw_tr = ImageDraw.Draw(tr_tile)
    bx1 = (float(candidate_box_xyxy[0]) - cx1) * sc + px
    by1 = (float(candidate_box_xyxy[1]) - cy1) * sc + py
    bx2 = (float(candidate_box_xyxy[2]) - cx1) * sc + px
    by2 = (float(candidate_box_xyxy[3]) - cy1) * sc + py
    draw_tr.rectangle([bx1, by1, bx2, by2], outline=(0, 230, 255), width=2)
    grid.paste(tr_tile, (ts, 0))

    # BL: Support positives (1 or 2 side-by-side)
    bl_tile = Image.new("RGB", (ts, ts), (18, 18, 18))
    if positive_crops:
        if len(positive_crops) == 1:
            p0, _ = _crop_and_letterbox(positive_crops[0], [0, 0, *positive_crops[0].size], target_size=ts)
            bl_tile.paste(p0, (0, 0))
        else:
            half_w = ts // 2
            for idx in range(2):
                im_p = positive_crops[idx].convert("RGB")
                im_p.thumbnail((half_w - 2, ts - 2), Image.Resampling.BICUBIC)
                px_off = idx * half_w + (half_w - im_p.width) // 2
                py_off = (ts - im_p.height) // 2
                bl_tile.paste(im_p, (px_off, py_off))
    grid.paste(bl_tile, (0, ts))

    # BR: Hard negative support patch (clearly framed in subtle coral border)
    br_tile = Image.new("RGB", (ts, ts), (18, 18, 18))
    if hard_negative_crop is not None:
        hn, _ = _crop_and_letterbox(hard_negative_crop, [0, 0, *hard_negative_crop.size], target_size=ts)
        br_tile.paste(hn, (0, 0))
    elif len(positive_crops) > 1:
        p_alt, _ = _crop_and_letterbox(positive_crops[-1], [0, 0, *positive_crops[-1].size], target_size=ts)
        br_tile.paste(p_alt, (0, 0))
    grid.paste(br_tile, (ts, ts))

    # Crisp 2px quadrant dividers
    draw = ImageDraw.Draw(grid)
    draw.line([(ts, 0), (ts, 2 * ts)], fill=(220, 220, 220), width=2)
    draw.line([(0, ts), (2 * ts, ts)], fill=(220, 220, 220), width=2)
    return grid


def build_judge_prompt(class_name: str, visual_description: str = "") -> str:
    """Deterministic zero-tuning prompt for Yes/No first-token log-odds verification."""
    desc_clause = f" Visual definition: {visual_description.strip()}." if visual_description.strip() else ""
    return (
        f"You are a strict visual verification judge for object detection of class '{class_name}'.{desc_clause} "
        "The image is a 2x2 grid: "
        "Top-Left is the tight candidate crop; "
        "Top-Right is the candidate inside its local scene context (cyan box); "
        "Bottom-Left shows verified positive support examples of this class; "
        "Bottom-Right shows a confusing background negative from the same domain. "
        f"Does the Top-Left / cyan-boxed candidate truly belong to class '{class_name}' "
        "(matching Bottom-Left rather than Bottom-Right background)? "
        "Answer with a single word: Yes or No."
    )


def make_judge_cache_key(
    domain_name: str,
    image_id: int,
    category_id: int,
    box_xyxy: Sequence[float],
) -> str:
    q_box = ",".join(f"{float(v):.1f}" for v in box_xyxy)
    raw = f"{domain_name}|{int(image_id)}|{int(category_id)}|{q_box}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

"""0-GPU tests for Module 3 (U-Judge): uncertainty ranking, 2x2 grid rendering, Bayesian Log-Odds."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.judge.u_judge import (
    apply_bayesian_log_odds,
    build_judge_prompt,
    compute_uncertainty_scores,
    render_comparison_grid_2x2,
    select_uncertain_indices,
)


def test_uncertainty_ranks_ambiguous_and_disagreeing_boxes_highest():
    # Box 0: confident agreement (s=0.95, T=0.95, P=0.95) -> low U
    # Box 1: boundary ambiguous + strong modal disagreement (s=0.50, T=0.95, P=0.05) -> highest U
    # Box 2: low confident agreement (s=0.05, T=0.05, P=0.05) -> low U
    fused = np.array([0.95, 0.50, 0.05], dtype=np.float32)
    s_t = np.array([0.95, 0.95, 0.05], dtype=np.float32)
    s_p = np.array([0.95, 0.05, 0.05], dtype=np.float32)

    u = compute_uncertainty_scores(fused, s_t, s_p, beta_disagreement=1.0)
    assert int(np.argmax(u)) == 1
    assert u[1] > 1.8 and u[0] < 0.25

    # rho=0.0 selects nothing; rho=0.30 selects top-1 (box 1: ceil(0.30 * 3) == 1)
    assert select_uncertain_indices(u, fused, trigger_ratio=0.0).size == 0
    sel = select_uncertain_indices(u, fused, trigger_ratio=0.30)
    assert sel.tolist() == [1]


def test_bayesian_log_odds_exact_properties():
    base = np.array([0.50, 0.50, 0.50, 0.80], dtype=np.float32)
    idxs = np.array([0, 1, 2], dtype=np.int64)
    # Neutral (0.5) -> unchanged; Yes (0.9) -> increased; No (0.1) -> decreased; Box 3 untouched
    vlm_probs = np.array([0.50, 0.90, 0.10], dtype=np.float32)
    out = apply_bayesian_log_odds(base, idxs, vlm_probs, gamma_judge=0.65)

    assert np.isclose(out[0], 0.50, atol=1e-5)
    assert out[1] > 0.70
    assert out[2] < 0.30
    assert np.isclose(out[1] + out[2], 1.0, atol=1e-5)  # Exact symmetry
    assert np.isclose(out[3], 0.80, atol=1e-6)  # Unjudged box strictly unchanged


def test_render_2x2_grid_and_prompt():
    im = Image.new("RGB", (320, 240), color=(40, 80, 120))
    pos1 = Image.new("RGB", (60, 40), color=(200, 50, 50))
    pos2 = Image.new("RGB", (50, 50), color=(50, 200, 50))
    neg = Image.new("RGB", (40, 40), color=(20, 20, 20))

    grid = render_comparison_grid_2x2(im, [50, 40, 150, 120], [pos1, pos2], hard_negative_crop=neg, tile_size=128)
    assert grid.size == (256, 256)
    assert grid.mode == "RGB"

    prompt = build_judge_prompt("dental caries", "dark radiolucent spot on tooth enamel")
    assert "dental caries" in prompt and "Yes or No" in prompt

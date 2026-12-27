"""Module 3: U-Judge — Uncertainty/Disagreement-Triggered Selective 2x2 Visual Grid VLM Judge."""

from src.judge.u_judge import (
    UJudgeConfig,
    apply_bayesian_log_odds,
    compute_uncertainty_scores,
    render_comparison_grid_2x2,
    select_uncertain_indices,
)

__all__ = [
    "UJudgeConfig",
    "apply_bayesian_log_odds",
    "compute_uncertainty_scores",
    "render_comparison_grid_2x2",
    "select_uncertain_indices",
]

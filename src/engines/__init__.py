"""Frozen foundation model engines (strictly @torch.no_grad(), zero gradient)."""

from src.engines.base import (
    ProposalSet,
    auto_select_gpu_config,
    load_proposal_cache,
    save_proposal_cache,
    tighten_box_with_mask,
)

__all__ = [
    "ProposalSet",
    "auto_select_gpu_config",
    "load_proposal_cache",
    "save_proposal_cache",
    "tighten_box_with_mask",
]

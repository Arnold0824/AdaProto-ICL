"""Evaluation utilities: COCO mAP evaluator, 3-seed statistics, and EvalAI #2672 packager."""

from src.evaluation.coco_eval import (
    evaluate_coco_detections,
    summarize_multi_seed_wilcoxon,
)
from src.evaluation.evalai_packager import (
    build_evalai_submission_zip,
    validate_evalai_submission_zip,
)

__all__ = [
    "evaluate_coco_detections",
    "summarize_multi_seed_wilcoxon",
    "build_evalai_submission_zip",
    "validate_evalai_submission_zip",
]

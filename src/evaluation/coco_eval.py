"""Strict COCO mAP / AP50 / AP75 evaluator and multi-seed statistical testing."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def evaluate_coco_detections(
    gt_ann_path: str | Path,
    detections: List[Dict[str, Any]],
    image_ids: Optional[Sequence[int]] = None,
    category_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Evaluate COCO-format detections [{image_id, category_id, bbox:[x,y,w,h], score}] via pycocotools."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_ann_path))

    if not detections:
        return {
            "mAP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "APs": 0.0,
            "APm": 0.0,
            "APl": 0.0,
            "AR100": 0.0,
            "num_detections": 0,
            "per_class_ap": {},
        }

    # Ensure strictly clean native python types for pycocotools (preserving str IDs like ArTaxOr)
    clean_dets = [
        {
            "image_id": d["image_id"] if isinstance(d["image_id"], str) else int(d["image_id"]),
            "category_id": int(d["category_id"]),
            "bbox": [float(v) for v in d["bbox"]],
            "score": float(d["score"]),
        }
        for d in detections
    ]

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(clean_dets)
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        if image_ids is not None:
            ev.params.imgIds = [i if isinstance(i, str) else int(i) for i in image_ids]
        if category_ids is not None:
            ev.params.catIds = [int(c) for c in category_ids]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = [float(x) for x in ev.stats]

    # Per-class AP50:95
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    cat_ids_eval = list(ev.params.catIds)
    cat_id_to_name = {c["id"]: c["name"] for c in coco_gt.loadCats(cat_ids_eval)}
    per_class_ap: Dict[str, float] = {}
    for k_idx, cid in enumerate(cat_ids_eval):
        p_slice = prec[:, :, k_idx, 0, -1]
        valid = p_slice[p_slice > -1]
        ap_val = float(np.mean(valid)) * 100.0 if valid.size > 0 else 0.0
        per_class_ap[f"{cid}:{cat_id_to_name.get(cid, str(cid))}"] = round(ap_val, 4)

    return {
        "mAP": round(max(0.0, stats[0]) * 100.0, 4),
        "AP50": round(max(0.0, stats[1]) * 100.0, 4),
        "AP75": round(max(0.0, stats[2]) * 100.0, 4),
        "APs": round(max(0.0, stats[3]) * 100.0, 4),
        "APm": round(max(0.0, stats[4]) * 100.0, 4),
        "APl": round(max(0.0, stats[5]) * 100.0, 4),
        "AR100": round(max(0.0, stats[8]) * 100.0, 4),
        "num_detections": len(clean_dets),
        "per_class_ap": per_class_ap,
    }


def summarize_multi_seed_wilcoxon(
    ours_scores: Sequence[float],
    baseline_scores: Sequence[float],
) -> Dict[str, float]:
    """Compute mean, std, delta, and paired Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon

    a = np.asarray(ours_scores, dtype=np.float64)
    b = np.asarray(baseline_scores, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty paired score arrays: {a.shape} vs {b.shape}")
    diff = a - b
    if np.allclose(diff, 0.0):
        stat, pval = 0.0, 1.0
    else:
        res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        stat, pval = float(res.statistic), float(res.pvalue)
    return {
        "ours_mean": float(np.mean(a)),
        "ours_std": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
        "baseline_mean": float(np.mean(b)),
        "baseline_std": float(np.std(b, ddof=1)) if b.size > 1 else 0.0,
        "mean_gain": float(np.mean(diff)),
        "wilcoxon_stat": stat,
        "p_value": pval,
    }

"""0-GPU tests for COCO mAP evaluation and EvalAI #2672 .pkl/.zip packaging & 0-based guard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.coco_eval import evaluate_coco_detections, summarize_multi_seed_wilcoxon
from src.evaluation.evalai_packager import (
    build_evalai_submission_zip,
    format_domain_evalai_records,
    validate_evalai_submission_zip,
)


def test_coco_eval_perfect_predictions_score_100(tmp_path: Path):
    pytest.importorskip("pycocotools")
    gt = {
        "categories": [{"id": 0, "name": "deer"}, {"id": 1, "name": "hog"}],
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 30.0, 30.0], "area": 900.0, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [20.0, 20.0, 40.0, 40.0], "area": 1600.0, "iscrowd": 0},
        ],
    }
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    dets = [
        {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 30.0, 30.0], "score": 0.99},
        {"image_id": 2, "category_id": 1, "bbox": [20.0, 20.0, 40.0, 40.0], "score": 0.98},
    ]
    res = evaluate_coco_detections(gt_path, dets)
    assert np.isclose(res["mAP"], 100.0, atol=1e-2)
    assert np.isclose(res["AP50"], 100.0, atol=1e-2)
    assert np.isclose(res["AP75"], 100.0, atol=1e-2)


def test_evalai_packager_validates_zero_based_and_catches_one_based_shift(tmp_path: Path):
    # Create mini 2-domain RF20-VL ground truth root
    domains = ["actions", "dentalai"]
    records_ok = {}
    records_shifted = {}

    for dom in domains:
        test_dir = tmp_path / "rf20" / dom / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        gt = {
            "categories": [{"id": 0, "name": "c0"}, {"id": 1, "name": "c1"}],
            "images": [{"id": 10, "file_name": "t1.jpg", "width": 100, "height": 100}],
            "annotations": [
                {"id": 1, "image_id": 10, "category_id": 0, "bbox": [5, 5, 20, 20], "area": 400, "iscrowd": 0}
            ],
        }
        (test_dir / "_annotations.coco.json").write_text(json.dumps(gt), encoding="utf-8")

        records_ok[dom] = format_domain_evalai_records(
            [10], [{"image_id": 10, "category_id": 0, "bbox": [5, 5, 20, 20], "score": 0.9}]
        )
        # Buggy 1-based shifted prediction (category_id=2 out of range!)
        records_shifted[dom] = format_domain_evalai_records(
            [10], [{"image_id": 10, "category_id": 2, "bbox": [5, 5, 20, 20], "score": 0.9}]
        )

    zip_ok = build_evalai_submission_zip(records_ok, tmp_path / "sub_ok.zip", expected_domains=domains)
    rep_ok = validate_evalai_submission_zip(zip_ok, rf20vl_data_root=tmp_path / "rf20", expected_domains=domains)
    assert rep_ok["passed"] is True

    zip_bad = build_evalai_submission_zip(records_shifted, tmp_path / "sub_bad.zip", expected_domains=domains)
    rep_bad = validate_evalai_submission_zip(zip_bad, rf20vl_data_root=tmp_path / "rf20", expected_domains=domains)
    assert rep_bad["passed"] is False
    assert any("out-of-range category_ids" in e for e in rep_bad["errors"])


def test_wilcoxon_summary():
    res = summarize_multi_seed_wilcoxon([42.0, 43.1, 41.8, 44.0, 42.5], [35.0, 36.2, 34.9, 36.0, 35.1])
    assert res["mean_gain"] > 6.5
    assert 0.0 <= res["p_value"] <= 1.0

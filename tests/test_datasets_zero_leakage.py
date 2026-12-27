"""0-GPU tests for RF20-VL 0-based category IDs, CD-FSOD splits, and zero-leakage assertions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.datasets.cdfsod import sample_k_shot_split, validate_cdfsod_root
from src.datasets.rf20vl import (
    _clean_roboflow_coco_dict,
    load_coco_split,
    validate_rf20vl_root,
)


def _write_dummy_coco(split_dir: Path, img_ids: list[int], cat_ids: list[int], dummy_none: bool = False) -> Path:
    split_dir.mkdir(parents=True, exist_ok=True)
    cats = []
    if dummy_none:
        cats.append({"id": 0, "name": "objects", "supercategory": "none"})
    for cid in cat_ids:
        cats.append({"id": cid, "name": f"cls_{cid}", "supercategory": "domain"})

    images = []
    anns = []
    ann_id = 1
    for i, iid in enumerate(img_ids):
        fname = f"img_{iid}.jpg"
        Image.new("RGB", (64, 64), color=((iid * 37) % 255, (iid * 71) % 255, 150)).save(split_dir / fname)
        images.append({"id": iid, "file_name": fname, "width": 64, "height": 64})
        anns.append(
            {
                "id": ann_id,
                "image_id": iid,
                "category_id": cat_ids[i % len(cat_ids)],
                "bbox": [4.0, 4.0, 20.0, 20.0],
                "area": 400.0,
                "iscrowd": 0,
            }
        )
        ann_id += 1

    ann_path = split_dir / "_annotations.coco.json"
    ann_path.write_text(
        json.dumps({"categories": cats, "images": images, "annotations": anns}),
        encoding="utf-8",
    )
    return ann_path


def test_clean_roboflow_removes_dummy_none_and_shifts_to_zero_based():
    dirty = {
        "categories": [
            {"id": 0, "name": "objects", "supercategory": "none"},
            {"id": 1, "name": "deer", "supercategory": "objects"},
            {"id": 2, "name": "hog", "supercategory": "objects"},
        ],
        "images": [{"id": 10, "file_name": "a.jpg", "width": 100, "height": 100}],
        "annotations": [
            {"id": 0, "image_id": 10, "category_id": 1, "bbox": [1, 2, 10, 10]},
            {"id": 1, "image_id": 10, "category_id": 2, "bbox": [20, 20, 10, 10]},
        ],
    }
    clean = _clean_roboflow_coco_dict(dirty)
    assert [c["id"] for c in clean["categories"]] == [0, 1]
    assert [c["name"] for c in clean["categories"]] == ["deer", "hog"]
    assert [a["category_id"] for a in clean["annotations"]] == [0, 1]
    assert min(a["id"] for a in clean["annotations"]) == 1


def test_rf20vl_loader_rejects_one_based_and_dummy_none(tmp_path: Path):
    _write_dummy_coco(tmp_path / "dom_bad" / "train", [1, 2], [1, 2], dummy_none=True)
    with pytest.raises(AssertionError, match="dummy Roboflow 'none'"):
        load_coco_split("dom_bad", "train", tmp_path / "dom_bad" / "train", require_zero_based=True)

    _write_dummy_coco(tmp_path / "dom_shift" / "train", [1, 2], [1, 2], dummy_none=False)
    with pytest.raises(AssertionError, match="0-based"):
        load_coco_split("dom_shift", "train", tmp_path / "dom_shift" / "train", require_zero_based=True)


def test_rf20vl_validator_passes_clean_zero_based_and_flags_overlap(tmp_path: Path):
    _write_dummy_coco(tmp_path / "demo_dom" / "train", [1, 2], [0, 1])
    _write_dummy_coco(tmp_path / "demo_dom" / "test", [10, 11], [0, 1])
    rep = validate_rf20vl_root(tmp_path, expected_domains=["demo_dom"], check_image_bytes=True)
    assert rep["passed"] is True
    assert rep["domains"]["demo_dom"]["leakage"]["train_vs_test"]["filename_overlap"] == 0
    assert rep["domains"]["demo_dom"]["leakage"]["train_vs_test"]["md5_overlap"] == 0

    # Inject overlapping filename & pixels into test
    _write_dummy_coco(tmp_path / "leak_dom" / "train", [1, 2], [0, 1])
    _write_dummy_coco(tmp_path / "leak_dom" / "test", [1, 3], [0, 1])
    rep_leak = validate_rf20vl_root(tmp_path, expected_domains=["leak_dom"], check_image_bytes=True)
    assert rep_leak["domains"]["leak_dom"]["leakage"]["train_vs_test"]["filename_overlap"] == 1
    assert any("overlap detected" in w for w in rep_leak["warnings"])


def test_cdfsod_k_shot_sampler_strict_zero_leakage(tmp_path: Path):
    _write_dummy_coco(tmp_path / "train", list(range(1, 21)), [1, 2])
    full_train = load_coco_split("NEU-DET", "train", tmp_path / "train")
    forbidden_ids = {1, 2, 3, 4}
    forbidden_names = {f"img_{i}.jpg" for i in forbidden_ids}

    k5 = sample_k_shot_split(
        full_train,
        shot=5,
        seed=20261215,
        forbidden_image_ids=forbidden_ids,
        forbidden_file_names=forbidden_names,
    )
    sampled_ids = {r.image_id for r in k5.images}
    assert sampled_ids.isdisjoint(forbidden_ids)
    # Determinism across repeated calls
    k5_repeat = sample_k_shot_split(
        full_train,
        shot=5,
        seed=20261215,
        forbidden_image_ids=forbidden_ids,
        forbidden_file_names=forbidden_names,
    )
    assert [r.image_id for r in k5.images] == [r.image_id for r in k5_repeat.images]


def test_cdfsod_supports_string_hex_image_ids_like_artaxor(tmp_path: Path):
    split_dir = tmp_path / "test"
    split_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(80, 90, 100)).save(split_dir / "abc.jpg")
    coco = {
        "categories": [{"id": 1, "name": "Araneae"}],
        "images": [{"id": "ffe05a10b9f9a6a54a6ce34fead72c87", "file_name": "abc.jpg", "width": 64, "height": 64}],
        "annotations": [
            {
                "id": "ann_hex_1",
                "image_id": "ffe05a10b9f9a6a54a6ce34fead72c87",
                "category_id": 1,
                "bbox": [5.0, 5.0, 20.0, 20.0],
                "area": 400.0,
                "iscrowd": 0,
            }
        ],
    }
    ann_path = split_dir / "test.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    ds = load_coco_split("ArTaxOr", "test", split_dir, ann_file=ann_path)
    assert ds.images[0].image_id == "ffe05a10b9f9a6a54a6ce34fead72c87"
    assert len(ds.images[0].annotations) == 1


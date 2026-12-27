"""0-GPU End-to-End Pipeline Synthetic Dry-Run Test (A0 -> A7 + PriMP + Mask Tightening + Qwen Parser)."""

from __future__ import annotations

import numpy as np

from src.engines.base import ProposalSet, tighten_box_with_mask
from src.engines.feature_extractor import extract_patch_grid_from_hidden_state, mine_hard_negative_boxes_on_support
from src.engines.primp_adapter import PriMPConfig, run_primp_calibration
from src.engines.vlm_engine import parse_qwen_grounding_json
from src.pipeline import ABLATION_PRESETS, AdaProtoICLPipeline, SupportFeaturePack


def test_mask_tightening_and_qwen_grounding_parser():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 25:75] = 1
    tight, ok = tighten_box_with_mask([10, 10, 90, 90], mask, (100, 100))
    assert ok is True
    assert np.allclose(tight, [25.0, 20.0, 75.0, 60.0], atol=1.0)

    # Empty mask falls back safely to original coarse box
    empty = np.zeros((100, 100), dtype=np.uint8)
    fb, ok2 = tighten_box_with_mask([10, 10, 90, 90], empty, (100, 100))
    assert ok2 is False and np.allclose(fb, [10, 10, 90, 90])

    # Qwen [0, 1000] JSON parser
    raw = '```json\n[{"label": "Wood Knot", "bbox_2d": [100, 200, 500, 600], "score": 0.88}]\n```'
    boxes, scores, cids = parse_qwen_grounding_json(raw, (800, 600), {0: "wood knot", 1: "crack"})
    assert boxes.shape == (1, 4)
    assert np.allclose(boxes[0], [80.0, 120.0, 400.0, 360.0], atol=1e-2)
    assert cids.tolist() == [0]


def test_dinov3_register_token_grid_extraction_and_hard_neg_mining():
    import torch

    # Simulate DINOv3 output: 1 CLS + 4 register tokens + 16*16 patch tokens = 261 tokens
    fake_hs = torch.randn(1, 1 + 4 + 16 * 16, 64)
    grid = extract_patch_grid_from_hidden_state(fake_hs, num_register_tokens=4, grid_hw=(16, 16))
    assert grid.shape == (16, 16, 64)

    props = np.array([[0, 0, 20, 20], [50, 50, 80, 80], [5, 5, 22, 22]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    gts = np.array([[0, 0, 20, 20]], dtype=np.float32)
    hn = mine_hard_negative_boxes_on_support(props, scores, gts, iou_max=0.10, topk=5)
    assert hn.shape == (1, 4)
    assert np.allclose(hn[0], [50, 50, 80, 80])


def test_full_adaproto_pipeline_and_primp_end_to_end():
    """Synthetic domain where Engine-T is noisy, Engine-V + DB-Proto + LOO-Gate + U-Judge succeed."""
    rng = np.random.default_rng(20261215)
    d = 32
    proto_c0 = np.zeros(d, dtype=np.float32)
    proto_c0[0] = 1.0
    proto_c1 = np.zeros(d, dtype=np.float32)
    proto_c1[1] = 1.0
    proto_bg = np.zeros(d, dtype=np.float32)
    proto_bg[2] = 1.0

    # 4 support images (2 classes)
    pos_by_img = {}
    neg_by_img = {}
    gt_by_img = {}
    sup_t = {}
    sup_v = {}
    sup_cands = {}
    sup_cand_feats = {}

    for k in range(1, 5):
        gt_boxes = np.array([[10, 10, 40, 40], [60, 60, 90, 90]], dtype=np.float32)
        gt_cids = np.array([0, 1], dtype=np.int64)
        gt_by_img[k] = (gt_boxes, gt_cids)
        pos_by_img[k] = (
            np.stack([proto_c0 + 0.05 * rng.standard_normal(d), proto_c1 + 0.05 * rng.standard_normal(d)], axis=0).astype(np.float32),
            gt_cids,
        )
        neg_by_img[k] = (proto_bg[None, :] + 0.05 * rng.standard_normal((3, d))).astype(np.float32)

        # Engine-T misses true boxes and predicts noisy FP; Engine-V finds true boxes
        sup_t[k] = ProposalSet(k, [[0, 70, 20, 95]], [0.92], [0], "T")
        sup_v[k] = ProposalSet(k, [[11, 10, 41, 40], [59, 60, 90, 91]], [0.85, 0.82], [0, 1], "V")
        sup_cands[k] = ProposalSet(
            k,
            [[11, 10, 41, 40], [59, 60, 90, 91], [0, 70, 20, 95]],
            [0.85, 0.82, 0.92],
            [0, 1, 0],
            "merged",
        )
        sup_cand_feats[k] = np.stack(
            [proto_c0 + 0.03 * rng.standard_normal(d), proto_c1 + 0.03 * rng.standard_normal(d), proto_bg + 0.03 * rng.standard_normal(d)],
            axis=0,
        ).astype(np.float32)

    pack = SupportFeaturePack(pos_by_img, neg_by_img, gt_by_img)

    # Query image 100
    q_t = ProposalSet(100, [[0, 70, 20, 95]], [0.95], [0], "T")
    q_v = ProposalSet(100, [[10, 10, 40, 40], [60, 60, 90, 90]], [0.88, 0.86], [0, 1], "V")
    q_cand = ProposalSet(100, [[10, 10, 40, 40], [60, 60, 90, 90], [0, 70, 20, 95]], [0.88, 0.86, 0.95], [0, 1, 0], "merged")
    q_feats = np.stack([proto_c0, proto_c1, proto_bg], axis=0).astype(np.float32)

    # Run all preset ablations cleanly
    for ab_name, flags in ABLATION_PRESETS.items():
        pipe = AdaProtoICLPipeline(ablation=flags)
        meta = pipe.fit_support(pack, sup_t, sup_v, sup_cands, sup_cand_feats, class_ids=[0, 1])

        def _dummy_judge(_img_id, boxes, _cids, _scores):
            # Approve true boxes (x1 >= 5), reject background FP (x1 < 5)
            return np.where(boxes[:, 0] >= 5.0, 0.92, 0.08).astype(np.float32)

        dets, info = pipe.predict_query_image(
            100, q_t, q_v, q_cand, q_feats, judge_fn=_dummy_judge if flags.use_u_judge else None
        )
        assert isinstance(dets, list)
        if ab_name in ("A6_loo_gate", "A7_full"):
            # LOO-Gate downweights broken T branch and elevates V & P
            assert meta["weights"]["T"] < 0.05
            # Top-2 predictions must be the 2 true boxes, NOT the noisy T FP at x=0!
            assert len(dets) >= 2
            assert dets[0]["bbox"][0] >= 5.0 and dets[1]["bbox"][0] >= 5.0

    # Also smoke-test PriMP runner end-to-end
    sup_pos_all = {0: np.stack([pos_by_img[k][0][0] for k in range(1, 5)]), 1: np.stack([pos_by_img[k][0][1] for k in range(1, 5)])}
    primp_dets, primp_logs = run_primp_calibration({100: q_t}, {100: proto_bg[None, :]}, sup_pos_all, PriMPConfig())
    assert len(primp_dets) == 1 and len(primp_logs) == 1

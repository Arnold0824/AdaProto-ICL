"""0-GPU tests for Module 2 (LOO-Gate, 0-Grad Monotonic Calibration, R-WBF, and PriMP failure proof)."""

from __future__ import annotations

import numpy as np

from src.routing.loo_gate import (
    BranchDetections,
    LOOGateConfig,
    MonotonicCalibrator,
    PriMPEntropyGate,
    fit_loo_gate,
    reliability_weighted_box_fusion,
)


def test_monotonic_calibrator_strictly_increasing_zero_grad():
    rng = np.random.default_rng(20261215)
    pos = rng.normal(loc=0.75, scale=0.1, size=30)
    neg = rng.normal(loc=0.25, scale=0.1, size=50)
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(30), np.zeros(50)])

    cal = MonotonicCalibrator.fit_zero_grad(s, y, branch_name="P")
    assert cal.a > 0.0
    grid = np.linspace(-2.0, 2.0, 200)
    out = cal(grid)
    assert np.all(np.diff(out) >= -1e-7)
    assert out[-1] > out[0]


def test_loo_gate_recovers_from_primp_overconfident_error_failure():
    """Directly proves Contribution #3:
    When Engine-T is overconfidently WRONG (p_txt=0.96 on background FPs, missing true boxes),
    PriMP's entropy gate collapses lam_eff -> 0 and fails, whereas LOO-Gate detects A_T^LOO ~ 0
    and automatically shifts domain reliability weight to visual/prototype branches (V, P)!
    """
    # 1) Reproduce PriMP Overconfident-Error Failure explicitly
    primp = PriMPEntropyGate(lam=0.30, tau=0.07, gap_thr=0.10, gap_beta=10.0)
    p_txt_overconf = np.array([0.98, 0.99], dtype=np.float32)  # Text branch confidently WRONG!
    # Prototype clearly favors class 1 over class 0 (gap ~ 0.99), box assigned to wrong class 0
    proto_cos = np.array([[0.10, 0.90], [0.05, 0.92]], dtype=np.float32)
    assigned = np.array([0, 0], dtype=np.int64)
    p_mix, diag = primp.fuse_box_scores(p_txt_overconf, proto_cos, assigned)

    # Because binary entropy of 0.98/0.99 is tiny, PriMP suppresses prototype branch (lam_eff < 0.05)
    assert np.all(diag["text_unc"] < 0.16)
    assert np.all(diag["lam_eff"] < 0.05)
    assert np.all(p_mix > 0.93)  # Overconfident false positive survives almost untouched!

    # 2) Verify LOO-Gate on 4 support images where T is confidently wrong and P/V are accurate
    gt_by_img = {
        k: (np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32), np.array([0], dtype=np.int64))
        for k in range(1, 5)
    }
    branch_loo = {
        "T": {
            # Confidently predicts wrong box at [80,80,100,100] with score 0.98
            k: BranchDetections(k, [[80.0, 80.0, 100.0, 100.0]], [0.98], [0], "T")
            for k in range(1, 5)
        },
        "V": {
            k: BranchDetections(k, [[11.0, 10.0, 50.0, 49.0]], [0.85], [0], "V")
            for k in range(1, 5)
        },
        "P": {
            k: BranchDetections(k, [[10.0, 11.0, 49.0, 50.0]], [0.90], [0], "P")
            for k in range(1, 5)
        },
    }
    res = fit_loo_gate(branch_loo, gt_by_img, class_ids=[0], config=LOOGateConfig(tau_gate=0.10))
    assert res.loo_mode_used == "image_loo"
    assert res.loo_ap["T"] == 0.0
    assert res.loo_ap["V"] > 0.95 and res.loo_ap["P"] > 0.95
    assert res.weights["T"] < 0.01
    assert res.weights["V"] + res.weights["P"] > 0.99


def test_loo_gate_automatic_instance_and_one_shot_fallback():
    # Class concentrated in 1 image with 2 instances -> instance_loo_fallback
    gt_2inst = {1: (np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32), np.array([0, 0], dtype=np.int64))}
    preds = {"T": {1: BranchDetections(1, [[0, 0, 10, 10]], [0.9], [0], "T")}}
    r_inst = fit_loo_gate(preds, gt_2inst, class_ids=[0])
    assert r_inst.loo_mode_used == "instance_loo_fallback"

    # Strict 1-shot -> one_shot_fallback
    gt_1shot = {1: (np.array([[0, 0, 10, 10]], dtype=np.float32), np.array([0], dtype=np.int64))}
    r_1shot = fit_loo_gate(preds, gt_1shot, class_ids=[0])
    assert r_1shot.loo_mode_used == "one_shot_fallback"


def test_rwbf_merges_overlapping_boxes_and_preserves_branch_scores():
    dets = {
        "T": BranchDetections(1, [[10, 10, 50, 50], [80, 80, 95, 95]], [0.9, 0.2], [0, 0], "T"),
        "P": BranchDetections(1, [[12, 10, 52, 50]], [0.8], [0], "P"),
    }
    fused = reliability_weighted_box_fusion(dets, weights={"T": 0.4, "P": 0.6}, iou_thr=0.55)
    assert len(fused["scores"]) == 2
    # Merged cluster box should be highest scoring (0.4*0.9 + 0.6*0.8 = 0.84)
    assert np.isclose(fused["scores"][0], 0.84, atol=1e-4)
    assert np.isclose(fused["branch_scores"]["T"][0], 0.9, atol=1e-4)
    assert np.isclose(fused["branch_scores"]["P"][0], 0.8, atol=1e-4)

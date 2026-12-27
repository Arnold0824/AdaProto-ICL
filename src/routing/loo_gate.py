"""LOO-Gate: Support-Only Leave-One-Out Reliability Gating, 0-Grad Calibration & R-WBF (Module 2).

Addresses PriMP's (KBS 2026) "Overconfident-Error Failure" under strong domain shift:
  - Estimates domain-level branch reliability (A_T^LOO, A_V^LOO, A_P^LOO) strictly via
    Leave-One-Out Cross-Validation inside the K-shot support set S (ZERO test leakage).
  - Automatically falls back from Image-Level LOO to Instance-Level LOO when a class
    appears in <= 2 support images (and to Support-Self/Patch-LOO at 1-shot).
  - Fits strictly monotonic 1D Platt/temperature calibration phi_m(s) = sigmoid(a_m*s + b_m)
    with a_m > 0 using derivative-free grid + coordinate search (STRICTLY 0 neural gradients).
  - Fuses multi-branch candidate pools via Reliability-Weighted Boxes Fusion (R-WBF).
  - Also includes the exact PriMP Entropy-Margin Gate formula from `external/PriMP`
    for direct head-to-head diagnostic comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils import box_iou_matrix, logit_np, sigmoid_np


@dataclass
class BranchDetections:
    """Per-image detections from a single evidence branch (T, V, or P)."""

    image_id: int
    boxes_xyxy: np.ndarray  # [N, 4] float32
    scores: np.ndarray  # [N] float32 (raw or calibrated)
    category_ids: np.ndarray  # [N] int64
    branch_name: str = "T"

    def __post_init__(self) -> None:
        self.boxes_xyxy = np.asarray(self.boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.category_ids = np.asarray(self.category_ids, dtype=np.int64).reshape(-1)


@dataclass
class LOOGateConfig:
    tau_gate: float = 0.10
    prior_epsilon: float = 0.02
    iou_match_thr: float = 0.50
    wbf_iou_thr: float = 0.55
    min_images_for_image_loo: int = 3
    score_floor: float = 0.001
    # Monotonic 1D calibration grid (strictly 0-gradient, a_m > 0 guaranteed)
    calib_a_grid: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0)
    calib_b_steps: int = 41


@dataclass
class MonotonicCalibrator:
    """Strictly monotonic 0-gradient 1D Platt/temperature calibrator: p = sigmoid(a * s + b), a > 0."""

    a: float = 1.0
    b: float = 0.0
    branch_name: str = ""
    n_pos: int = 0
    n_neg: int = 0
    loo_bce: float = 0.0

    def __call__(self, raw_scores: np.ndarray | float) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=np.float64)
        return sigmoid_np(self.a * s + self.b).astype(np.float32)

    @classmethod
    def fit_zero_grad(
        cls,
        raw_scores: np.ndarray,
        binary_labels: np.ndarray,
        branch_name: str = "",
        a_grid: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0),
        b_steps: int = 41,
    ) -> "MonotonicCalibrator":
        """Fit (a > 0, b) via balanced binary cross-entropy grid search + local refinement (0-grad)."""
        s = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        y = np.asarray(binary_labels, dtype=np.float64).reshape(-1)
        n_pos = int(np.sum(y > 0.5))
        n_neg = int(np.sum(y <= 0.5))

        if s.size < 4 or n_pos == 0 or n_neg == 0:
            # Safe identity-like monotonic fallback when LOO lacks both classes
            med = float(np.median(s)) if s.size > 0 else 0.5
            return cls(a=2.0, b=-2.0 * med, branch_name=branch_name, n_pos=n_pos, n_neg=n_neg, loo_bce=0.693)

        # Class-balanced weights prevent abundant background negatives from collapsing all probs to 0
        w_pos = 0.5 / max(1, n_pos)
        w_neg = 0.5 / max(1, n_neg)
        weights = np.where(y > 0.5, w_pos, w_neg)

        s_med = float(np.median(s))
        s_std = max(1e-3, float(np.std(s)))
        b_offsets = np.linspace(-3.0, 3.0, max(11, int(b_steps)))

        best_loss = float("inf")
        best_a, best_b = 1.0, 0.0

        def _eval_loss(a_val: float, b_val: float) -> float:
            p = np.clip(sigmoid_np(a_val * s + b_val), 1e-6, 1.0 - 1e-6)
            bce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
            # Mild L2 prior on log(a) and b to avoid extreme saturation on tiny K-shot LOO
            reg = 1e-3 * ((math.log(max(a_val, 1e-3))) ** 2 + 0.1 * (b_val ** 2))
            return float(np.sum(weights * bce) + reg)

        for a_val in a_grid:
            a_scaled = float(a_val) / max(0.25, s_std)
            a_scaled = float(np.clip(a_scaled, 0.1, 25.0))
            for off in b_offsets:
                b_val = -a_scaled * s_med + float(off)
                loss = _eval_loss(a_scaled, b_val)
                if loss < best_loss:
                    best_loss = loss
                    best_a, best_b = a_scaled, b_val

        # Local 2-stage coordinate refinement (still 100% derivative-free, strictly a > 0)
        step_a = max(0.05, 0.25 * best_a)
        step_b = 0.25
        for _ in range(3):
            for da in (-step_a, 0.0, step_a):
                cand_a = max(0.05, best_a + da)
                for db in (-step_b, 0.0, step_b):
                    cand_b = best_b + db
                    loss = _eval_loss(cand_a, cand_b)
                    if loss < best_loss:
                        best_loss = loss
                        best_a, best_b = cand_a, cand_b
            step_a *= 0.4
            step_b *= 0.4

        return cls(
            a=float(best_a),
            b=float(best_b),
            branch_name=branch_name,
            n_pos=n_pos,
            n_neg=n_neg,
            loo_bce=float(best_loss),
        )


@dataclass
class LOOGateResult:
    weights: Dict[str, float]
    loo_ap: Dict[str, float]
    calibrators: Dict[str, MonotonicCalibrator]
    loo_mode_used: str  # "image_loo" | "instance_loo_fallback" | "one_shot_fallback"
    per_class_ap: Dict[str, Dict[int, float]] = field(default_factory=dict)


def _match_predictions_to_gt(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_cids: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cids: np.ndarray,
    iou_thr: float = 0.50,
) -> np.ndarray:
    """Greedy COCO-style 1-to-1 TP/FP assignment per class for a single image.

    Returns binary TP array [N_pred] of 0/1 floats.
    """
    n = len(pred_scores)
    tp = np.zeros((n,), dtype=np.float32)
    if n == 0 or len(gt_cids) == 0:
        return tp

    order = np.argsort(-pred_scores)
    gt_matched = np.zeros((len(gt_cids),), dtype=bool)
    iou_mat = box_iou_matrix(pred_boxes, gt_boxes)  # [N_pred, N_gt]

    for idx in order:
        cid = pred_cids[idx]
        cand_gts = np.where((gt_cids == cid) & (~gt_matched))[0]
        if cand_gts.size == 0:
            continue
        ious = iou_mat[idx, cand_gts]
        best_local = int(np.argmax(ious))
        if float(ious[best_local]) >= iou_thr:
            tp[idx] = 1.0
            gt_matched[cand_gts[best_local]] = True

    return tp


def compute_simple_ap(
    predictions_by_img: Dict[int, BranchDetections],
    gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    class_ids: Sequence[int],
    iou_thr: float = 0.50,
) -> Tuple[float, Dict[int, float], np.ndarray, np.ndarray]:
    """Compute exact 101-point interpolated COCO-style AP@iou_thr + collect (score, tp) pairs.

    Returns:
        mean_ap, per_class_ap, all_raw_scores, all_binary_tp
    """
    per_cls_scores: Dict[int, List[float]] = {int(c): [] for c in class_ids}
    per_cls_tp: Dict[int, List[float]] = {int(c): [] for c in class_ids}
    per_cls_n_gt: Dict[int, int] = {int(c): 0 for c in class_ids}

    all_scores: List[np.ndarray] = []
    all_tps: List[np.ndarray] = []

    for img_id, (gt_boxes, gt_cids) in gt_by_img.items():
        gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_cids = np.asarray(gt_cids, dtype=np.int64).reshape(-1)
        for c in gt_cids:
            if int(c) in per_cls_n_gt:
                per_cls_n_gt[int(c)] += 1

        det = predictions_by_img.get(img_id)
        if det is None or len(det.scores) == 0:
            continue
        tp = _match_predictions_to_gt(
            det.boxes_xyxy, det.scores, det.category_ids, gt_boxes, gt_cids, iou_thr=iou_thr
        )
        all_scores.append(det.scores)
        all_tps.append(tp)
        for s_val, tp_val, cid in zip(det.scores.tolist(), tp.tolist(), det.category_ids.tolist()):
            if int(cid) in per_cls_scores:
                per_cls_scores[int(cid)].append(float(s_val))
                per_cls_tp[int(cid)].append(float(tp_val))

    per_class_ap: Dict[int, float] = {}
    valid_aps: List[float] = []
    rec_thresholds = np.linspace(0.0, 1.0, 101)

    for cid in class_ids:
        cid = int(cid)
        n_gt = per_cls_n_gt[cid]
        if n_gt == 0:
            continue
        sc = np.asarray(per_cls_scores[cid], dtype=np.float64)
        tp = np.asarray(per_cls_tp[cid], dtype=np.float64)
        if sc.size == 0:
            per_class_ap[cid] = 0.0
            valid_aps.append(0.0)
            continue
        order = np.argsort(-sc)
        tp_sorted = tp[order]
        fp_sorted = 1.0 - tp_sorted
        cum_tp = np.cumsum(tp_sorted)
        cum_fp = np.cumsum(fp_sorted)
        rec = cum_tp / float(n_gt)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        # Monotonic precision envelope
        for i in range(len(prec) - 2, -1, -1):
            if prec[i] < prec[i + 1]:
                prec[i] = prec[i + 1]
        ap = float(np.mean([prec[rec >= r].max() if np.any(rec >= r) else 0.0 for r in rec_thresholds]))
        per_class_ap[cid] = ap
        valid_aps.append(ap)

    mean_ap = float(np.mean(valid_aps)) if valid_aps else 0.0
    cat_scores = np.concatenate(all_scores, axis=0) if all_scores else np.zeros((0,), dtype=np.float32)
    cat_tps = np.concatenate(all_tps, axis=0) if all_tps else np.zeros((0,), dtype=np.float32)
    return mean_ap, per_class_ap, cat_scores, cat_tps


def select_loo_mode(
    support_gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    class_ids: Sequence[int],
    min_images_for_image_loo: int = 3,
) -> str:
    """Determine LOO strategy strictly from support-set image/instance counts."""
    img_counts: Dict[int, int] = {int(c): 0 for c in class_ids}
    inst_counts: Dict[int, int] = {int(c): 0 for c in class_ids}
    for _, (_, gt_cids) in support_gt_by_img.items():
        cids_arr = np.asarray(gt_cids, dtype=np.int64).reshape(-1)
        for c in set(cids_arr.tolist()):
            if int(c) in img_counts:
                img_counts[int(c)] += 1
        for c in cids_arr.tolist():
            if int(c) in inst_counts:
                inst_counts[int(c)] += 1

    present_insts = [v for v in inst_counts.values() if v > 0]
    present_imgs = [v for v in img_counts.values() if v > 0]
    if not present_insts or max(present_insts) <= 1:
        return "one_shot_fallback"
    if min(present_imgs) < min_images_for_image_loo:
        return "instance_loo_fallback"
    return "image_loo"


def fit_loo_gate(
    branch_loo_preds: Dict[str, Dict[int, BranchDetections]],
    support_gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    class_ids: Sequence[int],
    config: Optional[LOOGateConfig] = None,
) -> LOOGateResult:
    """Fit LOO-Gate domain weights (w_T, w_V, w_P) and 0-grad monotonic calibrators.

    Args:
        branch_loo_preds: mapping branch_name -> {support_img_id: BranchDetections}
            where each branch's predictions on support image k were computed STRICTLY
            without using support image k's ground-truth (or instance k under instance-LOO).
        support_gt_by_img: {support_img_id: (gt_boxes_xyxy, gt_category_ids)}
        class_ids: sorted domain category IDs.
    """
    cfg = config or LOOGateConfig()
    branches = sorted(branch_loo_preds.keys())
    if not branches:
        raise ValueError("fit_loo_gate() requires at least one evidence branch.")

    loo_mode = select_loo_mode(
        support_gt_by_img,
        class_ids,
        min_images_for_image_loo=cfg.min_images_for_image_loo,
    )

    loo_ap: Dict[str, float] = {}
    per_class_ap: Dict[str, Dict[int, float]] = {}
    calibrators: Dict[str, MonotonicCalibrator] = {}

    for b_name in branches:
        ap, cls_ap, raw_s, bin_tp = compute_simple_ap(
            branch_loo_preds[b_name],
            support_gt_by_img,
            class_ids,
            iou_thr=cfg.iou_match_thr,
        )
        loo_ap[b_name] = float(ap)
        per_class_ap[b_name] = cls_ap
        calibrators[b_name] = MonotonicCalibrator.fit_zero_grad(
            raw_s,
            bin_tp,
            branch_name=b_name,
            a_grid=cfg.calib_a_grid,
            b_steps=cfg.calib_b_steps,
        )

    # Softmax temperature gating with smoothing prior epsilon_0
    tau = max(1e-4, float(cfg.tau_gate))
    eps0 = float(cfg.prior_epsilon)
    logits = np.array([(loo_ap[b] + eps0) / tau for b in branches], dtype=np.float64)
    logits -= logits.max()
    exps = np.exp(logits)
    probs = exps / np.maximum(exps.sum(), 1e-12)
    weights = {b: float(p) for b, p in zip(branches, probs)}

    return LOOGateResult(
        weights=weights,
        loo_ap=loo_ap,
        calibrators=calibrators,
        loo_mode_used=loo_mode,
        per_class_ap=per_class_ap,
    )


def reliability_weighted_box_fusion(
    branch_dets: Dict[str, BranchDetections],
    weights: Dict[str, float],
    calibrators: Optional[Dict[str, MonotonicCalibrator]] = None,
    iou_thr: float = 0.55,
    score_floor: float = 0.001,
    topk: int = 150,
) -> Dict[str, np.ndarray]:
    """Reliability-Weighted Boxes Fusion (R-WBF) across heterogeneous evidence branches.

    Returns a dictionary containing fused boxes, fused scores, category_ids, and
    per-branch calibrated scores (`branch_scores`: dict[branch -> np.ndarray]) needed
    downstream by U-Judge to compute cross-modal disagreement |s_T - s_P|!
    """
    branch_names = sorted(branch_dets.keys())
    weight_sum = sum(max(0.0, float(weights.get(b, 0.0))) for b in branch_names)
    if weight_sum <= 1e-8:
        norm_weights = {b: 1.0 / max(1, len(branch_names)) for b in branch_names}
    else:
        norm_weights = {b: max(0.0, float(weights.get(b, 0.0))) / weight_sum for b in branch_names}

    # Collect calibrated candidate pool grouped by class
    by_class: Dict[int, List[Tuple[np.ndarray, float, float, str]]] = {}
    for b_name in branch_names:
        det = branch_dets[b_name]
        w_b = norm_weights[b_name]
        if len(det.scores) == 0 or w_b <= 0.0:
            continue
        cal_fn = calibrators.get(b_name) if calibrators else None
        cal_scores = cal_fn(det.scores) if cal_fn is not None else np.clip(det.scores, 0.0, 1.0)
        for box, sc, cid in zip(det.boxes_xyxy, cal_scores.tolist(), det.category_ids.tolist()):
            if sc < score_floor:
                continue
            by_class.setdefault(int(cid), []).append((box.astype(np.float32), float(sc), float(w_b), b_name))

    fused_boxes: List[np.ndarray] = []
    fused_scores: List[float] = []
    fused_cids: List[int] = []
    per_branch_track: Dict[str, List[float]] = {b: [] for b in branch_names}

    for cid, items in sorted(by_class.items()):
        # Sort descending by weighted contribution (w_b * s_b)
        items.sort(key=lambda t: t[1] * t[2], reverse=True)
        clusters: List[Dict[str, object]] = []

        for box, sc, w_b, b_name in items:
            best_c_idx = -1
            best_iou = iou_thr
            if clusters:
                c_boxes = np.stack([c["weighted_box"] for c in clusters], axis=0)
                ious = box_iou_matrix(box[None, :], c_boxes)[0]
                cand = int(np.argmax(ious))
                if float(ious[cand]) >= best_iou:
                    best_iou = float(ious[cand])
                    best_c_idx = cand

            if best_c_idx < 0:
                clusters.append(
                    {
                        "boxes": [box],
                        "box_weights": [sc * w_b],
                        "weighted_box": box.copy(),
                        "branch_best": {b_name: sc},
                    }
                )
            else:
                c = clusters[best_c_idx]
                c["boxes"].append(box)
                c["box_weights"].append(sc * w_b)
                bw = np.asarray(c["box_weights"], dtype=np.float32)
                bs = np.stack(c["boxes"], axis=0)
                c["weighted_box"] = (bs * bw[:, None]).sum(axis=0) / max(float(bw.sum()), 1e-8)
                prev = c["branch_best"].get(b_name, 0.0)
                if sc > prev:
                    c["branch_best"][b_name] = sc

        for c in clusters:
            branch_best: Dict[str, float] = c["branch_best"]  # type: ignore[assignment]
            # Reliability-weighted fused confidence: sum_{m} w_m * s_m (missing branch contributes 0)
            score_fused = sum(norm_weights[b] * branch_best.get(b, 0.0) for b in branch_names)
            fused_boxes.append(c["weighted_box"])  # type: ignore[arg-type]
            fused_scores.append(float(np.clip(score_fused, 0.0, 1.0)))
            fused_cids.append(int(cid))
            for b in branch_names:
                per_branch_track[b].append(float(branch_best.get(b, 0.0)))

    if not fused_boxes:
        return {
            "boxes_xyxy": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "category_ids": np.zeros((0,), dtype=np.int64),
            "branch_scores": {b: np.zeros((0,), dtype=np.float32) for b in branch_names},
        }

    boxes_arr = np.stack(fused_boxes, axis=0).astype(np.float32)
    scores_arr = np.asarray(fused_scores, dtype=np.float32)
    cids_arr = np.asarray(fused_cids, dtype=np.int64)
    branch_arrs = {b: np.asarray(v, dtype=np.float32) for b, v in per_branch_track.items()}

    order = np.argsort(-scores_arr)[: max(1, int(topk))]
    return {
        "boxes_xyxy": boxes_arr[order],
        "scores": scores_arr[order],
        "category_ids": cids_arr[order],
        "branch_scores": {b: arr[order] for b, arr in branch_arrs.items()},
    }


class PriMPEntropyGate:
    """Faithful implementation of PriMP (KBS 2026) single-box entropy-margin gating.

    Matches `external/PriMP/groundingdino/tools/eval_proto_branch.py` lines 556-576 verbatim:
        gap = top1(softmax(proto_logits / tau)) - top2(...)
        unc = binary_entropy(p_txt) / log(2)
        lam_eff = lam * sigmoid(gap_beta * (gap - gap_thr)) * unc
        p_mix = (1 - lam_eff) * p_txt + lam_eff * sigmoid(proto_logit_c)
    """

    def __init__(
        self,
        lam: float = 0.30,
        tau: float = 0.07,
        gap_thr: float = 0.10,
        gap_beta: float = 10.0,
    ) -> None:
        self.lam = float(lam)
        self.tau = float(tau)
        self.gap_thr = float(gap_thr)
        self.gap_beta = float(gap_beta)

    def fuse_box_scores(
        self,
        p_txt: np.ndarray,
        proto_cosine_all: np.ndarray,
        assigned_cols: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Fuse text probabilities with prototype similarities via PriMP's exact gate.

        Returns:
            mixed_probs [N], diagnostics dict (`lam_eff`, `text_unc`, `proto_gap`, `p_proto`)
        """
        p_t = np.clip(np.asarray(p_txt, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        cos_all = np.asarray(proto_cosine_all, dtype=np.float64)
        cols = np.asarray(assigned_cols, dtype=np.int64)
        n, c = cos_all.shape

        proto_logits = cos_all / max(1e-6, self.tau)
        # Softmax across classes for prototype margin gap
        shifted = proto_logits - proto_logits.max(axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs_proto_cls = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12)

        if c >= 2:
            part = np.partition(probs_proto_cls, -2, axis=1)
            gap = np.maximum(0.0, part[:, -1] - part[:, -2])
        else:
            gap = np.ones((n,), dtype=np.float64)

        ent = -(p_t * np.log(p_t) + (1.0 - p_t) * np.log(1.0 - p_t))
        unc = ent / math.log(2.0)
        lam_eff = self.lam * sigmoid_np(self.gap_beta * (gap - self.gap_thr)) * unc

        assigned_logits = proto_logits[np.arange(n), cols]
        p_proto = np.clip(sigmoid_np(assigned_logits), 1e-5, 1.0 - 1e-5)
        mix_prob = np.clip((1.0 - lam_eff) * p_t + lam_eff * p_proto, 1e-5, 1.0 - 1e-5)

        return mix_prob.astype(np.float32), {
            "lam_eff": lam_eff.astype(np.float32),
            "text_unc": unc.astype(np.float32),
            "proto_gap": gap.astype(np.float32),
            "p_proto": p_proto.astype(np.float32),
        }

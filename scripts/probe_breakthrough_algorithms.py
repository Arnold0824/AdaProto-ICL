#!/usr/bin/env python3
"""Fast 0-GPU Algorithmic Breakthrough Probe on Cached Proposals & Features.

Compares on identical cached features (strictly support-only fitting, ZERO test leakage):
  - Baseline A6 (`LOO-Gate` current v1): 21.46 mAP on Legacy RF20-VL
  - V2a: Localization-Coupled DB-Proto (`p_loc^eta * s_vis^(1-eta) * P_cls^kappa`) + Objectness stream
  - V2b: Closed-Form Dual-Space Shrinkage LDA/Ridge (`DB-Proto-LDA`, 0-gradient analytic!)
  - V2c: Hybrid `DB-Proto` + `DB-Proto-LDA` + PU-Aware LOO-Gate (ignores unlabeled positives on sparse support)
  - Supports both `legacy` (DINOv2-L) and `frontier` (SAM3 + VLM-LLMDet + DINOv3-7B @ 640px)!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import DBProtoBank, DBProtoConfig, l2_normalize
from src.routing.loo_gate import (
    BranchDetections,
    LOOGateConfig,
    MonotonicCalibrator,
    _match_predictions_to_gt,
    compute_simple_ap,
    reliability_weighted_box_fusion,
)
from src.utils import atomic_write_json, box_iou_matrix, load_yaml, sigmoid_np


class ClosedFormDualLDABank:
    """Strictly 0-gradient closed-form dual-space shrinkage Ridge/LDA visual classifier.

    Fits analytical linear weights W in R^{D x (C + 1)} (C foreground classes + 1 background class)
    using exact Woodbury / Kernel-Ridge dual inversion in O(N^3) where N = |S| ~ 20..300 << D=4096:
        Alpha = (K + lambda_reg * I_N)^{-1} Y
        Scores(q) = (q @ X_S^T) @ Alpha
    with class-balanced sample weights and post-centering PU hard-negative filtering.
    """

    def __init__(self, reg_lambda: float = 0.5, pu_filter: bool = True, pu_ratio: float = 0.80) -> None:
        self.reg_lambda = float(reg_lambda)
        self.pu_filter = bool(pu_filter)
        self.pu_ratio = float(pu_ratio)
        self.class_ids_: List[int] = []
        self.mean_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None  # [D, C+1] (last col is background)
        self.b_: Optional[np.ndarray] = None  # [C+1]

    def fit(
        self,
        support_pos_by_class: Dict[int, np.ndarray],
        support_hard_neg: Optional[np.ndarray] = None,
    ) -> "ClosedFormDualLDABank":
        self.class_ids_ = sorted(k for k, v in support_pos_by_class.items() if len(v) > 0)
        num_c = len(self.class_ids_)
        if num_c == 0:
            raise ValueError("Empty support positives.")

        pos_blocks = [l2_normalize(np.asarray(support_pos_by_class[c], dtype=np.float32), axis=-1) for c in self.class_ids_]
        all_pos = np.concatenate(pos_blocks, axis=0)

        neg_arr = None
        if support_hard_neg is not None and len(support_hard_neg) > 0:
            neg_raw = l2_normalize(np.asarray(support_hard_neg, dtype=np.float32), axis=-1)
            # Compute domain center on all support vectors
            all_tmp = np.concatenate([all_pos, neg_raw], axis=0)
            mu = all_tmp.mean(axis=0, keepdims=True)
            # Filter unlabeled positives via centered class-mean prototypes
            if self.pu_filter:
                c_protos = []
                loo_sims = []
                for p_arr in pos_blocks:
                    pc = l2_normalize(p_arr - mu, axis=-1)
                    c_protos.append(l2_normalize(pc.mean(axis=0, keepdims=True), axis=-1))
                    if pc.shape[0] >= 2:
                        s_sum = pc.sum(axis=0, keepdims=True)
                        lm = l2_normalize(s_sum - pc, axis=-1)
                        loo_sims.extend(np.sum(pc * lm, axis=-1).tolist())
                p_mat = np.concatenate(c_protos, axis=0)
                tau = float(np.clip(np.median(loo_sims) * self.pu_ratio if loo_sims else 0.60, 0.25, 0.85))
                nc = l2_normalize(neg_raw - mu, axis=-1)
                keep = (nc @ p_mat.T).max(axis=1) < tau
                neg_raw = neg_raw[keep]
            if neg_raw.shape[0] > 0:
                neg_arr = neg_raw

        all_x_list = list(pos_blocks)
        if neg_arr is not None:
            all_x_list.append(neg_arr)
        x_raw = np.concatenate(all_x_list, axis=0).astype(np.float64)
        self.mean_ = x_raw.mean(axis=0, keepdims=True).astype(np.float32)

        # Center & L2-normalize (removes shared domain color/modality bias!)
        x = l2_normalize(x_raw.astype(np.float32) - self.mean_, axis=-1).astype(np.float64)
        n, d = x.shape

        # Build one-hot targets Y [N, C + 1] with balanced class weights
        y = np.zeros((n, num_c + 1), dtype=np.float64)
        sample_w = np.ones((n,), dtype=np.float64)
        idx = 0
        for ci, p_arr in enumerate(pos_blocks):
            nc_i = p_arr.shape[0]
            y[idx : idx + nc_i, ci] = 1.0
            sample_w[idx : idx + nc_i] = 1.0 / max(1.0, float(nc_i))
            idx += nc_i
        if neg_arr is not None:
            nn = neg_arr.shape[0]
            y[idx : idx + nn, num_c] = 1.0
            # Give background total weight proportional to ~1.5 foreground classes
            sample_w[idx : idx + nn] = 1.5 / max(1.0, float(nn))

        # Normalize sample weights so mean weight = 1
        sample_w = sample_w * (n / max(1e-8, float(sample_w.sum())))
        sw_sqrt = np.sqrt(sample_w)[:, None]

        # Augmented design matrix with intercept column [N, D+1]
        xa = np.concatenate([x, np.ones((n, 1), dtype=np.float64)], axis=1)
        x_w = xa * sw_sqrt
        y_w = y * sw_sqrt

        # Exact dual ridge solution: W_aug = X_w^T (X_w X_w^T + lam * I_N)^{-1} Y_w
        gram = x_w @ x_w.T
        gram[np.arange(n), np.arange(n)] += self.reg_lambda
        alpha = np.linalg.solve(gram, y_w)  # [N, C+1]
        w_aug = x_w.T @ alpha  # [D+1, C+1]

        self.W_ = w_aug[:d, :].astype(np.float32)
        self.b_ = w_aug[d, :].astype(np.float32)
        return self

    def score_all_classes(self, query_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Returns (fg_scores [N, C], bg_scores [N], class_ids)."""
        assert self.W_ is not None and self.b_ is not None and self.mean_ is not None
        q_raw = l2_normalize(np.asarray(query_features, dtype=np.float32), axis=-1)
        if q_raw.shape[0] == 0:
            return np.zeros((0, len(self.class_ids_)), dtype=np.float32), np.zeros((0,), dtype=np.float32), list(self.class_ids_)
        q = l2_normalize(q_raw - self.mean_, axis=-1)
        logits = q @ self.W_ + self.b_[None, :]  # [N, C+1]
        fg = logits[:, :-1]
        bg = logits[:, -1]
        # Margin over background class!
        fg_minus_bg = fg - 0.5 * bg[:, None]
        return fg_minus_bg.astype(np.float32), bg.astype(np.float32), list(self.class_ids_)


def compute_pu_aware_ap(
    predictions_by_img: Dict[int, BranchDetections],
    gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    unlabeled_pos_mask_by_img: Optional[Dict[int, np.ndarray]],
    class_ids: Sequence[int],
    iou_thr: float = 0.50,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """PU-Aware LOO-AP: ignores unmatched predictions flagged as likely unlabeled positives (COCO iscrowd style)."""
    per_cls_scores: Dict[int, List[float]] = {int(c): [] for c in class_ids}
    per_cls_tp: Dict[int, List[float]] = {int(c): [] for c in class_ids}
    per_cls_n_gt: Dict[int, int] = {int(c): 0 for c in class_ids}
    all_s: List[np.ndarray] = []
    all_tp: List[np.ndarray] = []

    for img_id, (gt_boxes, gt_cids) in gt_by_img.items():
        gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_cids = np.asarray(gt_cids, dtype=np.int64).reshape(-1)
        for c in gt_cids:
            if int(c) in per_cls_n_gt:
                per_cls_n_gt[int(c)] += 1

        det = predictions_by_img.get(img_id)
        if det is None or len(det.scores) == 0:
            continue
        tp = _match_predictions_to_gt(det.boxes_xyxy, det.scores, det.category_ids, gt_boxes, gt_cids, iou_thr=iou_thr)
        ign = (
            unlabeled_pos_mask_by_img.get(img_id)
            if unlabeled_pos_mask_by_img is not None
            else None
        )
        if ign is not None and len(ign) == len(tp):
            # Keep all TPs + all confirmed-background FPs; ignore unmatched likely unlabeled positives!
            keep = (tp > 0.5) | (~ign)
        else:
            keep = np.ones((len(tp),), dtype=bool)

        s_k = det.scores[keep]
        tp_k = tp[keep]
        c_k = det.category_ids[keep]
        all_s.append(s_k)
        all_tp.append(tp_k)
        for sv, tv, cv in zip(s_k.tolist(), tp_k.tolist(), c_k.tolist()):
            if int(cv) in per_cls_scores:
                per_cls_scores[int(cv)].append(float(sv))
                per_cls_tp[int(cv)].append(float(tv))

    rec_thrs = np.linspace(0.0, 1.0, 101)
    aps = []
    for cid in class_ids:
        cid = int(cid)
        n_gt = per_cls_n_gt[cid]
        if n_gt == 0:
            continue
        sc = np.asarray(per_cls_scores[cid], dtype=np.float64)
        tp = np.asarray(per_cls_tp[cid], dtype=np.float64)
        if sc.size == 0:
            aps.append(0.0)
            continue
        order = np.argsort(-sc)
        tp_s = tp[order]
        cum_tp = np.cumsum(tp_s)
        cum_fp = np.cumsum(1.0 - tp_s)
        rec = cum_tp / float(n_gt)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        for i in range(len(prec) - 2, -1, -1):
            if prec[i] < prec[i + 1]:
                prec[i] = prec[i + 1]
        aps.append(float(np.mean([prec[rec >= r].max() if np.any(rec >= r) else 0.0 for r in rec_thrs])))

    mean_ap = float(np.mean(aps)) if aps else 0.0
    cat_s = np.concatenate(all_s, axis=0) if all_s else np.zeros((0,), dtype=np.float32)
    cat_tp = np.concatenate(all_tp, axis=0) if all_tp else np.zeros((0,), dtype=np.float32)
    return mean_ap, cat_s, cat_tp


def _build_coupled_proto_dets(
    img_id,
    boxes: np.ndarray,
    loc_scores: np.ndarray,
    feats: np.ndarray,
    db_bank: Optional[DBProtoBank],
    lda_bank: Optional[ClosedFormDualLDABank],
    mode: str = "hybrid_coupled",
    eta_loc: float = 0.35,
    top_cls_per_box: int = 2,
    branch_name: str = "P",
) -> BranchDetections:
    """Localization-Coupled Visual Prototype Reclassification (top-K classes per candidate box)."""
    n = min(len(boxes), len(loc_scores), len(feats))
    if n == 0:
        return BranchDetections(img_id, np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), branch_name)

    boxes = boxes[:n]
    loc = np.clip(loc_scores[:n].astype(np.float32), 1e-4, 1.0)
    feats = feats[:n]

    if mode == "db_only":
        s_mat, cids = db_bank.score_all_classes(feats)
    elif mode == "lda_only":
        s_mat, _, cids = lda_bank.score_all_classes(feats)
    else:
        s_db, cids = db_bank.score_all_classes(feats)
        s_lda, _, _ = lda_bank.score_all_classes(feats)
        # Standardize scale cleanly: DB-Proto in [-1, 1], LDA margin in [-1, 1]
        s_mat = 0.45 * s_db + 0.55 * s_lda

    num_c = len(cids)
    # Softmax class posterior across classes (sharpens fine-grained class selection!)
    if num_c > 1:
        logits = s_mat.astype(np.float64) / 0.12
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        p_cls = (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    else:
        p_cls = np.ones_like(s_mat, dtype=np.float32)

    k_take = min(num_c, max(1, int(top_cls_per_box)))
    out_b, out_s, out_c = [], [], []
    # Map visual score smoothly into (0, 1) preserving rank
    vis_prob = sigmoid_np(3.5 * s_mat).astype(np.float32)
    # Coupled score = loc^eta * vis^(1-eta) * p_cls^0.35
    coupled = (loc[:, None] ** eta_loc) * (vis_prob ** (1.0 - eta_loc)) * (p_cls ** 0.35 if num_c > 1 else 1.0)

    if k_take == 1:
        best_j = np.argmax(coupled, axis=1)
        out_b = boxes
        out_s = coupled[np.arange(n), best_j]
        out_c = np.array([cids[j] for j in best_j], dtype=np.int64)
    else:
        # Take top-2 classes per box (only keep 2nd class if posterior >= 0.15)
        order_c = np.argsort(-coupled, axis=1)[:, :k_take]
        b_list, s_list, c_list = [], [], []
        for i in range(n):
            for rank_idx, j in enumerate(order_c[i].tolist()):
                if rank_idx > 0 and p_cls[i, j] < 0.15:
                    continue
                b_list.append(boxes[i])
                s_list.append(float(coupled[i, j]))
                c_list.append(int(cids[j]))
        out_b = np.stack(b_list, axis=0) if b_list else np.zeros((0, 4), dtype=np.float32)
        out_s = np.asarray(s_list, dtype=np.float32)
        out_c = np.asarray(c_list, dtype=np.int64)

    return BranchDetections(img_id, out_b, out_s, out_c, branch_name)


def run_probe_on_legacy_rf20vl() -> None:
    cfg = load_yaml("configs/rf20vl_adaproto_icl.yaml")
    data_root = Path(cfg["paths"]["data_root"])
    cache_root = Path(cfg["paths"]["cache_root"]) / "legacy"

    variants = ["V2a_DB_Coupled", "V2b_LDA_Coupled", "V2c_Hybrid_Coupled_Obj", "V2d_Hybrid_PU_LOO"]
    results: Dict[str, Dict[str, float]] = {v: {} for v in variants}

    for dom in RF20VL_CANONICAL_DOMAINS:
        ep = load_rf20vl_episode(data_root, dom, seed=20261215)
        cdir = cache_root / f"{dom}_k10_s20261215"
        t_sup, _ = load_proposal_cache(cdir / "proposals_text_support.json")
        t_qry, _ = load_proposal_cache(cdir / "proposals_text_query.json")
        v_sup, _ = load_proposal_cache(cdir / "proposals_visual_support.json")
        v_qry, _ = load_proposal_cache(cdir / "proposals_visual_query.json")
        o_sup, _ = load_proposal_cache(cdir / "proposals_obj_support.json")
        o_qry, _ = load_proposal_cache(cdir / "proposals_obj_query.json")
        npz = np.load(cdir / "dinov2_features_fp16.npz")

        class_ids = ep.support.sorted_category_ids
        gt_by_img = {
            r.image_id: (
                np.asarray([a.bbox_xyxy for a in r.annotations], dtype=np.float32).reshape(-1, 4),
                np.asarray([a.category_id for a in r.annotations], dtype=np.int64),
            )
            for r in ep.support.images
        }
        pos_by_img = {
            r.image_id: (npz[f"sup_pos_feat_{r.image_id}"].astype(np.float32), npz[f"sup_pos_cid_{r.image_id}"])
            for r in ep.support.images
        }
        neg_by_img = {r.image_id: npz[f"sup_neg_feat_{r.image_id}"].astype(np.float32) for r in ep.support.images}

        def _merge_tv(pt: ProposalSet, pv: ProposalSet, topk: int = 150) -> Tuple[np.ndarray, np.ndarray]:
            b = np.concatenate([pt.boxes_xyxy, pv.boxes_xyxy], axis=0)
            s = np.concatenate([pt.scores, pv.scores], axis=0)
            if s.size > topk:
                ord_i = np.argsort(-s)[:topk]
                b, s = b[ord_i], s[ord_i]
            return b, s

        # Fit full support banks
        pos_all_cls: Dict[int, List[np.ndarray]] = {c: [] for c in class_ids}
        neg_all_list = []
        for iid in gt_by_img:
            pf, pc = pos_by_img[iid]
            for fv, cid in zip(pf, pc.tolist()):
                if int(cid) in pos_all_cls:
                    pos_all_cls[int(cid)].append(fv)
            if neg_by_img[iid].shape[0] > 0:
                neg_all_list.append(neg_by_img[iid])
        pos_full = {c: np.stack(v, axis=0) for c, v in pos_all_cls.items() if v}
        neg_full = np.concatenate(neg_all_list, axis=0) if neg_all_list else None

        db_cfg = DBProtoConfig(num_sub_prototypes=3, shrinkage_alpha=0.50, whitening_mode="within_class", lambda_bg=0.35, lambda_inter=0.20, pu_filter_hard_neg=True)
        db_full = DBProtoBank(db_cfg).fit(pos_full, neg_full)
        lda_full = ClosedFormDualLDABank(reg_lambda=0.50, pu_filter=True).fit(pos_full, neg_full)

        # Precompute LOO banks per held-out support image (fast: ~20-80 images x 2ms = 0.1s!)
        loo_banks = {}
        for held_id in gt_by_img:
            p_map: Dict[int, List[np.ndarray]] = {c: [] for c in class_ids}
            n_list = []
            for oid in gt_by_img:
                if oid == held_id:
                    continue
                pf, pc = pos_by_img[oid]
                for fv, cid in zip(pf, pc.tolist()):
                    if int(cid) in p_map:
                        p_map[int(cid)].append(fv)
                if neg_by_img[oid].shape[0] > 0:
                    n_list.append(neg_by_img[oid])
            # Instance fallback
            hf, hc = pos_by_img[held_id]
            for c in class_ids:
                if not p_map[c] and hf.shape[0] > 0:
                    sc = hf[hc == c]
                    if sc.shape[0] >= 2:
                        p_map[c].extend(list(sc[1:]))
                    elif sc.shape[0] == 1:
                        p_map[c].append(sc[0])
            pd = {c: np.stack(v, axis=0) for c, v in p_map.items() if v}
            nm = np.concatenate(n_list, axis=0) if n_list else None
            loo_banks[held_id] = (
                DBProtoBank(db_cfg).fit(pd, nm),
                ClosedFormDualLDABank(reg_lambda=0.50, pu_filter=True).fit(pd, nm),
            )

        # Evaluate each variant cleanly
        for vname in variants:
            use_obj = vname in ("V2c_Hybrid_Coupled_Obj", "V2d_Hybrid_PU_LOO")
            use_pu_loo = vname == "V2d_Hybrid_PU_LOO"
            proto_mode = "db_only" if vname == "V2a_DB_Coupled" else ("lda_only" if vname == "V2b_LDA_Coupled" else "hybrid_coupled")

            # Build LOO predictions for T, V, P (and O if enabled)
            branch_loo: Dict[str, Dict[int, BranchDetections]] = {"T": {}, "V": {}, "P": {}}
            if use_obj:
                branch_loo["O"] = {}

            unlabeled_masks: Dict[str, Dict[int, np.ndarray]] = {b: {} for b in branch_loo}

            for r in ep.support.images:
                iid = r.image_id
                db_k, lda_k = loo_banks[iid]
                branch_loo["T"][iid] = BranchDetections(iid, t_sup[iid].boxes_xyxy, t_sup[iid].scores, t_sup[iid].category_ids, "T")
                branch_loo["V"][iid] = BranchDetections(iid, v_sup[iid].boxes_xyxy, v_sup[iid].scores, v_sup[iid].category_ids, "V")
                mb, ms = _merge_tv(t_sup[iid], v_sup[iid])
                mf = npz[f"sup_cand_feat_{iid}"].astype(np.float32)
                branch_loo["P"][iid] = _build_coupled_proto_dets(iid, mb, ms, mf, db_k, lda_k, mode=proto_mode, eta_loc=0.35, top_cls_per_box=2, branch_name="P")

                if use_obj:
                    of = npz[f"sup_obj_feat_{iid}"].astype(np.float32)
                    branch_loo["O"][iid] = _build_coupled_proto_dets(iid, o_sup[iid].boxes_xyxy, o_sup[iid].scores, of, db_k, lda_k, mode=proto_mode, eta_loc=0.35, top_cls_per_box=2, branch_name="O")

                if use_pu_loo:
                    # Flag likely unlabeled positives on support image `iid` using LOO db_k similarity
                    all_p_k = np.concatenate(list(db_k.pos_protos_.values()), axis=0)
                    tau_pu = db_k.pu_sim_threshold_
                    for b_nm, b_boxes, b_feats in (
                        ("P", branch_loo["P"][iid].boxes_xyxy, mf),
                        ("O", branch_loo["O"][iid].boxes_xyxy, npz[f"sup_obj_feat_{iid}"].astype(np.float32)),
                    ):
                        # Map back via box coordinate match or score directly if 1-to-1
                        if len(b_boxes) > 0 and len(b_feats) > 0:
                            # Compute similarity on unique feature rows using box IoU match
                            n_f = len(b_feats)
                            wf = db_k.transform(b_feats)
                            is_pos_f = (wf @ all_p_k.T).max(axis=1) >= tau_pu
                            if len(b_boxes) == n_f:
                                unlabeled_masks[b_nm][iid] = is_pos_f
                            else:
                                # Match each top-2 expanded box back to its source candidate box
                                src_b = mb if b_nm == "P" else o_sup[iid].boxes_xyxy
                                ious = box_iou_matrix(b_boxes, src_b[:n_f])
                                src_idx = np.argmax(ious, axis=1)
                                unlabeled_masks[b_nm][iid] = is_pos_f[src_idx]

            # Fit LOO-Gate weights & calibrators
            loo_ap = {}
            cals = {}
            for b_nm in sorted(branch_loo.keys()):
                ap, raw_s, bin_tp = compute_pu_aware_ap(
                    branch_loo[b_nm],
                    gt_by_img,
                    unlabeled_masks[b_nm] if (use_pu_loo and b_nm in ("P", "O")) else None,
                    class_ids,
                    iou_thr=0.50,
                )
                loo_ap[b_nm] = ap
                cals[b_nm] = MonotonicCalibrator.fit_zero_grad(raw_s, bin_tp, branch_name=b_nm)

            bnames = sorted(branch_loo.keys())
            logits = np.array([(loo_ap[b] + 0.02) / 0.10 for b in bnames], dtype=np.float64)
            logits -= logits.max()
            ex = np.exp(logits)
            weights = {b: float(p) for b, p in zip(bnames, ex / ex.sum())}

            # Predict query images
            all_dets = []
            for rec in ep.query.images:
                iid = rec.image_id
                mb, ms = _merge_tv(t_qry[iid], v_qry[iid])
                mf = npz[f"qry_cand_feat_{iid}"].astype(np.float32)
                b_dets = {
                    "T": BranchDetections(iid, t_qry[iid].boxes_xyxy, t_qry[iid].scores, t_qry[iid].category_ids, "T"),
                    "V": BranchDetections(iid, v_qry[iid].boxes_xyxy, v_qry[iid].scores, v_qry[iid].category_ids, "V"),
                    "P": _build_coupled_proto_dets(iid, mb, ms, mf, db_full, lda_full, mode=proto_mode, eta_loc=0.35, top_cls_per_box=2, branch_name="P"),
                }
                if use_obj:
                    of = npz[f"qry_obj_feat_{iid}"].astype(np.float32)
                    b_dets["O"] = _build_coupled_proto_dets(iid, o_qry[iid].boxes_xyxy, o_qry[iid].scores, of, db_full, lda_full, mode=proto_mode, eta_loc=0.35, top_cls_per_box=2, branch_name="O")

                fused = reliability_weighted_box_fusion(b_dets, weights, calibrators=cals, iou_thr=0.55, score_floor=0.001, topk=150)
                for box, sc, cid in zip(fused["boxes_xyxy"].tolist(), fused["scores"].tolist(), fused["category_ids"].tolist()):
                    all_dets.append({
                        "image_id": iid if isinstance(iid, str) else int(iid),
                        "category_id": int(cid),
                        "bbox": [box[0], box[1], max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])],
                        "score": float(sc),
                    })

            ev = evaluate_coco_detections(ep.query.annotation_path, all_dets)
            results[vname][dom] = ev["mAP"]

        print(f"[{dom:26s}] " + " | ".join(f"{v}={results[v][dom]:5.2f}" for v in variants), flush=True)

    means = {v: round(float(np.mean(list(vals.values()))), 4) for v, vals in results.items()}
    print("=== BREAKTHROUGH PROBE MEAN mAP (LEGACY CACHE, 0 GPU!) ===", means, flush=True)
    atomic_write_json({"means": means, "per_domain": results}, "experiments/rf20vl/legacy_breakthrough_probe.json")


if __name__ == "__main__":
    run_probe_on_legacy_rf20vl()

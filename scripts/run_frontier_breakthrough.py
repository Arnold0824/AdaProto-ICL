#!/usr/bin/env python3
"""Stage F3: Tier-Frontier Multi-Stream Breakthrough Engine (0-GPU / Multi-Core CPU).

Fuses all 9 clean, uncontaminated evidence streams over 4096-D DINOv3-7B representations strictly
using 10-shot support-only fitting (ZERO test leakage, ZERO neural gradients):
  - Native semantic/visual streams: `S_cls` (SAM3-VLM), `T_raw` (LLMDet-Raw), `T_vlm` (LLMDet-VLM), `V_owl` (OWLv2 GT-Box)
  - Pooling-Matched Dual Prototype Banks (Fisher Within-Class Whitened DB-Proto + Closed-Form Dual LDA + PU Guard):
      * Mask-to-Mask Bank (`sup_pos_feat` with SAM3 GT masks): `P_sam_cls`, `P_sam_sup`
      * Box-to-Box Bank (`sup_pos_box_feat` without masks):    `P_t_raw`, `P_t_vlm`, `P_owl_obj`
  - Support-LOO adaptive prototype mode selection (`db_only` / `hybrid_coupled` / `lda_only`) + PU-Aware LOO-Gate
    + Monotonic 0-Grad Calibration + Reliability-Weighted Box Fusion (R-WBF).
  - Saves `frontier_f3_fused_dets.json` per domain for Stage F4 Dual-A100 `U-Judge`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import DBProtoBank, DBProtoConfig
from src.routing.loo_gate import (
    BranchDetections,
    MonotonicCalibrator,
    reliability_weighted_box_fusion,
)
from src.utils import atomic_write_json, box_iou_matrix, clip_boxes_xyxy, load_yaml
from scripts.probe_breakthrough_algorithms import (
    ClosedFormDualLDABank,
    _build_coupled_proto_dets,
    compute_pu_aware_ap,
)


def _apply_box_margin_shift(boxes: np.ndarray, delta: np.ndarray, width: float, height: float) -> np.ndarray:
    """Apply 4-edge normalized margin calibration (dx1, dy1, dx2, dy2) to xyxy boxes."""
    if len(boxes) == 0 or float(np.abs(delta).max()) <= 1e-6:
        return boxes
    b = np.asarray(boxes, dtype=np.float32)
    w = np.maximum(1.0, b[:, 2] - b[:, 0])
    h = np.maximum(1.0, b[:, 3] - b[:, 1])
    out = b.copy()
    out[:, 0] += float(delta[0]) * w
    out[:, 1] += float(delta[1]) * h
    out[:, 2] += float(delta[2]) * w
    out[:, 3] += float(delta[3]) * h
    cx = 0.5 * (out[:, 0] + out[:, 2])
    cy = 0.5 * (out[:, 1] + out[:, 3])
    nw = np.maximum(2.0, out[:, 2] - out[:, 0])
    nh = np.maximum(2.0, out[:, 3] - out[:, 1])
    out[:, 0] = cx - 0.5 * nw
    out[:, 2] = cx + 0.5 * nw
    out[:, 1] = cy - 0.5 * nh
    out[:, 3] = cy + 0.5 * nh
    return clip_boxes_xyxy(out, float(width), float(height))


def _fit_support_loo_bma(
    sup_images,
    props_by_img: Dict[int, ProposalSet],
    iou_match_thr: float = 0.35,
    shrink_n0: float = 6.0,
    min_loo_diou: float = 0.010,
) -> Tuple[np.ndarray, float, Dict[int, np.ndarray]]:
    """Closed-form 0-grad Support-Calibrated Box Margin Alignment (S-BMA) with strict OOF-LOO IoU gating.

    Estimates normalized 4-edge systematic annotation offset strictly from K-shot support GT pairs
    with James-Stein shrinkage toward 0, and activates ONLY when Leave-One-Image-Out support mean
    matched-pair IoU strictly improves by >= min_loo_diou (ZERO test leakage, ZERO gradients).
    Returns (delta_full_for_query, loo_diou, oof_delta_by_sup_img_id).
    """
    per_img_pairs = []
    per_img_ids: List[int] = []
    for r in sup_images:
        gt_b = np.asarray([a.bbox_xyxy for a in r.annotations], dtype=np.float32).reshape(-1, 4)
        p = props_by_img.get(r.image_id)
        if len(gt_b) == 0 or p is None or len(p.boxes_xyxy) == 0:
            continue
        ious = box_iou_matrix(gt_b, p.boxes_xyxy)
        pairs = []
        for gi in range(len(gt_b)):
            bi = int(np.argmax(ious[gi]))
            iou_v = float(ious[gi, bi])
            if iou_v >= iou_match_thr:
                pb = p.boxes_xyxy[bi]
                gb = gt_b[gi]
                pw = max(1.0, float(pb[2] - pb[0]))
                ph = max(1.0, float(pb[3] - pb[1]))
                res = np.array(
                    [(gb[0] - pb[0]) / pw, (gb[1] - pb[1]) / ph, (gb[2] - pb[2]) / pw, (gb[3] - pb[3]) / ph],
                    dtype=np.float64,
                )
                pairs.append((pb, gb, res, float(r.width), float(r.height), iou_v))
        if pairs:
            per_img_pairs.append(pairs)
            per_img_ids.append(r.image_id)

    all_res = [x[2] for ps_i in per_img_pairs for x in ps_i]
    n_m = len(all_res)
    if n_m < 6 or len(per_img_pairs) < 3:
        return np.zeros(4, dtype=np.float64), 0.0, {}

    # Strict LOO (or 10-fold CV for large support sets) matched-pair IoU verification
    n_imgs = len(per_img_pairs)
    orig_ious: List[float] = []
    new_ious: List[float] = []
    oof_deltas: Dict[int, np.ndarray] = {}
    folds = [[i] for i in range(n_imgs)] if n_imgs <= 40 else [list(range(k, n_imgs, 10)) for k in range(10)]
    for hold_idxs in folds:
        hold_set = set(hold_idxs)
        tr = [x[2] for j, ps_j in enumerate(per_img_pairs) if j not in hold_set for x in ps_j]
        if len(tr) < 4:
            continue
        arr = np.asarray(tr, dtype=np.float64)
        sh = len(tr) / (len(tr) + shrink_n0)
        d_k = np.clip(np.median(arr, axis=0) * sh, -0.35, 0.35)
        for hi in hold_idxs:
            oof_deltas[per_img_ids[hi]] = d_k
            for pb, gb, _, W, H, iou0 in per_img_pairs[hi]:
                pb1 = _apply_box_margin_shift(pb[None, :], d_k, W, H)[0]
                ix1 = max(float(pb1[0]), float(gb[0])); iy1 = max(float(pb1[1]), float(gb[1]))
                ix2 = min(float(pb1[2]), float(gb[2])); iy2 = min(float(pb1[3]), float(gb[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                a1 = max(1e-6, float(pb1[2] - pb1[0]) * float(pb1[3] - pb1[1]))
                a2 = max(1e-6, float(gb[2] - gb[0]) * float(gb[3] - gb[1]))
                orig_ious.append(iou0)
                new_ious.append(inter / (a1 + a2 - inter + 1e-6))

    loo_diou = float(np.mean(new_ious) - np.mean(orig_ious)) if orig_ious else 0.0
    if loo_diou < min_loo_diou:
        return np.zeros(4, dtype=np.float64), loo_diou, {}

    arr_full = np.asarray(all_res, dtype=np.float64)
    sh_full = n_m / (n_m + shrink_n0)
    delta = np.clip(np.median(arr_full, axis=0) * sh_full, -0.35, 0.35)
    return delta, loo_diou, oof_deltas


def _apply_bma_to_props(
    records,
    props_by_img: Dict[int, ProposalSet],
    delta: np.ndarray,
    oof_deltas: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[int, ProposalSet]:
    if float(np.abs(delta).max()) <= 1e-6 and not oof_deltas:
        return props_by_img
    wh_map = {r.image_id: (float(r.width), float(r.height)) for r in records}
    out: Dict[int, ProposalSet] = {}
    for iid, p in props_by_img.items():
        W, H = wh_map.get(iid, (10000.0, 10000.0))
        d_use = oof_deltas.get(iid, delta) if oof_deltas is not None else delta
        out[iid] = ProposalSet(
            iid,
            _apply_box_margin_shift(p.boxes_xyxy, d_use, W, H),
            p.scores,
            p.category_ids,
            p.source_engine,
        )
    return out


def nms_numpy(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.55) -> np.ndarray:
    """Fast pure-NumPy greedy NMS returning kept indices sorted by descending score."""
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)
    b = np.asarray(boxes_xyxy, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-s)
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= float(iou_threshold)]
    return np.asarray(keep, dtype=np.int64)


def _nms_branch_dets(det: BranchDetections, iou_thr: float = 0.55, topk: int = 150) -> BranchDetections:
    """Apply per-class NMS to eliminate duplicate-box FPs after prototype reclassification."""
    if len(det.scores) <= 1:
        return det
    keep_all = []
    for cid in np.unique(det.category_ids):
        idx = np.where(det.category_ids == cid)[0]
        if idx.size == 1:
            keep_all.append(idx)
            continue
        k = nms_numpy(det.boxes_xyxy[idx], det.scores[idx], iou_threshold=iou_thr)
        keep_all.append(idx[k])
    keep = np.concatenate(keep_all, axis=0)
    order = keep[np.argsort(-det.scores[keep])[:topk]]
    return BranchDetections(
        image_id=det.image_id,
        boxes_xyxy=det.boxes_xyxy[order],
        scores=det.scores[order],
        category_ids=det.category_ids[order],
        branch_name=det.branch_name,
    )


def _dedup_stream_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    feats: np.ndarray,
    iou_thr: float = 0.65,
    topk: int = 180,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-agnostic NMS deduplication on raw proposals before prototype reclassification."""
    n = min(len(boxes), len(scores), len(feats))
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0, 1), dtype=np.float32)
    b, s, f = boxes[:n], scores[:n], feats[:n].astype(np.float32)
    keep = nms_numpy(b, s, iou_threshold=iou_thr)[:topk]
    return b[keep], s[keep], f[keep]


def _fit_dual_banks(
    pos_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    neg_by_img: Dict[int, np.ndarray],
    class_ids: List[int],
    db_cfg: DBProtoConfig,
    reg_lambda: float,
    held_out_ids: Optional[set] = None,
) -> Tuple[DBProtoBank, ClosedFormDualLDABank]:
    p_map: Dict[int, List[np.ndarray]] = {c: [] for c in class_ids}
    n_list = []
    for oid, (pf, pc) in pos_by_img.items():
        if held_out_ids is not None and oid in held_out_ids:
            continue
        for fv, cid in zip(pf, pc.tolist()):
            if int(cid) in p_map:
                p_map[int(cid)].append(fv)
        if neg_by_img[oid].shape[0] > 0:
            n_list.append(neg_by_img[oid])
    if held_out_ids:
        for c in class_ids:
            if not p_map[c]:
                for hid in held_out_ids:
                    hf, hc = pos_by_img[hid]
                    if hf.shape[0] > 0:
                        sc = hf[hc == c]
                        if sc.shape[0] >= 2:
                            p_map[c].extend(list(sc[1:]))
                        elif sc.shape[0] == 1:
                            p_map[c].append(sc[0])
    pd = {c: np.stack(v, axis=0) for c, v in p_map.items() if v}
    nm = np.concatenate(n_list, axis=0) if n_list else None
    return (
        DBProtoBank(db_cfg).fit(pd, nm),
        ClosedFormDualLDABank(reg_lambda=reg_lambda, pu_filter=db_cfg.pu_filter_hard_neg).fit(pd, nm),
    )


def _build_oof_banks(
    sup_ids: List[int],
    pos_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    neg_by_img: Dict[int, np.ndarray],
    class_ids: List[int],
    db_cfg: DBProtoConfig,
    reg_lambda: float,
    max_loo_images: int = 40,
    n_cv_folds: int = 10,
) -> Dict[int, Tuple[DBProtoBank, ClosedFormDualLDABank]]:
    """Strict out-of-fold support banks: exact LOO for N<=40, stratified K=10-fold CV for N>40 (20x faster!)."""
    out: Dict[int, Tuple[DBProtoBank, ClosedFormDualLDABank]] = {}
    if len(sup_ids) <= max_loo_images:
        for hid in sup_ids:
            out[hid] = _fit_dual_banks(pos_by_img, neg_by_img, class_ids, db_cfg, reg_lambda, held_out_ids={hid})
    else:
        for k in range(n_cv_folds):
            fold_ids = set(sup_ids[k::n_cv_folds])
            bank_k = _fit_dual_banks(pos_by_img, neg_by_img, class_ids, db_cfg, reg_lambda, held_out_ids=fold_ids)
            for hid in fold_ids:
                out[hid] = bank_k
    return out


def _process_single_domain(job: dict) -> Optional[Tuple[str, dict]]:
    dom: str = job["dom"]
    benchmark: str = job["benchmark"]
    data_root = Path(job["data_root"])
    f_root = Path(job["f_root"])
    l_root = Path(job["l_root"])
    dinov3_variant: str = job["dinov3_variant"]
    dinov3_size: int = job["dinov3_size"]
    shot: int = job["shot"]
    seed: int = job["seed"]
    eta_loc: float = job["eta_loc"]
    tau_gate: float = job["tau_gate"]
    reg_lambda: float = job["reg_lambda"]
    save_fused: bool = job["save_fused"]
    stage_tag: str = str(job.get("stage_tag", "f3"))
    ablate_mode: str = str(job.get("ablate_mode", "normal"))

    fdir = f_root / f"{dom}_k{shot}_s{seed}"
    ldir = l_root / f"{dom}_k{shot}_s{seed}"
    feat_path = fdir / f"dinov3_{dinov3_variant}_{dinov3_size}_fp16.npz"
    if not feat_path.is_file():
        print(f"[SKIP] Missing Frontier DINOv3 cache for {dom}: {feat_path}", flush=True)
        return None

    dt0 = time.time()
    ep = (
        load_rf20vl_episode(data_root, dom, seed=seed)
        if benchmark == "rf20vl"
        else load_cdfsod_episode(data_root, dom, shot=shot, seed=seed)
    )
    class_ids = ep.support.sorted_category_ids
    npz = np.load(feat_path)

    # Load all cached proposal streams (strictly separated support vs query)
    t_vlm_s, _ = load_proposal_cache(fdir / "proposals_llmdet_vlm_support.json")
    t_vlm_q, _ = load_proposal_cache(fdir / "proposals_llmdet_vlm_query.json")
    sam_c_s, _ = load_proposal_cache(fdir / "proposals_sam3_cls_support.json")
    sam_c_q, _ = load_proposal_cache(fdir / "proposals_sam3_cls_query.json")
    sam_u_s, _ = load_proposal_cache(fdir / "proposals_sam3_super_support.json")
    sam_u_q, _ = load_proposal_cache(fdir / "proposals_sam3_super_query.json")

    q0_id = ep.query.images[0].image_id
    has_t_raw = (ldir / "proposals_text_query.json").is_file() and f"qry_t_raw_feat_{q0_id}" in npz
    has_owl = (ldir / "proposals_visual_query.json").is_file() and f"qry_owl_v_feat_{q0_id}" in npz
    t_raw_s, _ = load_proposal_cache(ldir / "proposals_text_support.json") if has_t_raw else ({}, {})
    t_raw_q, _ = load_proposal_cache(ldir / "proposals_text_query.json") if has_t_raw else ({}, {})
    owl_v_s, _ = load_proposal_cache(ldir / "proposals_visual_support.json") if has_owl else ({}, {})
    owl_v_q, _ = load_proposal_cache(ldir / "proposals_visual_query.json") if has_owl else ({}, {})
    owl_o_s, _ = load_proposal_cache(ldir / "proposals_obj_support.json") if has_owl else ({}, {})
    owl_o_q, _ = load_proposal_cache(ldir / "proposals_obj_query.json") if has_owl else ({}, {})

    gt_by_img = {
        r.image_id: (
            np.asarray([a.bbox_xyxy for a in r.annotations], dtype=np.float32).reshape(-1, 4),
            np.asarray([a.category_id for a in r.annotations], dtype=np.int64),
        )
        for r in ep.support.images
    }
    # Pooling-Matched Support Positive Banks: Mask-pooled for SAM3 streams, Box-pooled for box-only streams!
    pos_mask_by_img = {
        r.image_id: (npz[f"sup_pos_feat_{r.image_id}"].astype(np.float32), npz[f"sup_pos_cid_{r.image_id}"])
        for r in ep.support.images
    }
    has_box_bank = f"sup_pos_box_feat_{ep.support.images[0].image_id}" in npz
    pos_box_by_img = (
        {
            r.image_id: (npz[f"sup_pos_box_feat_{r.image_id}"].astype(np.float32), npz[f"sup_pos_cid_{r.image_id}"])
            for r in ep.support.images
        }
        if has_box_bank
        else pos_mask_by_img
    )
    neg_by_img = {r.image_id: npz[f"sup_neg_feat_{r.image_id}"].astype(np.float32) for r in ep.support.images}

    if ablate_mode == "no_mask_purify":
        pos_mask_by_img = pos_box_by_img

    db_cfg = DBProtoConfig(
        num_sub_prototypes=3,
        shrinkage_alpha=0.50,
        whitening_mode="within_class",
        lambda_bg=0.35,
        lambda_inter=0.20,
        pu_filter_hard_neg=(ablate_mode != "no_pu_mask"),
    )
    disable_rescue = (ablate_mode == "pure_9stream")
    has_dense = (not disable_rescue) and (fdir / "proposals_dense_proto_query.json").is_file() and (fdir / "proposals_dense_proto_support.json").is_file()
    dense_s, _ = load_proposal_cache(fdir / "proposals_dense_proto_support.json") if has_dense else ({}, {})
    dense_q, _ = load_proposal_cache(fdir / "proposals_dense_proto_query.json") if has_dense else ({}, {})
    has_dense_snap = (not disable_rescue) and (fdir / "proposals_dense_proto_snap_query.json").is_file() and (fdir / "proposals_dense_proto_snap_support.json").is_file()
    dense_snap_s, _ = load_proposal_cache(fdir / "proposals_dense_proto_snap_support.json") if has_dense_snap else ({}, {})
    dense_snap_q, _ = load_proposal_cache(fdir / "proposals_dense_proto_snap_query.json") if has_dense_snap else ({}, {})

    zoom_path = fdir / "dinov3_cropzoom_224_fp16.npz"
    # Strict Nyquist support-only threshold: only enable 224px Crop-Zoom when median support GT area < 0.025 (<40 patches)
    sup_area_ratios = [
        max(1.0, (a.bbox_xyxy[2] - a.bbox_xyxy[0]) * (a.bbox_xyxy[3] - a.bbox_xyxy[1])) / max(1.0, float(r.width * r.height))
        for r in ep.support.images
        for a in r.annotations
    ]
    med_sup_area = float(np.median(sup_area_ratios)) if sup_area_ratios else 1.0
    has_zoom = (not disable_rescue) and zoom_path.is_file() and (med_sup_area < 0.025)
    zoom_npz = np.load(zoom_path) if has_zoom else None

    sahi_path = fdir / "dinov3_sahi_feats_fp16.npz"
    has_sahi = (
        (not disable_rescue)
        and sahi_path.is_file()
        and (fdir / "proposals_sahi_llmdet_query.json").is_file()
        and (fdir / "proposals_sahi_sam3_cls_query.json").is_file()
    )
    sahi_npz = np.load(sahi_path) if has_sahi else None
    sahi_tl_s, _ = load_proposal_cache(fdir / "proposals_sahi_llmdet_support.json") if has_sahi else ({}, {})
    sahi_tl_q, _ = load_proposal_cache(fdir / "proposals_sahi_llmdet_query.json") if has_sahi else ({}, {})
    sahi_sc_s, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_cls_support.json") if has_sahi else ({}, {})
    sahi_sc_q, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_cls_query.json") if has_sahi else ({}, {})
    sahi_su_s, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_sup_support.json") if has_sahi else ({}, {})
    sahi_su_q, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_sup_query.json") if has_sahi else ({}, {})

    # Per-Branch S-BMA FIRST (aligns heterogeneous SAM3/LLMDet/OWLv2 boxes into target annotation frame before R-WBF!)
    bma_log: Dict[str, List[float]] = {}
    bma_mode = "none" if disable_rescue else str(job.get("bma_mode", "both"))
    if bma_mode in ("per_branch", "both"):
        def _calib_stream(tag: str, ps_map: Dict[int, ProposalSet], pq_map: Dict[int, ProposalSet]):
            if not ps_map:
                return ps_map, pq_map
            d_full, d_iou, d_oof = _fit_support_loo_bma(ep.support.images, ps_map, min_loo_diou=0.010)
            if float(np.abs(d_full).max()) > 1e-6:
                bma_log[tag] = [round(float(x), 3) for x in d_full] + [round(float(d_iou), 4)]
                return _apply_bma_to_props(ep.support.images, ps_map, d_full, oof_deltas=d_oof), _apply_bma_to_props(ep.query.images, pq_map, d_full)
            return ps_map, pq_map

        t_vlm_s, t_vlm_q = _calib_stream("t_vlm", t_vlm_s, t_vlm_q)
        sam_c_s, sam_c_q = _calib_stream("sam_c", sam_c_s, sam_c_q)
        sam_u_s, sam_u_q = _calib_stream("sam_u", sam_u_s, sam_u_q)
        if has_t_raw:
            t_raw_s, t_raw_q = _calib_stream("t_raw", t_raw_s, t_raw_q)
        if has_owl:
            owl_v_s, owl_v_q = _calib_stream("owl_v", owl_v_s, owl_v_q)
            owl_o_s, owl_o_q = _calib_stream("owl_o", owl_o_s, owl_o_q)
        if has_dense:
            dense_s, dense_q = _calib_stream("dense", dense_s, dense_q)
        if has_dense_snap:
            dense_snap_s, dense_snap_q = _calib_stream("dense_snap", dense_snap_s, dense_snap_q)
        if has_sahi:
            sahi_tl_s, sahi_tl_q = _calib_stream("sahi_tl", sahi_tl_s, sahi_tl_q)
            sahi_sc_s, sahi_sc_q = _calib_stream("sahi_sc", sahi_sc_s, sahi_sc_q)
            sahi_su_s, sahi_su_q = _calib_stream("sahi_su", sahi_su_s, sahi_su_q)

    sup_ids = [r.image_id for r in ep.support.images]
    db_m_full, lda_m_full = _fit_dual_banks(pos_mask_by_img, neg_by_img, class_ids, db_cfg, reg_lambda)
    db_b_full, lda_b_full = (
        _fit_dual_banks(pos_box_by_img, neg_by_img, class_ids, db_cfg, reg_lambda)
        if has_box_bank
        else (db_m_full, lda_m_full)
    )
    loo_m_banks = _build_oof_banks(sup_ids, pos_mask_by_img, neg_by_img, class_ids, db_cfg, reg_lambda)
    loo_b_banks = (
        _build_oof_banks(sup_ids, pos_box_by_img, neg_by_img, class_ids, db_cfg, reg_lambda)
        if has_box_bank
        else loo_m_banks
    )

    if has_zoom and zoom_npz is not None:
        pos_z_by_img = {
            r.image_id: (zoom_npz[f"sup_pos_zoom_{r.image_id}"].astype(np.float32), zoom_npz[f"sup_pos_cid_{r.image_id}"])
            for r in ep.support.images
        }
        neg_z_by_img = {r.image_id: zoom_npz[f"sup_neg_zoom_{r.image_id}"].astype(np.float32) for r in ep.support.images}
        db_z_full, lda_z_full = _fit_dual_banks(pos_z_by_img, neg_z_by_img, class_ids, db_cfg, reg_lambda)
        loo_z_banks = _build_oof_banks(sup_ids, pos_z_by_img, neg_z_by_img, class_ids, db_cfg, reg_lambda)
    else:
        db_z_full, lda_z_full, loo_z_banks = None, None, {}

    # All clean, uncontaminated evidence branches (including optional F3.5 D_proto & P_zoom!)
    branch_names = ["S_cls", "T_vlm", "P_sam_cls", "P_sam_sup", "P_t_vlm"]
    if has_t_raw:
        branch_names.extend(["T_raw", "P_t_raw"])
    if has_owl:
        branch_names.extend(["V_owl", "P_owl_obj"])
    if has_dense:
        branch_names.append("D_proto")
    if has_dense_snap:
        branch_names.append("D_snap")
    if has_zoom:
        branch_names.append("P_zoom")
    if has_sahi:
        branch_names.extend(["T_sahi", "S_sahi", "P_sahi_txt", "P_sahi_samc", "P_sahi_sams"])

    # Support-LOO adaptive prototype classifier mode selection (zero test leakage!)
    best_proto_mode = "db_only" if ablate_mode == "no_dual_lda" else "hybrid_coupled"
    best_mode_ap = -1.0
    cand_modes = ("db_only",) if ablate_mode == "no_dual_lda" else ("hybrid_coupled", "db_only", "lda_only")
    for cand_mode in cand_modes:
        cand_loo = {}
        for r in ep.support.images:
            iid = r.image_id
            db_k, lda_k = loo_m_banks[iid]
            sc_b, sc_s, sc_f = _dedup_stream_boxes(
                sam_c_s[iid].boxes_xyxy, sam_c_s[iid].scores, npz[f"sup_sam_cls_feat_{iid}"], iou_thr=0.65
            )
            cand_loo[iid] = _nms_branch_dets(
                _build_coupled_proto_dets(
                    iid, sc_b, sc_s, sc_f, db_k, lda_k,
                    mode=cand_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sam_cls",
                ),
                iou_thr=0.55,
            )
        ap_m, _, _ = compute_pu_aware_ap(cand_loo, gt_by_img, None, class_ids, iou_thr=0.50)
        if ap_m > best_mode_ap + 1e-4:
            best_mode_ap = ap_m
            best_proto_mode = cand_mode

    branch_loo: Dict[str, Dict[int, BranchDetections]] = {b: {} for b in branch_names}
    unlabeled_masks: Dict[str, Dict[int, np.ndarray]] = {b: {} for b in branch_names}

    for r in ep.support.images:
        iid = r.image_id
        db_mk, lda_mk = loo_m_banks[iid]
        db_bk, lda_bk = loo_b_banks[iid]

        branch_loo["S_cls"][iid] = BranchDetections(iid, sam_c_s[iid].boxes_xyxy, sam_c_s[iid].scores, sam_c_s[iid].category_ids, "S_cls")
        branch_loo["T_vlm"][iid] = BranchDetections(iid, t_vlm_s[iid].boxes_xyxy, t_vlm_s[iid].scores, t_vlm_s[iid].category_ids, "T_vlm")
        if has_t_raw:
            branch_loo["T_raw"][iid] = BranchDetections(iid, t_raw_s[iid].boxes_xyxy, t_raw_s[iid].scores, t_raw_s[iid].category_ids, "T_raw")
        if has_owl:
            branch_loo["V_owl"][iid] = BranchDetections(iid, owl_v_s[iid].boxes_xyxy, owl_v_s[iid].scores, owl_v_s[iid].category_ids, "V_owl")

        sc_b, sc_s, sc_f = _dedup_stream_boxes(sam_c_s[iid].boxes_xyxy, sam_c_s[iid].scores, npz[f"sup_sam_cls_feat_{iid}"], iou_thr=0.65)
        su_b, su_s, su_f = _dedup_stream_boxes(sam_u_s[iid].boxes_xyxy, sam_u_s[iid].scores, npz[f"sup_sam_sup_feat_{iid}"], iou_thr=0.65)
        tv_b, tv_s, tv_f = _dedup_stream_boxes(t_vlm_s[iid].boxes_xyxy, t_vlm_s[iid].scores, npz[f"sup_t_vlm_feat_{iid}"], iou_thr=0.65)

        branch_loo["P_sam_cls"][iid] = _nms_branch_dets(
            _build_coupled_proto_dets(iid, sc_b, sc_s, sc_f, db_mk, lda_mk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sam_cls"),
            iou_thr=0.55,
        )
        branch_loo["P_sam_sup"][iid] = _nms_branch_dets(
            _build_coupled_proto_dets(iid, su_b, su_s, su_f, db_mk, lda_mk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sam_sup"),
            iou_thr=0.55,
        )
        branch_loo["P_t_vlm"][iid] = _nms_branch_dets(
            _build_coupled_proto_dets(iid, tv_b, tv_s, tv_f, db_bk, lda_bk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_t_vlm"),
            iou_thr=0.55,
        )
        pu_pairs = [
            ("P_sam_cls", sc_b, sc_f, db_mk),
            ("P_sam_sup", su_b, su_f, db_mk),
            ("P_t_vlm", tv_b, tv_f, db_bk),
        ]
        if has_t_raw:
            tr_b, tr_s, tr_f = _dedup_stream_boxes(t_raw_s[iid].boxes_xyxy, t_raw_s[iid].scores, npz[f"sup_t_raw_feat_{iid}"], iou_thr=0.65)
            branch_loo["P_t_raw"][iid] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, tr_b, tr_s, tr_f, db_bk, lda_bk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_t_raw"),
                iou_thr=0.55,
            )
            pu_pairs.append(("P_t_raw", tr_b, tr_f, db_bk))
        if has_owl:
            oo_b, oo_s, oo_f = _dedup_stream_boxes(owl_o_s[iid].boxes_xyxy, owl_o_s[iid].scores, npz[f"sup_owl_o_feat_{iid}"], iou_thr=0.65)
            branch_loo["P_owl_obj"][iid] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, oo_b, oo_s, oo_f, db_bk, lda_bk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_owl_obj"),
                iou_thr=0.55,
            )
            pu_pairs.append(("P_owl_obj", oo_b, oo_f, db_bk))
        if has_dense and iid in dense_s:
            branch_loo["D_proto"][iid] = BranchDetections(iid, dense_s[iid].boxes_xyxy, dense_s[iid].scores, dense_s[iid].category_ids, "D_proto")
        if has_dense_snap and iid in dense_snap_s:
            branch_loo["D_snap"][iid] = BranchDetections(iid, dense_snap_s[iid].boxes_xyxy, dense_snap_s[iid].scores, dense_snap_s[iid].category_ids, "D_snap")
        if has_zoom and zoom_npz is not None and f"sup_cand_zoom_{iid}" in zoom_npz:
            db_zk, lda_zk = loo_z_banks[iid]
            zb = zoom_npz[f"sup_cand_boxes_{iid}"].astype(np.float32)
            zs = zoom_npz[f"sup_cand_scores_{iid}"].astype(np.float32)
            zf = zoom_npz[f"sup_cand_zoom_{iid}"].astype(np.float32)
            branch_loo["P_zoom"][iid] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, zb, zs, zf, db_zk, lda_zk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_zoom"),
                iou_thr=0.55,
            )
            pu_pairs.append(("P_zoom", zb, zf, db_zk))
        if has_sahi and sahi_npz is not None:
            branch_loo["T_sahi"][iid] = BranchDetections(iid, sahi_tl_s[iid].boxes_xyxy, sahi_tl_s[iid].scores, sahi_tl_s[iid].category_ids, "T_sahi")
            branch_loo["S_sahi"][iid] = BranchDetections(iid, sahi_sc_s[iid].boxes_xyxy, sahi_sc_s[iid].scores, sahi_sc_s[iid].category_ids, "S_sahi")
            stl_b, stl_s, stl_f = _dedup_stream_boxes(sahi_tl_s[iid].boxes_xyxy, sahi_tl_s[iid].scores, sahi_npz[f"sup_sahi_txt_{iid}"], iou_thr=0.65, topk=250)
            ssc_b, ssc_s, ssc_f = _dedup_stream_boxes(sahi_sc_s[iid].boxes_xyxy, sahi_sc_s[iid].scores, sahi_npz[f"sup_sahi_samc_{iid}"], iou_thr=0.65, topk=250)
            ssu_b, ssu_s, ssu_f = _dedup_stream_boxes(sahi_su_s[iid].boxes_xyxy, sahi_su_s[iid].scores, sahi_npz[f"sup_sahi_sams_{iid}"], iou_thr=0.65, topk=250)
            branch_loo["P_sahi_txt"][iid] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, stl_b, stl_s, stl_f, db_bk, lda_bk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sahi_txt"),
                iou_thr=0.55, topk=250,
            )
            branch_loo["P_sahi_samc"][iid] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, ssc_b, ssc_s, ssc_f, db_bk, lda_bk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sahi_samc"),
                iou_thr=0.55, topk=250,
            )
            branch_loo["P_sahi_sams"][iid] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, ssu_b, ssu_s, ssu_f, db_bk, lda_bk, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sahi_sams"),
                iou_thr=0.55, topk=250,
            )
            pu_pairs.extend([("P_sahi_txt", stl_b, stl_f, db_bk), ("P_sahi_samc", ssc_b, ssc_f, db_bk), ("P_sahi_sams", ssu_b, ssu_f, db_bk)])

        for b_nm, src_b, src_f, db_ref in pu_pairs:
            det_b = branch_loo[b_nm][iid].boxes_xyxy
            if len(det_b) > 0 and len(src_f) > 0:
                all_p_k = np.concatenate(list(db_ref.pos_protos_.values()), axis=0)
                n_f = min(len(src_b), len(src_f))
                wf = db_ref.transform(src_f[:n_f])
                is_pos_f = (wf @ all_p_k.T).max(axis=1) >= db_ref.pu_sim_threshold_
                ious = box_iou_matrix(det_b, src_b[:n_f])
                unlabeled_masks[b_nm][iid] = is_pos_f[np.argmax(ious, axis=1)]

    # Fit PU-Aware LOO-Gate weights & 0-grad monotonic calibrators
    loo_ap: Dict[str, float] = {}
    cals: Dict[str, MonotonicCalibrator] = {}
    disable_pu_loo = ablate_mode in ("no_pu_mask", "no_pu_loo_only")
    for b_nm in sorted(branch_names):
        ap, raw_s, bin_tp = compute_pu_aware_ap(
            branch_loo[b_nm],
            gt_by_img,
            None if disable_pu_loo else (unlabeled_masks[b_nm] if b_nm.startswith("P_") else None),
            class_ids,
            iou_thr=0.50,
        )
        loo_ap[b_nm] = float(ap)
        cals[b_nm] = MonotonicCalibrator.fit_zero_grad(raw_s, bin_tp, branch_name=b_nm)

    # Zero-leakage Detector-Blind Rescue Guard: when ALL native detector streams are blind on support
    # (max raw detector LOO AP < 0.015, e.g., radiographic x-ray-id), activate D_proto's PU mask fairly
    # so detector-free dense prototype peaks aren't drowned out by random detector boxes!
    raw_det_keys = [k for k in ("S_cls", "T_raw", "T_vlm", "V_owl") if k in loo_ap]
    max_raw_det_loo = max((loo_ap[k] for k in raw_det_keys), default=1.0)
    if (ablate_mode != "no_pu_mask") and max_raw_det_loo < 0.015 and has_dense and "D_proto" in branch_loo:
        d_pu = {iid: branch_loo["D_proto"][iid].scores >= 0.72 for iid in branch_loo["D_proto"]}
        ap_d, rs_d, tp_d = compute_pu_aware_ap(branch_loo["D_proto"], gt_by_img, d_pu, class_ids, iou_thr=0.50)
        loo_ap["D_proto"] = float(ap_d)
        cals["D_proto"] = MonotonicCalibrator.fit_zero_grad(rs_d, tp_d, branch_name="D_proto")

    b_sorted = sorted(branch_names)
    if ablate_mode == "uniform_fusion":
        weights = {b: 1.0 / max(1, len(b_sorted)) for b in b_sorted}
    else:
        active_mask = np.array([loo_ap[b] > 1e-4 for b in b_sorted], dtype=bool)
        if not active_mask.any():
            active_mask[:] = True
        logits = np.array([(loo_ap[b] + 0.02) / max(1e-4, tau_gate) for b in b_sorted], dtype=np.float64)
        logits[~active_mask] = -1e9
        logits -= logits.max()
        ex = np.where(active_mask, np.exp(logits), 0.0)
        weights = {b: float(p) for b, p in zip(b_sorted, ex / max(ex.sum(), 1e-12))}

    # Residual Post-Fusion OOF-LOO S-BMA (activates ONLY if fused OOF boxes still have residual loo_dIoU >= 0.010!)
    post_bma_delta = np.zeros(4, dtype=np.float64)
    if bma_mode in ("post_fusion", "both"):
        fused_sup_props: Dict[int, ProposalSet] = {}
        for r in ep.support.images:
            iid = r.image_id
            b_sup = {b_nm: branch_loo[b_nm][iid] for b_nm in branch_names if iid in branch_loo[b_nm]}
            fs = reliability_weighted_box_fusion(
                b_sup, weights, calibrators=cals, iou_thr=0.55, score_floor=0.001, topk=150
            )
            fused_sup_props[iid] = ProposalSet(iid, fs["boxes_xyxy"], fs["scores"], fs["category_ids"], "fused_oof_sup")
        d_post, diou_post, _ = _fit_support_loo_bma(ep.support.images, fused_sup_props, min_loo_diou=0.010)
        if float(np.abs(d_post).max()) > 1e-6:
            post_bma_delta = d_post
            bma_log["post_fusion"] = [round(float(x), 3) for x in d_post] + [round(float(diou_post), 4)]

    # Fuse query images
    all_dets: List[dict] = []
    solo_dets: Dict[str, List[dict]] = {b: [] for b in branch_names}
    fused_for_judge: Dict[str, dict] = {}
    for rec in ep.query.images:
        iid = rec.image_id
        sc_b, sc_s, sc_f = _dedup_stream_boxes(sam_c_q[iid].boxes_xyxy, sam_c_q[iid].scores, npz[f"qry_sam_cls_feat_{iid}"], iou_thr=0.65)
        su_b, su_s, su_f = _dedup_stream_boxes(sam_u_q[iid].boxes_xyxy, sam_u_q[iid].scores, npz[f"qry_sam_sup_feat_{iid}"], iou_thr=0.65)
        tv_b, tv_s, tv_f = _dedup_stream_boxes(t_vlm_q[iid].boxes_xyxy, t_vlm_q[iid].scores, npz[f"qry_t_vlm_feat_{iid}"], iou_thr=0.65)

        b_dets: Dict[str, BranchDetections] = {
            "S_cls": BranchDetections(iid, sam_c_q[iid].boxes_xyxy, sam_c_q[iid].scores, sam_c_q[iid].category_ids, "S_cls"),
            "T_vlm": BranchDetections(iid, t_vlm_q[iid].boxes_xyxy, t_vlm_q[iid].scores, t_vlm_q[iid].category_ids, "T_vlm"),
            "P_sam_cls": _nms_branch_dets(
                _build_coupled_proto_dets(iid, sc_b, sc_s, sc_f, db_m_full, lda_m_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sam_cls"),
                iou_thr=0.55,
            ),
            "P_sam_sup": _nms_branch_dets(
                _build_coupled_proto_dets(iid, su_b, su_s, su_f, db_m_full, lda_m_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sam_sup"),
                iou_thr=0.55,
            ),
            "P_t_vlm": _nms_branch_dets(
                _build_coupled_proto_dets(iid, tv_b, tv_s, tv_f, db_b_full, lda_b_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_t_vlm"),
                iou_thr=0.55,
            ),
        }
        if has_t_raw:
            b_dets["T_raw"] = BranchDetections(iid, t_raw_q[iid].boxes_xyxy, t_raw_q[iid].scores, t_raw_q[iid].category_ids, "T_raw")
            tr_b, tr_s, tr_f = _dedup_stream_boxes(t_raw_q[iid].boxes_xyxy, t_raw_q[iid].scores, npz[f"qry_t_raw_feat_{iid}"], iou_thr=0.65)
            b_dets["P_t_raw"] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, tr_b, tr_s, tr_f, db_b_full, lda_b_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_t_raw"),
                iou_thr=0.55,
            )
        if has_owl:
            b_dets["V_owl"] = BranchDetections(iid, owl_v_q[iid].boxes_xyxy, owl_v_q[iid].scores, owl_v_q[iid].category_ids, "V_owl")
            oo_b, oo_s, oo_f = _dedup_stream_boxes(owl_o_q[iid].boxes_xyxy, owl_o_q[iid].scores, npz[f"qry_owl_o_feat_{iid}"], iou_thr=0.65)
            b_dets["P_owl_obj"] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, oo_b, oo_s, oo_f, db_b_full, lda_b_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_owl_obj"),
                iou_thr=0.55,
            )
        if has_dense and iid in dense_q:
            b_dets["D_proto"] = BranchDetections(iid, dense_q[iid].boxes_xyxy, dense_q[iid].scores, dense_q[iid].category_ids, "D_proto")
        if has_dense_snap and iid in dense_snap_q:
            b_dets["D_snap"] = BranchDetections(iid, dense_snap_q[iid].boxes_xyxy, dense_snap_q[iid].scores, dense_snap_q[iid].category_ids, "D_snap")
        if has_zoom and zoom_npz is not None and f"qry_cand_zoom_{iid}" in zoom_npz:
            zb = zoom_npz[f"qry_cand_boxes_{iid}"].astype(np.float32)
            zs = zoom_npz[f"qry_cand_scores_{iid}"].astype(np.float32)
            zf = zoom_npz[f"qry_cand_zoom_{iid}"].astype(np.float32)
            b_dets["P_zoom"] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, zb, zs, zf, db_z_full, lda_z_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_zoom"),
                iou_thr=0.55,
            )
        if has_sahi and sahi_npz is not None:
            b_dets["T_sahi"] = BranchDetections(iid, sahi_tl_q[iid].boxes_xyxy, sahi_tl_q[iid].scores, sahi_tl_q[iid].category_ids, "T_sahi")
            b_dets["S_sahi"] = BranchDetections(iid, sahi_sc_q[iid].boxes_xyxy, sahi_sc_q[iid].scores, sahi_sc_q[iid].category_ids, "S_sahi")
            stl_b, stl_s, stl_f = _dedup_stream_boxes(sahi_tl_q[iid].boxes_xyxy, sahi_tl_q[iid].scores, sahi_npz[f"qry_sahi_txt_{iid}"], iou_thr=0.65, topk=250)
            ssc_b, ssc_s, ssc_f = _dedup_stream_boxes(sahi_sc_q[iid].boxes_xyxy, sahi_sc_q[iid].scores, sahi_npz[f"qry_sahi_samc_{iid}"], iou_thr=0.65, topk=250)
            ssu_b, ssu_s, ssu_f = _dedup_stream_boxes(sahi_su_q[iid].boxes_xyxy, sahi_su_q[iid].scores, sahi_npz[f"qry_sahi_sams_{iid}"], iou_thr=0.65, topk=250)
            b_dets["P_sahi_txt"] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, stl_b, stl_s, stl_f, db_b_full, lda_b_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sahi_txt"),
                iou_thr=0.55, topk=250,
            )
            b_dets["P_sahi_samc"] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, ssc_b, ssc_s, ssc_f, db_b_full, lda_b_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sahi_samc"),
                iou_thr=0.55, topk=250,
            )
            b_dets["P_sahi_sams"] = _nms_branch_dets(
                _build_coupled_proto_dets(iid, ssu_b, ssu_s, ssu_f, db_b_full, lda_b_full, mode=best_proto_mode, eta_loc=eta_loc, top_cls_per_box=2, branch_name="P_sahi_sams"),
                iou_thr=0.55, topk=250,
            )

        clean_iid = iid if isinstance(iid, str) else int(iid)
        for b_nm, bd in b_dets.items():
            for box, sc, cid in zip(bd.boxes_xyxy.tolist(), bd.scores.tolist(), bd.category_ids.tolist()):
                if int(cid) >= 0:
                    solo_dets[b_nm].append(
                        {
                            "image_id": clean_iid,
                            "category_id": int(cid),
                            "bbox": [box[0], box[1], max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])],
                            "score": float(sc),
                        }
                    )

        fused = reliability_weighted_box_fusion(
            b_dets, weights, calibrators=cals, iou_thr=0.55, score_floor=0.001, topk=250 if has_sahi else 150
        )
        if float(np.abs(post_bma_delta).max()) > 1e-6 and len(fused["boxes_xyxy"]) > 0:
            fused["boxes_xyxy"] = _apply_box_margin_shift(fused["boxes_xyxy"], post_bma_delta, float(rec.width), float(rec.height))
        if save_fused:
            sem_keys = [k for k in ("S_cls", "T_vlm", "T_raw", "T_sahi", "S_sahi") if k in fused["branch_scores"]]
            vis_keys = [k for k in ("P_sam_cls", "P_sam_sup", "P_t_raw", "P_t_vlm", "P_owl_obj", "P_zoom", "D_proto", "D_snap", "P_sahi_txt", "P_sahi_samc", "P_sahi_sams", "V_owl") if k in fused["branch_scores"]]
            s_sem = np.max(np.stack([fused["branch_scores"][k] for k in sem_keys], axis=0), axis=0) if sem_keys and len(fused["scores"]) else np.zeros((0,))
            s_vis = np.max(np.stack([fused["branch_scores"][k] for k in vis_keys], axis=0), axis=0) if vis_keys and len(fused["scores"]) else np.zeros((0,))
            # Compute top-4 competing prototype classes per fused box for Stage F4 v2 Multi-Choice U-Judge!
            top_cids_out: List[List[int]] = []
            fb = fused["boxes_xyxy"]
            if len(fb) > 0 and len(class_ids) > 1:
                # Match each fused box to nearest cached candidate feature in union pool
                pool_b = [x for x in (sc_b, su_b, tv_b) if len(x) > 0]
                pool_f = [x for x in (sc_f, su_f, tv_f) if len(x) > 0]
                if has_t_raw and len(tr_b) > 0:
                    pool_b.append(tr_b); pool_f.append(tr_f)
                if has_owl and len(oo_b) > 0:
                    pool_b.append(oo_b); pool_f.append(oo_f)
                if pool_b:
                    pb_cat = np.concatenate(pool_b, axis=0)
                    pf_cat = np.concatenate(pool_f, axis=0)
                    ious_m = box_iou_matrix(fb, pb_cat)
                    best_f = pf_cat[np.argmax(ious_m, axis=1)]
                    s_db_q, c_ord = db_m_full.score_all_classes(best_f)
                    s_lda_q, _, _ = lda_m_full.score_all_classes(best_f)
                    s_comb = 0.5 * s_db_q + 0.5 * s_lda_q
                    k_top = min(4, len(c_ord))
                    for bi_idx in range(len(fb)):
                        ord_c = np.argsort(-s_comb[bi_idx])[:k_top]
                        top_cids_out.append([int(c_ord[j]) for j in ord_c])
                else:
                    top_cids_out = [[int(c)] for c in fused["category_ids"].tolist()]
            else:
                top_cids_out = [[int(c)] for c in fused["category_ids"].tolist()]

            fused_for_judge[str(iid)] = {
                "image_id": clean_iid,
                "boxes_xyxy": fused["boxes_xyxy"].tolist(),
                "scores": fused["scores"].tolist(),
                "category_ids": fused["category_ids"].tolist(),
                "s_sem": s_sem.tolist(),
                "s_vis": s_vis.tolist(),
                "top_cids": top_cids_out,
            }

        for box, sc, cid in zip(fused["boxes_xyxy"].tolist(), fused["scores"].tolist(), fused["category_ids"].tolist()):
            all_dets.append(
                {
                    "image_id": clean_iid,
                    "category_id": int(cid),
                    "bbox": [box[0], box[1], max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])],
                    "score": float(sc),
                }
            )

    if save_fused:
        fused_name = f"frontier_{stage_tag}_fused_dets.json" if stage_tag != "f3" else "frontier_f3_fused_dets.json"
        atomic_write_json(fused_for_judge, fdir / fused_name, indent=None)

    ev = evaluate_coco_detections(ep.query.annotation_path, all_dets)
    solo_map = {
        b_nm: evaluate_coco_detections(ep.query.annotation_path, solo_dets[b_nm])["mAP"]
        for b_nm in sorted(branch_names)
    }
    top_w = sorted(weights.items(), key=lambda kv: -kv[1])[:3]
    top_w_str = ", ".join(f"{k}:{v:.2f}" for k, v in top_w)
    dom_info = {
        "mAP": ev["mAP"],
        "AP50": ev["AP50"],
        "AP75": ev["AP75"],
        "AR100": ev["AR100"],
        "proto_mode": best_proto_mode,
        "bma": bma_log,
        "solo_mAP": solo_map,
        "loo_ap": {k: round(v, 4) for k, v in loo_ap.items()},
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "elapsed_s": round(time.time() - dt0, 1),
    }
    print(
        f"[FRONTIER F3] {dom:26s}: mAP={ev['mAP']:5.2f} (S_cls={solo_map.get('S_cls',0):5.2f}, "
        f"P_sc={solo_map.get('P_sam_cls',0):5.2f}, P_su={solo_map.get('P_sam_sup',0):5.2f}, "
        f"P_tr={solo_map.get('P_t_raw',0):5.2f}, P_oo={solo_map.get('P_owl_obj',0):5.2f}) | mode={best_proto_mode[:3]} | topW=[{top_w_str}] ({time.time()-dt0:.1f}s)",
        flush=True,
    )
    return dom, dom_info


def run_frontier_f3(
    benchmark: str = "rf20vl",
    dinov3_variant: str = "vit7b16",
    dinov3_size: int = 640,
    shot: int = 10,
    seed: int = 20261215,
    eta_loc: float = 0.35,
    tau_gate: float = 0.08,
    reg_lambda: float = 0.50,
    save_fused: bool = True,
    workers: int = 4,
    stage_tag: str = "f3",
    domains_filter: str = "",
    bma_mode: str = "both",
    ablate_mode: str = "normal",
) -> dict:
    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    data_root = str(Path(cfg["paths"]["data_root"]))
    f_root = str(Path(cfg["paths"]["cache_root"]) / f"frontier_{dinov3_variant}")
    l_root = str(Path(cfg["paths"]["cache_root"]) / "legacy")
    all_doms = list(RF20VL_CANONICAL_DOMAINS if benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)
    if domains_filter.strip():
        want = [x.strip() for x in domains_filter.split(",") if x.strip()]
        domains = [d for d in all_doms if d in want]
    else:
        domains = all_doms

    t_all = time.time()
    jobs = [
        {
            "dom": dom,
            "benchmark": benchmark,
            "data_root": data_root,
            "f_root": f_root,
            "l_root": l_root,
            "dinov3_variant": dinov3_variant,
            "dinov3_size": dinov3_size,
            "shot": shot,
            "seed": seed,
            "eta_loc": eta_loc,
            "tau_gate": tau_gate,
            "reg_lambda": reg_lambda,
            "save_fused": save_fused,
            "stage_tag": stage_tag,
            "bma_mode": bma_mode,
            "ablate_mode": ablate_mode,
        }
        for dom in domains
    ]

    per_domain_summary: Dict[str, dict] = {}
    if workers <= 1:
        for j in jobs:
            res = _process_single_domain(j)
            if res is not None:
                per_domain_summary[res[0]] = res[1]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_process_single_domain, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    per_domain_summary[res[0]] = res[1]

    # Canonical domain order
    per_domain_ordered = {d: per_domain_summary[d] for d in domains if d in per_domain_summary}
    mean_map = round(float(np.mean([v["mAP"] for v in per_domain_ordered.values()])), 4) if per_domain_ordered else 0.0
    mean_ap50 = round(float(np.mean([v["AP50"] for v in per_domain_ordered.values()])), 4) if per_domain_ordered else 0.0
    mean_ap75 = round(float(np.mean([v["AP75"] for v in per_domain_ordered.values()])), 4) if per_domain_ordered else 0.0
    out = {
        "benchmark": benchmark,
        "dinov3_variant": dinov3_variant,
        "dinov3_size": dinov3_size,
        "n_domains": len(per_domain_ordered),
        "mean_mAP": mean_map,
        "mean_AP50": mean_ap50,
        "mean_AP75": mean_ap75,
        "total_elapsed_s": round(time.time() - t_all, 1),
        "per_domain": per_domain_ordered,
    }
    out_path = Path(cfg["paths"]["output_root"]) / f"frontier_{stage_tag}_{dinov3_variant}_k{shot}_s{seed}.json"
    if not domains_filter.strip():
        atomic_write_json(out, out_path)
    print(
        f"=== FRONTIER {stage_tag.upper()} ({len(per_domain_ordered)} domains) MEAN: mAP={mean_map:.2f} | AP50={mean_ap50:.2f} | AP75={mean_ap75:.2f} ({time.time()-t_all:.1f}s) ===",
        flush=True,
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--dinov3_size", type=int, default=640)
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--eta_loc", type=float, default=0.35)
    ap.add_argument("--tau_gate", type=float, default=0.08)
    ap.add_argument("--reg_lambda", type=float, default=0.50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stage_tag", default="f3")
    ap.add_argument("--domains", default="")
    ap.add_argument("--bma_mode", choices=["none", "per_branch", "post_fusion", "both"], default="both")
    ap.add_argument(
        "--ablate_mode",
        choices=["normal", "pure_9stream", "no_mask_purify", "no_dual_lda", "uniform_fusion", "no_pu_mask", "no_pu_loo_only"],
        default="normal",
    )
    args = ap.parse_args()
    run_frontier_f3(
        benchmark=args.benchmark,
        dinov3_variant=args.dinov3_variant,
        dinov3_size=args.dinov3_size,
        shot=args.shot,
        seed=args.seed,
        eta_loc=args.eta_loc,
        tau_gate=args.tau_gate,
        reg_lambda=args.reg_lambda,
        workers=args.workers,
        stage_tag=args.stage_tag,
        domains_filter=args.domains,
        bma_mode=args.bma_mode,
        ablate_mode=args.ablate_mode,
    )

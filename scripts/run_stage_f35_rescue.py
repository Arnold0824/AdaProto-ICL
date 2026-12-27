#!/usr/bin/env python3
"""Stage F3.5: Support-Triggered General Rescue Modules (Dual-GPU Sharded, Zero Test Leakage).

Implements two principled, training-free (0-grad) rescue mechanisms triggered strictly by
10-shot support statistics (never inspecting query ground truth):
  1. Module 2B (`Dense-Proto 896px Sub-Pixel Fallback`, `D_proto`):
     - Automatically triggered when max support LOO-AP across cached detectors < `dense_trigger_ap`
       (e.g., radiographic/medical/dense domains like `x-ray-id`, `dentalai`, `gwhd2021`, `water-meter`).
     - Runs DINOv3-7B at 896px (56x56 dense patch grid), fits Fisher-whitened DB-Proto + Dual-LDA
       strictly on support (with stratified K-fold out-of-fold proposals on support!), computes fused
       similarity heatmaps, refines 3x3 peaks via quadratic sub-patch interpolation, and estimates
       FWHM-guided adaptive box sizes.
  2. Module 2C (`Scale-Adaptive 224px RoI Crop-Zoom DINOv3`, `P_zoom`, default `vitl16` for 20x throughput):
     - Automatically triggered when support median GT fractional area < `small_area_thr` (0.06).
     - Extracts batched 224px CLS+PatchMean DINOv3 features (`--crop_variant`, default `vitl16`) on support GTs, support background crops,
       and top-64 deduplicated multi-stream candidate boxes per image (resolving Nyquist spatial
       undersampling on tiny objects like water-meter digits, dental lesions, UI icons, document parts).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache, save_proposal_cache
from src.engines.feature_extractor import DenseFeatureExtractor, sample_grid_background_boxes
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import DBProtoBank, DBProtoConfig, l2_normalize
from src.utils import atomic_save_npz, clip_boxes_xyxy, load_yaml, seed_everything
from scripts.probe_breakthrough_algorithms import ClosedFormDualLDABank
from scripts.run_frontier_breakthrough import nms_numpy


@torch.no_grad()
def _extract_crops_batch(
    ext: DenseFeatureExtractor,
    im: Image.Image,
    boxes: np.ndarray,
    pad: float = 0.15,
    bs: int = 96,
) -> np.ndarray:
    """Extract L2-normalized CLS+PatchMean DINOv3 features on 224px padded RoI crops."""
    if len(boxes) == 0:
        dim = int(getattr(ext.model.config, "hidden_size", 1024))
        return np.zeros((0, dim), dtype=np.float16)
    W, H = im.size
    crops: List[Image.Image] = []
    for x1, y1, x2, y2 in boxes:
        bw, bh = max(2.0, float(x2 - x1)), max(2.0, float(y2 - y1))
        cx1 = max(0, int(np.floor(x1 - pad * bw)))
        cy1 = max(0, int(np.floor(y1 - pad * bh)))
        cx2 = min(W, int(np.ceil(x2 + pad * bw)))
        cy2 = min(H, int(np.ceil(y2 + pad * bh)))
        crops.append(im.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2))).convert("RGB"))

    outs = []
    n_reg = int(getattr(ext.model.config, "num_register_tokens", 0) or 0)
    use_cuda = "cuda" in ext.device
    for st in range(0, len(crops), bs):
        batch = crops[st : st + bs]
        inp = ext.processor(images=batch, size={"height": 224, "width": 224}, return_tensors="pt")["pixel_values"].to(ext.device)
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=ext.amp_dtype, enabled=use_cuda):
            o = ext.model(pixel_values=inp)
            cls_tok = o.last_hidden_state[:, 0, :].float()
            patch_mean = o.last_hidden_state[:, 1 + n_reg :, :].float().mean(dim=1)
            f = 0.5 * F.normalize(cls_tok, dim=-1) + 0.5 * F.normalize(patch_mean, dim=-1)
            f = F.normalize(f, dim=-1)
        outs.append(f.cpu().numpy().astype(np.float16))
    return np.concatenate(outs, axis=0)


def _dense_heatmap_proposals_from_grid(
    grid: np.ndarray,
    im_wh: Tuple[int, int],
    db: DBProtoBank,
    lda: ClosedFormDualLDABank,
    med_wh: Dict[int, Tuple[float, float]],
    topk_per_class: int = 25,
    topk_total: int = 120,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sub-pixel quadratic peak + FWHM-adaptive box localization from dense DINOv3 patch grid."""
    W, H = float(im_wh[0]), float(im_wh[1])
    Gh, Gw, D = grid.shape
    flat = l2_normalize(grid.reshape(-1, D), axis=-1)
    s_db, cids = db.score_all_classes(flat)
    s_lda, _, _ = lda.score_all_classes(flat)
    s_fused = 0.50 * s_db + 0.50 * s_lda
    s_map = s_fused.reshape(Gh, Gw, len(cids))

    all_b, all_s, all_c, all_f = [], [], [], []
    for ci, cid in enumerate(cids):
        bw_med, bh_med = med_wh.get(cid, (0.08, 0.08))
        kw = max(1, min(9, int(round(bw_med * Gw))))
        kh = max(1, min(9, int(round(bh_med * Gh))))
        # Odd kernel guarantees zero grid shift
        kw = kw if kw % 2 == 1 else max(1, kw - 1)
        kh = kh if kh % 2 == 1 else max(1, kh - 1)

        hm = torch.from_numpy(s_map[:, :, ci].astype(np.float32))[None, None]
        sm = F.avg_pool2d(hm, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))[0, 0]
        pk = F.max_pool2d(sm[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
        sm_np = sm.numpy()
        is_peak = (sm_np == pk.numpy()) & (sm_np > 0.02)
        ys, xs = np.where(is_peak)
        if len(ys) == 0:
            continue
        vals = sm_np[ys, xs]
        ord_i = np.argsort(-vals)[:topk_per_class]

        for k in ord_i:
            py, px = int(ys[k]), int(xs[k])
            v0 = float(sm_np[py, px])
            # Quadratic 3x3 sub-patch center interpolation (eliminates 16px quantization error!)
            dx, dy = 0.0, 0.0
            if 0 < px < Gw - 1:
                l_v, r_v = float(sm_np[py, px - 1]), float(sm_np[py, px + 1])
                denom = 2.0 * v0 - l_v - r_v
                if abs(denom) > 1e-6:
                    dx = float(np.clip(0.5 * (r_v - l_v) / denom, -0.5, 0.5))
            if 0 < py < Gh - 1:
                u_v, d_v = float(sm_np[py - 1, px]), float(sm_np[py + 1, px])
                denom = 2.0 * v0 - u_v - d_v
                if abs(denom) > 1e-6:
                    dy = float(np.clip(0.5 * (d_v - u_v) / denom, -0.5, 0.5))

            # Local FWHM extent along x and y blended conservatively with support median box size
            thr_fwhm = 0.55 * v0
            x_l, x_r = px, px
            while x_l > 0 and sm_np[py, x_l - 1] >= thr_fwhm and (px - x_l) < max(3, int(round(bw_med * Gw))):
                x_l -= 1
            while x_r < Gw - 1 and sm_np[py, x_r + 1] >= thr_fwhm and (x_r - px) < max(3, int(round(bw_med * Gw))):
                x_r += 1
            y_u, y_d = py, py
            while y_u > 0 and sm_np[y_u - 1, px] >= thr_fwhm and (py - y_u) < max(3, int(round(bh_med * Gh))):
                y_u -= 1
            while y_d < Gh - 1 and sm_np[y_d + 1, px] >= thr_fwhm and (y_d - py) < max(3, int(round(bh_med * Gh))):
                y_d += 1

            bw_fwhm = float(np.clip((x_r - x_l + 1) / float(Gw), 0.70 * bw_med, 1.45 * bw_med))
            bh_fwhm = float(np.clip((y_d - y_u + 1) / float(Gh), 0.70 * bh_med, 1.45 * bh_med))
            bw = 0.65 * bw_med + 0.35 * bw_fwhm
            bh = 0.65 * bh_med + 0.35 * bh_fwhm

            cx = (float(px) + 0.5 + dx) / float(Gw) * W
            cy = (float(py) + 0.5 + dy) / float(Gh) * H
            x1 = max(0.0, cx - 0.5 * bw * W)
            y1 = max(0.0, cy - 0.5 * bh * H)
            x2 = min(W, cx + 0.5 * bw * W)
            y2 = min(H, cy + 0.5 * bh * H)
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                continue

            gx1 = max(0, int(np.floor(x1 / W * Gw)))
            gx2 = min(Gw, max(gx1 + 1, int(np.ceil(x2 / W * Gw))))
            gy1 = max(0, int(np.floor(y1 / H * Gh)))
            gy2 = min(Gh, max(gy1 + 1, int(np.ceil(y2 / H * Gh))))
            pf = l2_normalize(grid[gy1:gy2, gx1:gx2].mean(axis=(0, 1)))
            sc = float(1.0 / (1.0 + np.exp(-4.0 * v0)))
            all_b.append([x1, y1, x2, y2])
            all_s.append(sc)
            all_c.append(int(cid))
            all_f.append(pf)

    if not all_b:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, D), dtype=np.float16),
        )
    b_arr = np.asarray(all_b, dtype=np.float32)
    s_arr = np.asarray(all_s, dtype=np.float32)
    c_arr = np.asarray(all_c, dtype=np.int64)
    f_arr = np.asarray(all_f, dtype=np.float16)

    # Per-class NMS
    keep_all = []
    for cid in np.unique(c_arr):
        idx = np.where(c_arr == cid)[0]
        k = nms_numpy(b_arr[idx], s_arr[idx], iou_threshold=0.50)
        keep_all.append(idx[k])
    keep = np.concatenate(keep_all, axis=0)
    order = keep[np.argsort(-s_arr[keep])[:topk_total]]
    return b_arr[order], s_arr[order], c_arr[order], f_arr[order]


def _run_dense_proto_domain(
    ep,
    ext_dense: DenseFeatureExtractor,
    fdir: Path,
    reg_lambda: float = 0.50,
) -> float:
    """Generate support (10-fold CV out-of-fold!) + query dense 896px prototype proposals."""
    t0 = time.time()
    class_ids = ep.support.sorted_category_ids
    sup_grids: Dict[int, Tuple[np.ndarray, Tuple[int, int]]] = {}
    pos_by_img: Dict[int, Tuple[List[np.ndarray], List[int]]] = {}
    neg_by_img: Dict[int, List[np.ndarray]] = {}
    cls_wh: Dict[int, List[Tuple[float, float]]] = {c: [] for c in class_ids}

    for rec in ep.support.images:
        im = Image.open(rec.image_path).convert("RGB")
        W, H = im.size
        grid = ext_dense.extract_image_patch_grid(im)  # [56, 56, 4096]
        sup_grids[rec.image_id] = (grid, (W, H))
        Gh, Gw, _ = grid.shape
        fg_mask = np.zeros((Gh, Gw), dtype=bool)
        p_f, p_c = [], []
        for ann in rec.annotations:
            x1, y1, x2, y2 = ann.bbox_xyxy
            cls_wh[ann.category_id].append(((x2 - x1) / float(W), (y2 - y1) / float(H)))
            gx1 = max(0, int(np.floor(x1 / W * Gw)))
            gx2 = min(Gw, max(gx1 + 1, int(np.ceil(x2 / W * Gw))))
            gy1 = max(0, int(np.floor(y1 / H * Gh)))
            gy2 = min(Gh, max(gy1 + 1, int(np.ceil(y2 / H * Gh))))
            fg_mask[gy1:gy2, gx1:gx2] = True
            p_f.append(l2_normalize(grid[gy1:gy2, gx1:gx2].mean(axis=(0, 1))))
            p_c.append(int(ann.category_id))
        pos_by_img[rec.image_id] = (p_f, p_c)

        bg_pts = np.argwhere(~fg_mask)
        nf = []
        if len(bg_pts) > 0:
            step = max(1, len(bg_pts) // 32)
            for py, px in bg_pts[::step][:32]:
                nf.append(l2_normalize(grid[py, px]))
        neg_by_img[rec.image_id] = nf

    med_wh = {
        c: (float(np.median([x[0] for x in v])), float(np.median([x[1] for x in v])))
        for c, v in cls_wh.items()
        if v
    }
    db_cfg = DBProtoConfig(
        num_sub_prototypes=3,
        shrinkage_alpha=0.50,
        whitening_mode="within_class",
        lambda_bg=0.35,
        lambda_inter=0.25,
        pu_filter_hard_neg=True,
    )

    def _fit_subset(exclude_ids: set) -> Tuple[DBProtoBank, ClosedFormDualLDABank]:
        pm: Dict[int, List[np.ndarray]] = {c: [] for c in class_ids}
        nl: List[np.ndarray] = []
        for iid, (pf, pc) in pos_by_img.items():
            if iid in exclude_ids:
                continue
            for fv, c in zip(pf, pc):
                if c in pm:
                    pm[c].append(fv)
            nl.extend(neg_by_img[iid])
        # Fallback if a class had all samples in excluded fold
        for c in class_ids:
            if not pm[c]:
                for iid in exclude_ids:
                    pf, pc = pos_by_img[iid]
                    sc = [fv for fv, cc in zip(pf, pc) if cc == c]
                    if sc:
                        pm[c].extend(sc[1:] if len(sc) >= 2 else sc)
        pd = {c: np.stack(v) for c, v in pm.items() if v}
        na = np.stack(nl) if nl else None
        return DBProtoBank(db_cfg).fit(pd, na), ClosedFormDualLDABank(reg_lambda=reg_lambda, pu_filter=True).fit(pd, na)

    # Strictly out-of-fold support proposals (K=min(10, N_sup) folds)
    sup_ids = [r.image_id for r in ep.support.images]
    n_folds = min(10, len(sup_ids))
    folds = [set(sup_ids[k::n_folds]) for k in range(n_folds)]
    sup_props: Dict[int, ProposalSet] = {}
    for fold_set in folds:
        db_k, lda_k = _fit_subset(fold_set)
        for iid in fold_set:
            g, wh = sup_grids[iid]
            b, s, c, _ = _dense_heatmap_proposals_from_grid(g, wh, db_k, lda_k, med_wh)
            sup_props[iid] = ProposalSet(iid, b, s, c, "dense_proto_896")

    # Full support bank for query images
    db_full, lda_full = _fit_subset(set())
    qry_props: Dict[int, ProposalSet] = {}
    dets = []
    for rec in ep.query.images:
        im = Image.open(rec.image_path).convert("RGB")
        g = ext_dense.extract_image_patch_grid(im)
        b, s, c, _ = _dense_heatmap_proposals_from_grid(g, im.size, db_full, lda_full, med_wh)
        qry_props[rec.image_id] = ProposalSet(rec.image_id, b, s, c, "dense_proto_896")
        clean_iid = rec.image_id if isinstance(rec.image_id, str) else int(rec.image_id)
        for box, sc, cid in zip(b.tolist(), s.tolist(), c.tolist()):
            dets.append(
                {
                    "image_id": clean_iid,
                    "category_id": int(cid),
                    "bbox": [box[0], box[1], max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])],
                    "score": float(sc),
                }
            )

    save_proposal_cache(sup_props, fdir / "proposals_dense_proto_support.json", {"model": "dense_proto_896", "split": "support"})
    save_proposal_cache(qry_props, fdir / "proposals_dense_proto_query.json", {"model": "dense_proto_896", "split": "query"})
    ev = evaluate_coco_detections(ep.query.annotation_path, dets)
    print(
        f"  [F3.5 DENSE-896] {ep.domain_name:26s}: mAP={ev['mAP']:5.2f} AP50={ev['AP50']:5.2f} "
        f"AP75={ev['AP75']:5.2f} AR={ev['AR100']:5.1f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return float(ev["mAP"])


def _run_cropzoom_domain(
    ep,
    ext_crop: DenseFeatureExtractor,
    fdir: Path,
    ldir: Path,
    topk_boxes: int = 64,
    batch_size: int = 96,
) -> None:
    """Extract batched 224px Crop-Zoom DINOv3-7B features for support GTs + top-64 deduplicated candidates."""
    t0 = time.time()
    sam_c_s, _ = load_proposal_cache(fdir / "proposals_sam3_cls_support.json")
    sam_c_q, _ = load_proposal_cache(fdir / "proposals_sam3_cls_query.json")
    sam_u_s, _ = load_proposal_cache(fdir / "proposals_sam3_super_support.json")
    sam_u_q, _ = load_proposal_cache(fdir / "proposals_sam3_super_query.json")
    t_vlm_s, _ = load_proposal_cache(fdir / "proposals_llmdet_vlm_support.json")
    t_vlm_q, _ = load_proposal_cache(fdir / "proposals_llmdet_vlm_query.json")
    has_t_raw = (ldir / "proposals_text_query.json").is_file()
    has_owl = (ldir / "proposals_obj_query.json").is_file()
    t_raw_s, _ = load_proposal_cache(ldir / "proposals_text_support.json") if has_t_raw else ({}, {})
    t_raw_q, _ = load_proposal_cache(ldir / "proposals_text_query.json") if has_t_raw else ({}, {})
    owl_o_s, _ = load_proposal_cache(ldir / "proposals_obj_support.json") if has_owl else ({}, {})
    owl_o_q, _ = load_proposal_cache(ldir / "proposals_obj_query.json") if has_owl else ({}, {})

    def _collect_top_boxes(iid, props_list: List[Optional[ProposalSet]]) -> Tuple[np.ndarray, np.ndarray]:
        bs, ss = [], []
        for p in props_list:
            if p is None or len(p.scores) == 0:
                continue
            # Take top-40 from each detector stream and normalize to [0, 1] per stream for fair recall coverage
            ord_i = np.argsort(-p.scores)[:40]
            b_i = p.boxes_xyxy[ord_i]
            s_i = p.scores[ord_i].astype(np.float32)
            s_i = s_i / max(float(s_i.max()), 1e-4)
            bs.append(b_i)
            ss.append(s_i)
        if not bs:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        b_all = np.concatenate(bs, axis=0)
        s_all = np.concatenate(ss, axis=0)
        keep = nms_numpy(b_all, s_all, iou_threshold=0.60)[:topk_boxes]
        return b_all[keep].astype(np.float32), s_all[keep].astype(np.float32)

    arrays: Dict[str, np.ndarray] = {}
    for rec in ep.support.images:
        iid = rec.image_id
        im = Image.open(rec.image_path).convert("RGB")
        gt_b = np.asarray([a.bbox_xyxy for a in rec.annotations], dtype=np.float32).reshape(-1, 4)
        gt_c = np.asarray([a.category_id for a in rec.annotations], dtype=np.int64)
        bg_b = sample_grid_background_boxes(im.size, gt_b, iou_max=0.05, max_boxes=8)
        cand_b, cand_s = _collect_top_boxes(iid, [sam_c_s.get(iid), sam_u_s.get(iid), t_vlm_s.get(iid), t_raw_s.get(iid), owl_o_s.get(iid)])

        arrays[f"sup_pos_zoom_{iid}"] = _extract_crops_batch(ext_crop, im, gt_b, bs=batch_size)
        arrays[f"sup_pos_cid_{iid}"] = gt_c
        arrays[f"sup_neg_zoom_{iid}"] = _extract_crops_batch(ext_crop, im, bg_b, bs=batch_size)
        arrays[f"sup_cand_boxes_{iid}"] = cand_b
        arrays[f"sup_cand_scores_{iid}"] = cand_s
        arrays[f"sup_cand_zoom_{iid}"] = _extract_crops_batch(ext_crop, im, cand_b, bs=batch_size)

    for rec in ep.query.images:
        iid = rec.image_id
        im = Image.open(rec.image_path).convert("RGB")
        cand_b, cand_s = _collect_top_boxes(iid, [sam_c_q.get(iid), sam_u_q.get(iid), t_vlm_q.get(iid), t_raw_q.get(iid), owl_o_q.get(iid)])
        arrays[f"qry_cand_boxes_{iid}"] = cand_b
        arrays[f"qry_cand_scores_{iid}"] = cand_s
        arrays[f"qry_cand_zoom_{iid}"] = _extract_crops_batch(ext_crop, im, cand_b, bs=batch_size)

    atomic_save_npz(fdir / "dinov3_cropzoom_224_fp16.npz", **arrays)
    print(
        f"  [F3.5 CROP-224]  {ep.domain_name:26s}: cached sup={len(ep.support.images)} qry={len(ep.query.images)} ({time.time()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage F3.5: Support-Triggered Dense-Proto 896px + Crop-Zoom 224px.")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--f3_summary_json", default="")
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--crop_variant", choices=["vit7b16", "vitl16"], default="vitl16", help="Fast encoder for 224px Crop-Zoom (vitl16 is 20x faster!).")
    ap.add_argument("--dense_trigger_ap", type=float, default=0.30, help="Trigger Dense-896 if max support LOO-AP < thr.")
    ap.add_argument("--small_area_thr", type=float, default=0.06, help="Trigger Crop-224 if support median GT area ratio < thr.")
    ap.add_argument("--force_dense_domains", default="", help="Optional comma-separated domains to run Dense-896.")
    ap.add_argument("--device_index", type=int, default=0)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    tier_cfg = cfg["tiers"]["frontier"]
    data_root = Path(cfg["paths"]["data_root"])
    f_root = Path(cfg["paths"]["cache_root"]) / f"frontier_{args.dinov3_variant}"
    l_root = Path(cfg["paths"]["cache_root"]) / "legacy"
    enc_id = tier_cfg["prototype_encoder"] if args.dinov3_variant == "vit7b16" else tier_cfg["prototype_encoder_light"]
    crop_enc_id = tier_cfg["prototype_encoder"] if args.crop_variant == "vit7b16" else tier_cfg["prototype_encoder_light"]

    f3_info = json.loads(Path(args.f3_summary_json).read_text(encoding="utf-8")).get("per_domain", {}) if args.f3_summary_json and Path(args.f3_summary_json).is_file() else {}
    force_dense = {x.strip() for x in args.force_dense_domains.split(",") if x.strip()}

    all_domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)
    my_domains = [d for i, d in enumerate(all_domains) if i % args.num_shards == args.shard_id]

    dense_queue = []
    zoom_queue = []
    episodes = {}
    for dom in my_domains:
        ep = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        episodes[dom] = ep
        fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"

        # Support-only trigger #1: max support LOO-AP across detectors
        loo_dict = f3_info.get(dom, {}).get("loo_ap", {})
        max_det_loo = max([float(v) for k, v in loo_dict.items() if k in ("S_cls", "T_raw", "T_vlm", "V_owl")] or [1.0])
        if (dom in force_dense or max_det_loo < args.dense_trigger_ap) and (
            args.no_resume or not (fdir / "proposals_dense_proto_query.json").is_file()
        ):
            dense_queue.append((dom, max_det_loo))

        # Support-only trigger #2: median support GT fractional box area
        ratios = []
        for rec in ep.support.images:
            im_area = max(1.0, float(rec.width * rec.height))
            for ann in rec.annotations:
                b = ann.bbox_xyxy
                ratios.append(max(1.0, (b[2] - b[0]) * (b[3] - b[1])) / im_area)
        med_area = float(np.median(ratios)) if ratios else 1.0
        if med_area < args.small_area_thr and (
            args.no_resume or not (fdir / "dinov3_cropzoom_224_fp16.npz").is_file()
        ):
            zoom_queue.append((dom, med_area))

    print(
        f"[STAGE F3.5] shard={args.shard_id}/{args.num_shards} | "
        f"Dense-896 queue={[(d, round(v,3)) for d, v in dense_queue]} | "
        f"Crop-224 queue={[(d, round(v,4)) for d, v in zoom_queue]}",
        flush=True,
    )

    if dense_queue:
        ext_d = DenseFeatureExtractor(model_id=enc_id, device_index=args.device_index, input_size=896).load()
        for dom, _ in dense_queue:
            fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
            _run_dense_proto_domain(episodes[dom], ext_d, fdir)
        del ext_d
        torch.cuda.empty_cache()

    if zoom_queue:
        ext_z = DenseFeatureExtractor(model_id=crop_enc_id, device_index=args.device_index, input_size=224).load()
        for dom, _ in zoom_queue:
            fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
            ldir = l_root / f"{dom}_k{args.shot}_s{args.seed}"
            _run_cropzoom_domain(episodes[dom], ext_z, fdir, ldir, topk_boxes=56, batch_size=128)
        del ext_z
        torch.cuda.empty_cache()

    print(f"[STAGE F3.5 DONE] shard={args.shard_id}/{args.num_shards}", flush=True)


if __name__ == "__main__":
    main()

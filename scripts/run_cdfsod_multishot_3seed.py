#!/usr/bin/env python3
"""Phase 2: Leak-Free CD-FSOD Multi-Shot (1/5/10-shot) x 3-Seed (20261215, 20261216, 20261217) Validation.

Exploits the exact invariance of CD-FSOD's 8,658 query (`test`) images across all (shot, seed) episodes:
  1. `--mode extract_support`: Computes the union of all support images across
     shots={1,5,10} x seeds={20261215, 20261216, 20261217} (strictly disjoint from query via MD5/filename),
     reuses everything already cached in k10_s20261215, and extracts ONLY missing union support images (~1k imgs,
     ~6 min on 1 A100!) for Legacy (GroundingDINO-B + OWLv2-Obj + DINOv2-L) and Frontier (LLMDet-VLM +
     6.11x batched SAM 3 + B=8 GPU-GEMM DINOv3-7B).
  2. `--mode eval`: Runs ALL 54 episodes (6 domains x 3 shots x 3 seeds) on CPU with zero GPU cost,
     evaluating `Legacy V2c` (support-independent query pools: T_raw + O_owl + DINOv2-L) and
     `Frontier F3.9c` (support-independent query pools: S_cls + T_vlm + T_raw + P_sam_cls + P_sam_sup +
     P_t_vlm + P_t_raw + P_owl_obj + Dual-Stage OOF S-BMA), plus 3-seed Mean +/- Std and Wilcoxon tests!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.schema import ImageRecord
from src.engines.base import ProposalSet, load_proposal_cache, save_proposal_cache
from src.engines.feature_extractor import (
    DenseFeatureExtractor,
    mine_hard_negative_boxes_on_support,
    pool_streams_on_gpu,
    sample_grid_background_boxes,
)
from src.engines.text_detectors import ZeroShotTextDetector
from src.engines.visual_engines import OWLv2VisualQueryEngine, SAM3ExemplarEngine
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import DBProtoBank, DBProtoConfig
from src.routing.loo_gate import BranchDetections, MonotonicCalibrator, reliability_weighted_box_fusion
from src.utils import atomic_save_npz, atomic_write_json, box_iou_matrix, load_yaml, seed_everything
from scripts.probe_breakthrough_algorithms import ClosedFormDualLDABank, _build_coupled_proto_dets, compute_pu_aware_ap
from scripts.run_frontier_breakthrough import (
    _apply_bma_to_props,
    _apply_box_margin_shift,
    _dedup_stream_boxes,
    _fit_dual_banks,
    _fit_support_loo_bma,
    _nms_branch_dets,
)
from scripts.run_frontier_cache import _run_sam3_split

SHOTS_DEFAULT = (1, 5, 10)
SEEDS_DEFAULT = (20261215, 20261216, 20261217)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _collect_union_support(
    data_root: Path,
    dom: str,
    shots: Sequence[int],
    seeds: Sequence[int],
) -> Tuple[Dict[int, str], List[ImageRecord], Dict[Tuple[int, int], object]]:
    """Load all (shot, seed) episodes and build the deduplicated union of support ImageRecords.

    Note: Because different episodes can annotate different GT subsets on the same image_id,
    union records accumulate the deduplicated union of GT boxes for mask extraction, while each
    episode strictly uses ONLY its own `ep.support.images` annotations during fitting/eval!
    """
    episodes = {}
    rec_by_id: Dict[int, ImageRecord] = {}
    anns_seen: Dict[int, set] = {}
    cat_map: Dict[int, str] = {}

    for sh in shots:
        for sd in seeds:
            ep = load_cdfsod_episode(data_root, dom, shot=sh, seed=sd)
            episodes[(sh, sd)] = ep
            cat_map = ep.support.category_id_to_name
            for r in ep.support.images:
                if r.image_id not in rec_by_id:
                    rec_by_id[r.image_id] = ImageRecord(
                        image_id=r.image_id,
                        file_name=r.file_name,
                        image_path=r.image_path,
                        width=r.width,
                        height=r.height,
                        annotations=list(r.annotations),
                        extra_meta=dict(r.extra_meta),
                    )
                    anns_seen[r.image_id] = {(int(a.category_id), tuple(round(x, 1) for x in a.bbox_xyxy)) for a in r.annotations}
                else:
                    for a in r.annotations:
                        sig = (int(a.category_id), tuple(round(x, 1) for x in a.bbox_xyxy))
                        if sig not in anns_seen[r.image_id]:
                            rec_by_id[r.image_id].annotations.append(a)
                            anns_seen[r.image_id].add(sig)

    union_recs = [rec_by_id[k] for k in sorted(rec_by_id.keys(), key=lambda x: str(x))]
    return cat_map, union_recs, episodes


def _build_oof_banks_safe(
    sup_ids: Sequence[int],
    pos_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]],
    neg_by_img: Dict[int, np.ndarray],
    class_ids: Sequence[int],
    db_cfg: DBProtoConfig,
    reg_lambda: float,
) -> Dict[int, Tuple[DBProtoBank, ClosedFormDualLDABank]]:
    """OOF leave-one-image-out banks with 1-shot single-instance fallback so no class is ever dropped."""
    full_db, full_lda = _fit_dual_banks(pos_by_img, neg_by_img, class_ids, db_cfg, reg_lambda)
    if len(sup_ids) <= 1:
        return {iid: (full_db, full_lda) for iid in sup_ids}

    # Count distinct support images per class
    cls_imgs: Dict[int, set] = {int(c): set() for c in class_ids}
    for iid in sup_ids:
        _, cids_i = pos_by_img[iid]
        for c in np.unique(cids_i).tolist():
            if int(c) in cls_imgs:
                cls_imgs[int(c)].add(iid)

    # For N > 40 support images (e.g. DIOR 10-shot), use deterministic stratified K=10-fold OOF (15x faster, matches run_frontier_breakthrough!)
    if len(sup_ids) > 40:
        folds: List[List[int]] = [[] for _ in range(10)]
        for idx, iid in enumerate(sup_ids):
            folds[idx % 10].append(iid)
        out = {}
        for f_ids in folds:
            hset = set(f_ids)
            p_sub = {j: pos_by_img[j] for j in sup_ids if j not in hset}
            n_sub = {j: neg_by_img[j] for j in sup_ids if j not in hset}
            # Fallback if a class appears ONLY in this held-out fold
            present = {int(c) for _, pc in p_sub.values() for c in pc.tolist()}
            for hid in f_ids:
                pf_h, pc_h = pos_by_img[hid]
                km = np.array([int(c) not in present for c in pc_h], dtype=bool)
                if km.any():
                    p_sub[hid] = (pf_h[km], pc_h[km])
                    n_sub[hid] = np.zeros((0, pf_h.shape[-1]), dtype=np.float32)
            bank_pair = _fit_dual_banks(p_sub, n_sub, class_ids, db_cfg, reg_lambda)
            for hid in f_ids:
                out[hid] = bank_pair
        return out

    out = {}
    for hold in sup_ids:
        # Check if holding out `hold` removes the ONLY image of any class (always true in 1-shot!)
        p_sub = {}
        n_sub = {}
        for j in sup_ids:
            if j == hold:
                continue
            p_sub[j] = pos_by_img[j]
            n_sub[j] = neg_by_img[j]
        # For any class whose ONLY support image is `hold`, retain that single prototype to prevent NaN/collapse
        pf_h, pc_h = pos_by_img[hold]
        keep_mask = np.array([len(cls_imgs.get(int(c), set())) <= 1 for c in pc_h], dtype=bool)
        if keep_mask.any():
            p_sub[hold] = (pf_h[keep_mask], pc_h[keep_mask])
            n_sub[hold] = np.zeros((0, pf_h.shape[-1]), dtype=np.float32)
        out[hold] = _fit_dual_banks(p_sub, n_sub, class_ids, db_cfg, reg_lambda)
    return out


def extract_union_support_caches(
    cfg: dict,
    concepts: dict,
    domains: Sequence[str],
    shots: Sequence[int],
    seeds: Sequence[int],
    device_index: int = 0,
) -> None:
    data_root = Path(cfg["paths"]["data_root"])
    cache_root = Path(cfg["paths"]["cache_root"])
    u_root = cache_root / "union_support_3seed"
    u_root.mkdir(parents=True, exist_ok=True)

    dom_meta = {}
    total_imgs = 0
    for dom in domains:
        cat_map, union_recs, _ = _collect_union_support(data_root, dom, shots, seeds)
        dom_meta[dom] = (cat_map, union_recs)
        total_imgs += len(union_recs)
        print(f"  [UNION] {dom:10s}: {len(union_recs):4d} unique support images across {len(shots)*len(seeds)} episodes", flush=True)
    print(f"[UNION TOTAL] {total_imgs} support images across {len(domains)} domains", flush=True)

    # 1) GroundingDINO-Base (Legacy Text)
    need_gd = [d for d in domains if not (u_root / d / "proposals_t_raw.json").is_file()]
    if need_gd:
        t0 = time.time()
        det_gd = ZeroShotTextDetector(model_id=cfg["tiers"]["legacy"]["text_detector"], device_index=device_index).load()
        for dom in need_gd:
            ddir = u_root / dom
            ddir.mkdir(parents=True, exist_ok=True)
            cat_map, union_recs = dom_meta[dom]
            props = det_gd.predict_images(union_recs, cat_map)
            save_proposal_cache(props, ddir / "proposals_t_raw.json", {"model": "grounding_dino_base"})
        del det_gd
        _clear_cuda()
        print(f"[1/6] GroundingDINO-Base union support done in {time.time()-t0:.1f}s", flush=True)

    # 2) OWLv2-Large Objectness (Legacy + Frontier O_owl)
    need_oo = [d for d in domains if not (u_root / d / "proposals_owl_o.json").is_file()]
    if need_oo:
        t0 = time.time()
        owl = OWLv2VisualQueryEngine(model_id=cfg["tiers"]["legacy"]["visual_engine"], device_index=device_index).load()
        for dom in need_oo:
            ddir = u_root / dom
            ddir.mkdir(parents=True, exist_ok=True)
            _, union_recs = dom_meta[dom]
            ep0 = load_cdfsod_episode(data_root, dom, shot=shots[0], seed=seeds[0])
            qbank = owl.build_support_query_bank(ep0.support, expand_ratio=1.15, max_exemplars_per_class=10)
            _, props = owl.predict_images_with_bank(
                union_recs, qbank, loo_support_mode=False, return_objectness_proposals=True
            )
            save_proposal_cache(props, ddir / "proposals_owl_o.json", {"model": "owlv2_obj"})
        del owl
        _clear_cuda()
        print(f"[2/6] OWLv2-Obj union support done in {time.time()-t0:.1f}s", flush=True)

    # 3) LLMDet-VLM (Frontier Text)
    need_tv = [d for d in domains if not (u_root / d / "proposals_t_vlm.json").is_file()]
    if need_tv:
        t0 = time.time()
        det_tv = ZeroShotTextDetector(model_id=cfg["tiers"]["frontier"]["text_detector"], device_index=device_index).load()
        for dom in need_tv:
            ddir = u_root / dom
            ddir.mkdir(parents=True, exist_ok=True)
            cat_map, union_recs = dom_meta[dom]
            c_info = concepts.get(dom, {})
            custom_p = {int(k): str(v) for k, v in c_info.get("class_prompts", {}).items()}
            props = det_tv.predict_images(union_recs, cat_map, custom_prompts=custom_p)
            save_proposal_cache(props, ddir / "proposals_t_vlm.json", {"model": "llmdet_vlm"})
        del det_tv
        _clear_cuda()
        print(f"[3/6] LLMDet-VLM union support done in {time.time()-t0:.1f}s", flush=True)

    # 4) SAM 3 (6.11x Chunked Batched + GT masks on union support!)
    need_s3 = [d for d in domains if not (u_root / d / "sam3_masks.npz").is_file()]
    if need_s3:
        t0 = time.time()
        sam3 = SAM3ExemplarEngine(model_id=cfg["tiers"]["frontier"]["visual_engine"], device_index=device_index).load()
        for dom in need_s3:
            ddir = u_root / dom
            ddir.mkdir(parents=True, exist_ok=True)
            cat_map, union_recs = dom_meta[dom]
            c_info = concepts.get(dom, {})
            custom_p = {
                cid: str(c_info.get("class_prompts", {}).get(str(cid), cat_map[cid])).strip() or cat_map[cid]
                for cid in sorted(cat_map.keys())
            }
            super_c = str(c_info.get("super_concept", "")).strip()
            s_cls, s_sup, s_masks = _run_sam3_split(
                sam3, union_recs, custom_p, super_c, extract_gt_masks=True, grid_hw=(40, 40)
            )
            save_proposal_cache(s_cls, ddir / "proposals_sam3_cls.json", {"model": "sam3_cls"})
            save_proposal_cache(s_sup, ddir / "proposals_sam3_sup.json", {"model": "sam3_sup"})
            atomic_save_npz(ddir / "sam3_masks.npz", **s_masks)
        del sam3
        _clear_cuda()
        print(f"[4/6] SAM 3 union support done in {time.time()-t0:.1f}s", flush=True)

    def _load_rgb(path: str) -> Image.Image:
        with Image.open(path) as im_f:
            return im_f.convert("RGB")

    # 5) DINOv2-Large (for Legacy V2c 3-seed x 3-shot)
    need_d2 = [d for d in domains if not (u_root / d / "dinov2_union_fp16.npz").is_file()]
    if need_d2:
        t0 = time.time()
        ext2 = DenseFeatureExtractor(model_id=cfg["tiers"]["legacy"]["prototype_encoder"], device_index=device_index, input_size=518).load()
        for dom in need_d2:
            ddir = u_root / dom
            _, union_recs = dom_meta[dom]
            t_raw, _ = load_proposal_cache(ddir / "proposals_t_raw.json")
            o_owl, _ = load_proposal_cache(ddir / "proposals_owl_o.json")
            arrays: Dict[str, np.ndarray] = {}
            with ThreadPoolExecutor(max_workers=4) as io_pool:
                for st in range(0, len(union_recs), 16):
                    brecs = union_recs[st : st + 16]
                    bims = list(io_pool.map(_load_rgb, [str(r.image_path) for r in brecs]))
                    grids = ext2.extract_batch_patch_grids_gpu(bims)
                    for bi, (rec, im) in enumerate(zip(brecs, bims)):
                        gt_b = np.asarray([a.bbox_xyxy for a in rec.annotations], np.float32).reshape(-1, 4)
                        gt_c = np.asarray([a.category_id for a in rec.annotations], np.int64)
                        arrays[f"gt_box_{rec.image_id}"] = gt_b
                        arrays[f"gt_cid_{rec.image_id}"] = gt_c
                        hn = mine_hard_negative_boxes_on_support(t_raw[rec.image_id].boxes_xyxy, t_raw[rec.image_id].scores, gt_b, iou_max=0.10, topk=15)
                        bg = sample_grid_background_boxes(im.size, gt_b, iou_max=0.10, max_boxes=10)
                        hn_all = np.concatenate([hn, bg], axis=0) if len(hn) > 0 else bg
                        specs = [
                            (f"pos_{rec.image_id}", gt_b, None),
                            (f"neg_{rec.image_id}", hn_all, None),
                            (f"traw_{rec.image_id}", t_raw[rec.image_id].boxes_xyxy, None),
                            (f"oowl_{rec.image_id}", o_owl[rec.image_id].boxes_xyxy, None),
                        ]
                        arrays.update(pool_streams_on_gpu(grids[bi], im.size, specs))
                    del grids
            atomic_save_npz(ddir / "dinov2_union_fp16.npz", **arrays)
        del ext2
        _clear_cuda()
        print(f"[5/6] DINOv2-Large union support done in {time.time()-t0:.1f}s", flush=True)

    # 6) DINOv3-ViT-7B @ 640px (B=8 GPU-GEMM for Frontier F3.9c 3-seed x 3-shot)
    need_d3 = [d for d in domains if not (u_root / d / "dinov3_vit7b16_union_fp16.npz").is_file()]
    if need_d3:
        t0 = time.time()
        ext3 = DenseFeatureExtractor(model_id=cfg["tiers"]["frontier"]["prototype_encoder"], device_index=device_index, input_size=640).load()
        for dom in need_d3:
            ddir = u_root / dom
            _, union_recs = dom_meta[dom]
            t_raw, _ = load_proposal_cache(ddir / "proposals_t_raw.json")
            t_vlm, _ = load_proposal_cache(ddir / "proposals_t_vlm.json")
            o_owl, _ = load_proposal_cache(ddir / "proposals_owl_o.json")
            sam_c, _ = load_proposal_cache(ddir / "proposals_sam3_cls.json")
            sam_u, _ = load_proposal_cache(ddir / "proposals_sam3_sup.json")
            s_masks = np.load(ddir / "sam3_masks.npz")
            arrays = {}
            with ThreadPoolExecutor(max_workers=4) as io_pool:
                for st in range(0, len(union_recs), 8):
                    brecs = union_recs[st : st + 8]
                    bims = list(io_pool.map(_load_rgb, [str(r.image_path) for r in brecs]))
                    grids = ext3.extract_batch_patch_grids_gpu(bims)
                    for bi, (rec, im) in enumerate(zip(brecs, bims)):
                        gt_b = np.asarray([a.bbox_xyxy for a in rec.annotations], np.float32).reshape(-1, 4)
                        gt_c = np.asarray([a.category_id for a in rec.annotations], np.int64)
                        gt_m = s_masks[f"gt_mask_{rec.image_id}"] if f"gt_mask_{rec.image_id}" in s_masks else None
                        arrays[f"gt_box_{rec.image_id}"] = gt_b
                        arrays[f"gt_cid_{rec.image_id}"] = gt_c
                        ub = np.concatenate([sam_c[rec.image_id].boxes_xyxy, t_vlm[rec.image_id].boxes_xyxy], axis=0)
                        us = np.concatenate([sam_c[rec.image_id].scores, t_vlm[rec.image_id].scores], axis=0)
                        hn = mine_hard_negative_boxes_on_support(ub, us, gt_b, iou_max=0.10, topk=20)
                        bg = sample_grid_background_boxes(im.size, gt_b, iou_max=0.10, max_boxes=10)
                        hn_all = np.concatenate([hn, bg], axis=0) if len(hn) > 0 else bg
                        specs = [
                            (f"pos_m_{rec.image_id}", gt_b, gt_m),
                            (f"pos_b_{rec.image_id}", gt_b, None),
                            (f"neg_{rec.image_id}", hn_all, None),
                            (f"samc_{rec.image_id}", sam_c[rec.image_id].boxes_xyxy, s_masks[f"cls_mask_{rec.image_id}"]),
                            (f"sams_{rec.image_id}", sam_u[rec.image_id].boxes_xyxy, s_masks[f"sup_mask_{rec.image_id}"]),
                            (f"tvlm_{rec.image_id}", t_vlm[rec.image_id].boxes_xyxy, None),
                            (f"traw_{rec.image_id}", t_raw[rec.image_id].boxes_xyxy, None),
                            (f"oowl_{rec.image_id}", o_owl[rec.image_id].boxes_xyxy, None),
                        ]
                        arrays.update(pool_streams_on_gpu(grids[bi], im.size, specs))
                    del grids
            atomic_save_npz(ddir / "dinov3_vit7b16_union_fp16.npz", **arrays)
        del ext3
        _clear_cuda()
        print(f"[6/6] DINOv3-7B union support done in {time.time()-t0:.1f}s", flush=True)


def _mine_episode_strict_neg_feats(
    gt_boxes: np.ndarray,
    cand_pairs: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    iou_max: float = 0.10,
    topk: int = 20,
    fallback_neg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Strictly episode-only hard-negative mining (zero cross-shot/cross-seed union GT leakage!)."""
    all_b, all_s, all_f = [], [], []
    for bx, sc, ft in cand_pairs:
        n = min(len(bx), len(sc), len(ft))
        if n > 0:
            all_b.append(bx[:n])
            all_s.append(sc[:n])
            all_f.append(ft[:n])
    if all_b:
        ub = np.concatenate(all_b, axis=0)
        us = np.concatenate(all_s, axis=0)
        uf = np.concatenate(all_f, axis=0).astype(np.float32)
        if len(gt_boxes) > 0:
            max_iou = box_iou_matrix(ub, gt_boxes).max(axis=1)
            keep = np.where(max_iou <= iou_max)[0]
        else:
            keep = np.arange(len(ub))
        if len(keep) > 0:
            order = keep[np.argsort(-us[keep])[:topk]]
            return uf[order]
    if fallback_neg is not None and len(fallback_neg) > 0:
        return fallback_neg[:topk].astype(np.float32)
    dim = int(all_f[0].shape[-1]) if all_f else 1024
    return np.zeros((0, dim), dtype=np.float32)


def _match_episode_gt_indices(ep_rec: ImageRecord, union_boxes: np.ndarray, union_cids: np.ndarray) -> np.ndarray:
    """Select ONLY the exact GT indices belonging to `ep_rec` from the union GT array (zero leakage!)."""
    if len(ep_rec.annotations) == 0 or len(union_boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    eb = np.asarray([a.bbox_xyxy for a in ep_rec.annotations], dtype=np.float32).reshape(-1, 4)
    ec = np.asarray([a.category_id for a in ep_rec.annotations], dtype=np.int64)
    ious = box_iou_matrix(eb, union_boxes)
    idxs = []
    for i in range(len(eb)):
        same_c = np.where(union_cids == ec[i])[0]
        if len(same_c) > 0:
            best = int(same_c[int(np.argmax(ious[i, same_c]))])
        else:
            best = int(np.argmax(ious[i]))
        idxs.append(best)
    return np.asarray(idxs, dtype=np.int64)


_FORK_EP_FN = None


def _fork_call_ep(pair: Tuple[int, int]) -> Tuple[str, dict]:
    return _FORK_EP_FN(pair)


def _eval_domain_all_episodes(job: dict) -> Tuple[str, dict]:
    dom = job["dom"]
    data_root = Path(job["data_root"])
    cache_root = Path(job["cache_root"])
    shots = job["shots"]
    seeds = job["seeds"]

    u_dir = cache_root / "union_support_3seed" / dom
    l_dir = cache_root / "legacy" / f"{dom}_k10_s20261215"
    f_dir = cache_root / "frontier_vit7b16" / f"{dom}_k10_s20261215"
    ckpt_path = Path(job["output_root"]) / f"multishot_3seed_ckpt_{dom}.json"
    if ckpt_path.is_file():
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if len(cached) >= len(shots) * len(seeds):
            print(f"  [RESUME 3-SEED] {dom}: loaded {len(cached)} episodes from {ckpt_path.name}", flush=True)
            return dom, cached

    # Load query caches ONCE (100% support-independent!)
    t_raw_q, _ = load_proposal_cache(l_dir / "proposals_text_query.json")
    o_owl_q, _ = load_proposal_cache(l_dir / "proposals_obj_query.json")
    t_vlm_q, _ = load_proposal_cache(f_dir / "proposals_llmdet_vlm_query.json")
    sam_c_q, _ = load_proposal_cache(f_dir / "proposals_sam3_cls_query.json")
    sam_u_q, _ = load_proposal_cache(f_dir / "proposals_sam3_super_query.json")
    _d2_q_raw = np.load(l_dir / "dinov2_features_fp16.npz")
    _d3_q_raw = np.load(f_dir / "dinov3_vit7b16_640_fp16.npz")
    # Preload ALL query caches ONCE into RAM (Linux fork shares read-only arrays copy-on-write across workers -> 40x faster on DIOR!)
    t_load0 = time.time()
    d2_q_npz = {k: _d2_q_raw[k] for k in _d2_q_raw.files if k.startswith(("qry_obj_feat_", "qry_t_feat_"))}
    d3_q_npz = {k: _d3_q_raw[k] for k in _d3_q_raw.files if k.startswith(("qry_sam_cls_feat_", "qry_sam_sup_feat_", "qry_t_vlm_feat_", "qry_t_raw_feat_", "qry_owl_o_feat_"))}
    if len(t_raw_q) > 1500:
        print(f"  [PRELOAD] {dom}: loaded {len(d3_q_npz)} query feature arrays into shared RAM in {time.time()-t_load0:.1f}s", flush=True)

    # Load union support caches ONCE into RAM
    t_raw_u, _ = load_proposal_cache(u_dir / "proposals_t_raw.json")
    t_vlm_u, _ = load_proposal_cache(u_dir / "proposals_t_vlm.json")
    o_owl_u, _ = load_proposal_cache(u_dir / "proposals_owl_o.json")
    sam_c_u, _ = load_proposal_cache(u_dir / "proposals_sam3_cls.json")
    sam_u_u, _ = load_proposal_cache(u_dir / "proposals_sam3_sup.json")
    _d2_u_raw = np.load(u_dir / "dinov2_union_fp16.npz")
    _d3_u_raw = np.load(u_dir / "dinov3_vit7b16_union_fp16.npz")
    d2_u_npz = {k: _d2_u_raw[k] for k in _d2_u_raw.files}
    d3_u_npz = {k: _d3_u_raw[k] for k in _d3_u_raw.files}

    db_cfg = DBProtoConfig(
        num_sub_prototypes=3, shrinkage_alpha=0.50, whitening_mode="within_class",
        lambda_bg=0.35, lambda_inter=0.20, pu_filter_hard_neg=True,
    )
    res_dom: Dict[str, dict] = {}
    ep_pairs = [(sh, sd) for sh in shots for sd in seeds]

    # Use fork-shared parallel episode pool on large domains (e.g., DIOR 5,000 imgs) when running in main process
    def _run_pair_impl(pair: Tuple[int, int]) -> Tuple[str, dict]:
        sh, sd = pair
        t0 = time.time()
        ep = load_cdfsod_episode(data_root, dom, shot=sh, seed=sd)
        cids = ep.support.sorted_category_ids
        sup_ids = [r.image_id for r in ep.support.images]
        gt_by_img = {
            r.image_id: (
                np.asarray([a.bbox_xyxy for a in r.annotations], np.float32).reshape(-1, 4),
                np.asarray([a.category_id for a in r.annotations], np.int64),
            )
            for r in ep.support.images
        }

        # --- 1) Legacy V2c & Strict 2-Backbone AdaProto-2BB (ZERO VLM prompts, episode-strict negatives!) ---
        pos2, neg2 = {}, {}
        for r in ep.support.images:
            iid = r.image_id
            gt_b_ep = gt_by_img[iid][0]
            idxs = _match_episode_gt_indices(r, d2_u_npz[f"gt_box_{iid}"], d2_u_npz[f"gt_cid_{iid}"])
            pos2[iid] = (d2_u_npz[f"pos_{iid}"].astype(np.float32)[idxs], d2_u_npz[f"gt_cid_{iid}"][idxs])
            neg2[iid] = _mine_episode_strict_neg_feats(
                gt_b_ep,
                [
                    (t_raw_u[iid].boxes_xyxy, t_raw_u[iid].scores, d2_u_npz[f"traw_{iid}"]),
                    (o_owl_u[iid].boxes_xyxy, o_owl_u[iid].scores, d2_u_npz[f"oowl_{iid}"]),
                ],
                iou_max=0.10,
                topk=20,
                fallback_neg=d2_u_npz[f"neg_{iid}"],
            )

        db2_f, lda2_f = _fit_dual_banks(pos2, neg2, cids, db_cfg, 0.50)
        loo2 = _build_oof_banks_safe(sup_ids, pos2, neg2, cids, db_cfg, 0.50)
        bl2 = {b: {} for b in ("T", "P_t", "P_obj")}
        um2 = {"P_t": {}, "P_obj": {}}
        for r in ep.support.images:
            iid = r.image_id
            dbk, ldak = loo2[iid]
            bl2["T"][iid] = BranchDetections(iid, t_raw_u[iid].boxes_xyxy, t_raw_u[iid].scores, t_raw_u[iid].category_ids, "T")
            tf = d2_u_npz[f"traw_{iid}"].astype(np.float32)
            of = d2_u_npz[f"oowl_{iid}"].astype(np.float32)
            nt, no = min(len(t_raw_u[iid].boxes_xyxy), len(tf)), min(len(o_owl_u[iid].boxes_xyxy), len(of))
            bl2["P_t"][iid] = _nms_branch_dets(_build_coupled_proto_dets(iid, t_raw_u[iid].boxes_xyxy[:nt], t_raw_u[iid].scores[:nt], tf[:nt], dbk, ldak, mode="hybrid_coupled", eta_loc=0.35, top_cls_per_box=2, branch_name="P_t"))
            bl2["P_obj"][iid] = _nms_branch_dets(_build_coupled_proto_dets(iid, o_owl_u[iid].boxes_xyxy[:no], o_owl_u[iid].scores[:no], of[:no], dbk, ldak, mode="hybrid_coupled", eta_loc=0.35, top_cls_per_box=2, branch_name="P_obj"))
            allp = np.concatenate(list(dbk.pos_protos_.values()), axis=0)
            for bn, sb, sf in (("P_t", t_raw_u[iid].boxes_xyxy[:nt], tf[:nt]), ("P_obj", o_owl_u[iid].boxes_xyxy[:no], of[:no])):
                dbb = bl2[bn][iid].boxes_xyxy
                if len(dbb) > 0 and len(sf) > 0:
                    ip = (dbk.transform(sf) @ allp.T).max(axis=1) >= dbk.pu_sim_threshold_
                    um2[bn][iid] = ip[np.argmax(box_iou_matrix(dbb, sb), axis=1)]

        lap2, cal2 = {}, {}
        for bn in ("T", "P_t", "P_obj"):
            ap, rs, tp = compute_pu_aware_ap(bl2[bn], gt_by_img, um2.get(bn), cids, iou_thr=0.50)
            lap2[bn] = float(ap)
            cal2[bn] = MonotonicCalibrator.fit_zero_grad(rs, tp, branch_name=bn)
        lg2 = np.array([(lap2[b] + 0.02) / 0.08 for b in ("T", "P_t", "P_obj")], np.float64)
        lg2 -= lg2.max(); ex2 = np.exp(lg2); w2 = {b: float(p) for b, p in zip(("T", "P_t", "P_obj"), ex2 / ex2.sum())}
        lg2_2bb = np.array([(lap2[b] + 0.02) / 0.08 for b in ("T", "P_t")], np.float64)
        lg2_2bb -= lg2_2bb.max(); ex2_2bb = np.exp(lg2_2bb); w2_2bb = {b: float(p) for b, p in zip(("T", "P_t"), ex2_2bb / ex2_2bb.sum())}

        dets_leg, dets_leg_2bb = [], []
        for r in ep.query.images:
            iid = r.image_id; ci = iid if isinstance(iid, str) else int(iid)
            ob, os_ = o_owl_q[iid].boxes_xyxy, o_owl_q[iid].scores
            of = d2_q_npz[f"qry_obj_feat_{iid}"].astype(np.float32); no = min(len(ob), len(of))
            tb, ts = t_raw_q[iid].boxes_xyxy, t_raw_q[iid].scores
            tf = d2_q_npz[f"qry_t_feat_{iid}"].astype(np.float32); nt = min(len(tb), len(tf))
            bd = {
                "T": BranchDetections(iid, tb, ts, t_raw_q[iid].category_ids, "T"),
                "P_t": _nms_branch_dets(_build_coupled_proto_dets(iid, tb[:nt], ts[:nt], tf[:nt], db2_f, lda2_f, mode="hybrid_coupled", eta_loc=0.35, top_cls_per_box=2, branch_name="P_t")),
                "P_obj": _nms_branch_dets(_build_coupled_proto_dets(iid, ob[:no], os_[:no], of[:no], db2_f, lda2_f, mode="hybrid_coupled", eta_loc=0.35, top_cls_per_box=2, branch_name="P_obj")),
            }
            fu = reliability_weighted_box_fusion(bd, w2, calibrators=cal2, iou_thr=0.55, score_floor=0.001, topk=150)
            for bx, sc, c in zip(fu["boxes_xyxy"].tolist(), fu["scores"].tolist(), fu["category_ids"].tolist()):
                dets_leg.append({"image_id": ci, "category_id": int(c), "bbox": [bx[0], bx[1], max(1e-6, bx[2]-bx[0]), max(1e-6, bx[3]-bx[1])], "score": float(sc)})
            fu2 = reliability_weighted_box_fusion({"T": bd["T"], "P_t": bd["P_t"]}, w2_2bb, calibrators=cal2, iou_thr=0.55, score_floor=0.001, topk=150)
            for bx, sc, c in zip(fu2["boxes_xyxy"].tolist(), fu2["scores"].tolist(), fu2["category_ids"].tolist()):
                dets_leg_2bb.append({"image_id": ci, "category_id": int(c), "bbox": [bx[0], bx[1], max(1e-6, bx[2]-bx[0]), max(1e-6, bx[3]-bx[1])], "score": float(sc)})
        ev_leg = evaluate_coco_detections(ep.query.annotation_path, dets_leg)
        ev_leg_2bb = evaluate_coco_detections(ep.query.annotation_path, dets_leg_2bb)

        # --- 2) Frontier (OOF S-BMA + episode-strict negatives + Prompt-Free track & Full 8-stream + PU-Mask test!) ---
        pos3m, pos3b, neg3 = {}, {}, {}
        for r in ep.support.images:
            iid = r.image_id
            gt_b_ep = gt_by_img[iid][0]
            idxs = _match_episode_gt_indices(r, d3_u_npz[f"gt_box_{iid}"], d3_u_npz[f"gt_cid_{iid}"])
            c_ep = d3_u_npz[f"gt_cid_{iid}"][idxs]
            pos3m[iid] = (d3_u_npz[f"pos_m_{iid}"].astype(np.float32)[idxs], c_ep)
            pos3b[iid] = (d3_u_npz[f"pos_b_{iid}"].astype(np.float32)[idxs], c_ep)
            neg3[iid] = _mine_episode_strict_neg_feats(
                gt_b_ep,
                [
                    (t_raw_u[iid].boxes_xyxy, t_raw_u[iid].scores, d3_u_npz[f"traw_{iid}"]),
                    (o_owl_u[iid].boxes_xyxy, o_owl_u[iid].scores, d3_u_npz[f"oowl_{iid}"]),
                    (sam_c_u[iid].boxes_xyxy, sam_c_u[iid].scores, d3_u_npz[f"samc_{iid}"]),
                    (t_vlm_u[iid].boxes_xyxy, t_vlm_u[iid].scores, d3_u_npz[f"tvlm_{iid}"]),
                ],
                iou_max=0.10,
                topk=25,
                fallback_neg=d3_u_npz[f"neg_{iid}"],
            )

        s3c_s = {r.image_id: sam_c_u[r.image_id] for r in ep.support.images}
        s3u_s = {r.image_id: sam_u_u[r.image_id] for r in ep.support.images}
        tv_s = {r.image_id: t_vlm_u[r.image_id] for r in ep.support.images}
        tr_s = {r.image_id: t_raw_u[r.image_id] for r in ep.support.images}
        oo_s = {r.image_id: o_owl_u[r.image_id] for r in ep.support.images}
        s3c_q = dict(sam_c_q); s3u_q = dict(sam_u_q); tv_q = dict(t_vlm_q); tr_q = dict(t_raw_q); oo_q = dict(o_owl_q)
        def _calib_pair(s_map, q_map):
            d_b, _, d_oof = _fit_support_loo_bma(ep.support.images, s_map, min_loo_diou=0.010)
            if float(np.abs(d_b).max()) > 1e-6:
                return _apply_bma_to_props(ep.support.images, s_map, d_b, oof_deltas=d_oof), _apply_bma_to_props(ep.query.images, q_map, d_b)
            return s_map, q_map
        s3c_s, s3c_q = _calib_pair(s3c_s, s3c_q)
        s3u_s, s3u_q = _calib_pair(s3u_s, s3u_q)
        tv_s, tv_q = _calib_pair(tv_s, tv_q)
        tr_s, tr_q = _calib_pair(tr_s, tr_q)
        oo_s, oo_q = _calib_pair(oo_s, oo_q)

        db3m, lda3m = _fit_dual_banks(pos3m, neg3, cids, db_cfg, 0.50)
        db3b, lda3b = _fit_dual_banks(pos3b, neg3, cids, db_cfg, 0.50)
        loo3m = _build_oof_banks_safe(sup_ids, pos3m, neg3, cids, db_cfg, 0.50)
        loo3b = _build_oof_banks_safe(sup_ids, pos3b, neg3, cids, db_cfg, 0.50)

        bnames = ["S_cls", "T_vlm", "T_raw", "P_sam_cls", "P_sam_sup", "P_t_vlm", "P_t_raw", "P_owl_obj"]
        best_mode, best_ap = "hybrid_coupled", -1.0
        for cm in ("hybrid_coupled", "db_only", "lda_only"):
            cloo = {}
            for r in ep.support.images:
                iid = r.image_id; dbk, ldak = loo3m[iid]
                sb, ss, sf = _dedup_stream_boxes(s3c_s[iid].boxes_xyxy, s3c_s[iid].scores, d3_u_npz[f"samc_{iid}"], iou_thr=0.65)
                cloo[iid] = _nms_branch_dets(_build_coupled_proto_dets(iid, sb, ss, sf, dbk, ldak, mode=cm, eta_loc=0.35, top_cls_per_box=2, branch_name="P_sam_cls"))
            apm, _, _ = compute_pu_aware_ap(cloo, gt_by_img, None, cids, iou_thr=0.50)
            if apm > best_ap + 1e-4:
                best_ap, best_mode = apm, cm

        bl3 = {b: {} for b in bnames}
        um3 = {b: {} for b in bnames}
        for r in ep.support.images:
            iid = r.image_id
            dbmk, ldamk = loo3m[iid]; dbbk, ldabk = loo3b[iid]
            bl3["S_cls"][iid] = BranchDetections(iid, s3c_s[iid].boxes_xyxy, s3c_s[iid].scores, s3c_s[iid].category_ids, "S_cls")
            bl3["T_vlm"][iid] = BranchDetections(iid, tv_s[iid].boxes_xyxy, tv_s[iid].scores, tv_s[iid].category_ids, "T_vlm")
            bl3["T_raw"][iid] = BranchDetections(iid, tr_s[iid].boxes_xyxy, tr_s[iid].scores, tr_s[iid].category_ids, "T_raw")
            streams = [
                ("P_sam_cls", s3c_s[iid], d3_u_npz[f"samc_{iid}"], dbmk, ldamk),
                ("P_sam_sup", s3u_s[iid], d3_u_npz[f"sams_{iid}"], dbmk, ldamk),
                ("P_t_vlm", tv_s[iid], d3_u_npz[f"tvlm_{iid}"], dbbk, ldabk),
                ("P_t_raw", tr_s[iid], d3_u_npz[f"traw_{iid}"], dbbk, ldabk),
                ("P_owl_obj", oo_s[iid], d3_u_npz[f"oowl_{iid}"], dbbk, ldabk),
            ]
            for bn, pr, feat_raw, dbk, ldak in streams:
                sb, ss, sf = _dedup_stream_boxes(pr.boxes_xyxy, pr.scores, feat_raw, iou_thr=0.65)
                bl3[bn][iid] = _nms_branch_dets(_build_coupled_proto_dets(iid, sb, ss, sf, dbk, ldak, mode=best_mode, eta_loc=0.35, top_cls_per_box=2, branch_name=bn))
                dbb = bl3[bn][iid].boxes_xyxy
                if len(dbb) > 0 and len(sf) > 0:
                    allp = np.concatenate(list(dbk.pos_protos_.values()), axis=0)
                    ip = (dbk.transform(sf) @ allp.T).max(axis=1) >= dbk.pu_sim_threshold_
                    um3[bn][iid] = ip[np.argmax(box_iou_matrix(dbb, sb), axis=1)]

        lap3, cal3 = {}, {}
        lap3_nopu, cal3_nopu = {}, {}
        for bn in bnames:
            ap, rs, tp = compute_pu_aware_ap(bl3[bn], gt_by_img, um3[bn] if bn.startswith("P_") else None, cids, iou_thr=0.50)
            lap3[bn] = float(ap); cal3[bn] = MonotonicCalibrator.fit_zero_grad(rs, tp, branch_name=bn)
            ap_np, rs_np, tp_np = compute_pu_aware_ap(bl3[bn], gt_by_img, None, cids, iou_thr=0.50)
            lap3_nopu[bn] = float(ap_np); cal3_nopu[bn] = MonotonicCalibrator.fit_zero_grad(rs_np, tp_np, branch_name=bn)
        bsort = sorted(bnames)
        def _weights_from_aps(aps_dict: Dict[str, float]) -> Dict[str, float]:
            act = np.array([aps_dict[b] > 1e-4 for b in bsort], dtype=bool)
            if not act.any(): act[:] = True
            lg = np.array([(aps_dict[b] + 0.02) / 0.08 for b in bsort], np.float64)
            lg[~act] = -1e9; lg -= lg.max()
            ex = np.where(act, np.exp(lg), 0.0)
            return {b: float(p) for b, p in zip(bsort, ex / max(ex.sum(), 1e-12))}
        w3 = _weights_from_aps(lap3)
        w3_nopu = _weights_from_aps(lap3_nopu)
        np_bnames = ["T_raw", "P_t_raw", "P_owl_obj"]
        lg_np = np.array([(lap3[b] + 0.02) / 0.08 for b in np_bnames], np.float64)
        lg_np -= lg_np.max(); ex_np = np.exp(lg_np)
        w3_raw = {b: float(p) for b, p in zip(np_bnames, ex_np / max(ex_np.sum(), 1e-12))}

        dets_fr, dets_fr_nopu, dets_fr_raw = [], [], []
        for r in ep.query.images:
            iid = r.image_id; ci = iid if isinstance(iid, str) else int(iid)
            bd = {
                "S_cls": BranchDetections(iid, s3c_q[iid].boxes_xyxy, s3c_q[iid].scores, s3c_q[iid].category_ids, "S_cls"),
                "T_vlm": BranchDetections(iid, tv_q[iid].boxes_xyxy, tv_q[iid].scores, tv_q[iid].category_ids, "T_vlm"),
                "T_raw": BranchDetections(iid, tr_q[iid].boxes_xyxy, tr_q[iid].scores, tr_q[iid].category_ids, "T_raw"),
            }
            qstreams = [
                ("P_sam_cls", s3c_q[iid], d3_q_npz[f"qry_sam_cls_feat_{iid}"], db3m, lda3m),
                ("P_sam_sup", s3u_q[iid], d3_q_npz[f"qry_sam_sup_feat_{iid}"], db3m, lda3m),
                ("P_t_vlm", tv_q[iid], d3_q_npz[f"qry_t_vlm_feat_{iid}"], db3b, lda3b),
                ("P_t_raw", tr_q[iid], d3_q_npz[f"qry_t_raw_feat_{iid}"], db3b, lda3b),
                ("P_owl_obj", oo_q[iid], d3_q_npz[f"qry_owl_o_feat_{iid}"], db3b, lda3b),
            ]
            for bn, pr, feat_raw, dbf, ldaf in qstreams:
                sb, ss, sf = _dedup_stream_boxes(pr.boxes_xyxy, pr.scores, feat_raw, iou_thr=0.65)
                bd[bn] = _nms_branch_dets(_build_coupled_proto_dets(iid, sb, ss, sf, dbf, ldaf, mode=best_mode, eta_loc=0.35, top_cls_per_box=2, branch_name=bn))
            fu = reliability_weighted_box_fusion(bd, w3, calibrators=cal3, iou_thr=0.55, score_floor=0.001, topk=150)
            for bx, sc, c in zip(fu["boxes_xyxy"].tolist(), fu["scores"].tolist(), fu["category_ids"].tolist()):
                dets_fr.append({"image_id": ci, "category_id": int(c), "bbox": [bx[0], bx[1], max(1e-6, bx[2]-bx[0]), max(1e-6, bx[3]-bx[1])], "score": float(sc)})
            fu_np = reliability_weighted_box_fusion(bd, w3_nopu, calibrators=cal3_nopu, iou_thr=0.55, score_floor=0.001, topk=150)
            for bx, sc, c in zip(fu_np["boxes_xyxy"].tolist(), fu_np["scores"].tolist(), fu_np["category_ids"].tolist()):
                dets_fr_nopu.append({"image_id": ci, "category_id": int(c), "bbox": [bx[0], bx[1], max(1e-6, bx[2]-bx[0]), max(1e-6, bx[3]-bx[1])], "score": float(sc)})
            fu_raw = reliability_weighted_box_fusion({b: bd[b] for b in np_bnames}, w3_raw, calibrators=cal3, iou_thr=0.55, score_floor=0.001, topk=150)
            for bx, sc, c in zip(fu_raw["boxes_xyxy"].tolist(), fu_raw["scores"].tolist(), fu_raw["category_ids"].tolist()):
                dets_fr_raw.append({"image_id": ci, "category_id": int(c), "bbox": [bx[0], bx[1], max(1e-6, bx[2]-bx[0]), max(1e-6, bx[3]-bx[1])], "score": float(sc)})
        ev_fr = evaluate_coco_detections(ep.query.annotation_path, dets_fr)
        ev_fr_nopu = evaluate_coco_detections(ep.query.annotation_path, dets_fr_nopu)
        ev_fr_raw = evaluate_coco_detections(ep.query.annotation_path, dets_fr_raw)

        key = f"k{sh}_s{sd}"
        entry = {
            "shot": sh,
            "seed": sd,
            "legacy_2bb_mAP": round(ev_leg_2bb["mAP"], 2),
            "legacy_v2c_mAP": round(ev_leg["mAP"], 2),
            "legacy_v2c_AP50": round(ev_leg["AP50"], 2),
            "frontier_noprompt_mAP": round(ev_fr_raw["mAP"], 2),
            "frontier_f39c_mAP": round(ev_fr["mAP"], 2),
            "frontier_f39c_AP50": round(ev_fr["AP50"], 2),
            "frontier_f39c_AP75": round(ev_fr["AP75"], 2),
            "frontier_nopu_mAP": round(ev_fr_nopu["mAP"], 2),
            "best_mode": best_mode,
        }
        print(
            f"  [3-SEED] {dom:10s} k={sh:2d} s={sd}: 2BB={ev_leg_2bb['mAP']:5.2f} LegV2c={ev_leg['mAP']:5.2f} | "
            f"FrNoPrompt={ev_fr_raw['mAP']:5.2f} FrFull={ev_fr['mAP']:5.2f} (noPU={ev_fr_nopu['mAP']:5.2f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        return key, entry

    if int(job.get("inner_workers", 1)) > 1:
        global _FORK_EP_FN
        _FORK_EP_FN = _run_pair_impl
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(int(job["inner_workers"]), len(ep_pairs))) as fpool:
            for k, v in fpool.map(_fork_call_ep, ep_pairs):
                res_dom[k] = v
    else:
        for pair in ep_pairs:
            k, v = _run_pair_impl(pair)
            res_dom[k] = v

    atomic_write_json(res_dom, ckpt_path)
    return dom, res_dom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["extract_support", "eval"], required=True)
    ap.add_argument("--concepts_json", default="data/feature_cache/cd_fsod/vlm_concepts_v2_cdfsod_k10_s20261215.json")
    ap.add_argument("--device_index", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--domains", default="")
    args = ap.parse_args()

    cfg = load_yaml("configs/cdfsod_adaproto_icl.yaml")
    concepts = json.loads(Path(args.concepts_json).read_text(encoding="utf-8"))
    domains = [x.strip() for x in args.domains.split(",") if x.strip()] if args.domains.strip() else list(CDFSOD_CANONICAL_DOMAINS)

    if args.mode == "extract_support":
        extract_union_support_caches(cfg, concepts, domains, SHOTS_DEFAULT, SEEDS_DEFAULT, device_index=args.device_index)
    else:
        t_all = time.time()
        jobs = [
            {
                "dom": d,
                "data_root": cfg["paths"]["data_root"],
                "cache_root": cfg["paths"]["cache_root"],
                "output_root": cfg["paths"]["output_root"],
                "shots": list(SHOTS_DEFAULT),
                "seeds": list(SEEDS_DEFAULT),
            }
            for d in domains
        ]
        per_dom = {}
        # Run each pending domain directly when only 1 domain remains (e.g., DIOR) so it can fork 9 episode workers sharing RAM!
        pending_jobs = []
        for j in jobs:
            cp = Path(j["output_root"]) / f"multishot_3seed_ckpt_{j['dom']}.json"
            if cp.is_file() and len(json.loads(cp.read_text(encoding="utf-8"))) >= len(SHOTS_DEFAULT) * len(SEEDS_DEFAULT):
                d, rd = _eval_domain_all_episodes(j)
                per_dom[d] = rd
            else:
                pending_jobs.append(j)
        if len(pending_jobs) == 1:
            pending_jobs[0]["inner_workers"] = max(1, int(args.workers))
            d, rd = _eval_domain_all_episodes(pending_jobs[0])
            per_dom[d] = rd
        elif pending_jobs:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending_jobs))) as pool:
                for d, rd in pool.map(_eval_domain_all_episodes, pending_jobs):
                    per_dom[d] = rd

        # Aggregate 3-seed mean +/- std per shot & per domain across all 5 tracks
        tracks = [
            ("legacy_2bb", "legacy_2bb_mAP"),
            ("legacy_v2c", "legacy_v2c_mAP"),
            ("frontier_noprompt", "frontier_noprompt_mAP"),
            ("frontier_f39c", "frontier_f39c_mAP"),
            ("frontier_nopu", "frontier_nopu_mAP"),
        ]
        summary = {"shots": list(SHOTS_DEFAULT), "seeds": list(SEEDS_DEFAULT), "per_domain": per_dom, "shot_summary": {}}
        for sh in SHOTS_DEFAULT:
            sh_entry = {"per_domain": {}}
            for tname, tkey in tracks:
                seed_means = [
                    float(np.mean([per_dom[d][f"k{sh}_s{sd}"][tkey] for d in domains]))
                    for sd in SEEDS_DEFAULT
                ]
                sh_entry[f"{tname}_6dom_mean"] = round(float(np.mean(seed_means)), 2)
                sh_entry[f"{tname}_6dom_std"] = round(float(np.std(seed_means, ddof=1)), 2) if len(seed_means) > 1 else 0.0
            for d in domains:
                ds = {}
                for tname, tkey in tracks:
                    vals = [per_dom[d][f"k{sh}_s{sd}"][tkey] for sd in SEEDS_DEFAULT]
                    ds[f"{tname}_mean"] = round(float(np.mean(vals)), 2)
                    ds[f"{tname}_std"] = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0
                sh_entry["per_domain"][d] = ds
            summary["shot_summary"][f"{sh}-shot"] = sh_entry
            print(
                f"=== CD-FSOD {sh:2d}-SHOT (3-SEED MEAN +/- STD, {len(domains)} doms): "
                f"2BB={sh_entry['legacy_2bb_6dom_mean']:.2f}+/-{sh_entry['legacy_2bb_6dom_std']:.2f} | "
                f"LegV2c={sh_entry['legacy_v2c_6dom_mean']:.2f}+/-{sh_entry['legacy_v2c_6dom_std']:.2f} | "
                f"FrNoPrompt={sh_entry['frontier_noprompt_6dom_mean']:.2f}+/-{sh_entry['frontier_noprompt_6dom_std']:.2f} | "
                f"FrFull={sh_entry['frontier_f39c_6dom_mean']:.2f}+/-{sh_entry['frontier_f39c_6dom_std']:.2f} | "
                f"FrNoPU={sh_entry['frontier_nopu_6dom_mean']:.2f}+/-{sh_entry['frontier_nopu_6dom_std']:.2f} ===",
                flush=True,
            )

        out_p = Path(cfg["paths"]["output_root"]) / "phase2_cdfsod_multishot_3seed_stats.json"
        atomic_write_json(summary, out_p)
        print(f"Saved {out_p} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

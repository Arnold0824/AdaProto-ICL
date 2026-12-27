#!/usr/bin/env python3
"""Stage F1 & F2: Tier-Frontier Dual-GPU Proposal, Mask & DINOv3-7B Feature Caching.

Strictly isolates `support` and `query` caches (`*_support.json` vs `*_query.json`) to guarantee
zero `image_id` collisions.

Pipeline per GPU shard (each heavy model loaded ONCE across all domains in shard):
  - F1a: VLM-Prompted `LLMDet-Large` (using Stage F0 support-induced `class_prompts` + `super_concept`).
  - F1b: `SAM 3` open-concept detection with VLM `class_prompts` + domain `super_concept` high-recall
         discovery + support GT foreground mask extraction. Saves compact [40, 40] fractional patch-grid
         masks (5,000x smaller than full-res masks, lossless for DINOv3-7B 640px patch pooling!).
  - F2 : `DINOv3-ViT-7B` (4096-D, 640px -> 40x40 grid) mask-weighted foreground feature extraction on
         support GTs, support hard negatives, and ALL candidate pools (LLMDet-VLM, SAM3-Class, SAM3-Super,
         and Phase-1 OWLv2 visual + objectness proposals!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache, save_proposal_cache, tighten_box_with_mask
from src.engines.feature_extractor import (
    DenseFeatureExtractor,
    mine_hard_negative_boxes_on_support,
    pool_streams_on_gpu,
    sample_grid_background_boxes,
)
from src.engines.text_detectors import ZeroShotTextDetector
from src.engines.visual_engines import SAM3ExemplarEngine
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import l2_normalize, pool_mask_weighted_features
from src.utils import atomic_save_npz, atomic_write_json, clip_boxes_xyxy, load_yaml, seed_everything


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fast_gpu_sam3_postprocess(
    outputs,
    im_wh: Tuple[int, int],
    threshold: float,
    mask_threshold: float = 0.50,
    grid_hw: Tuple[int, int] = (40, 40),
    tighten_with_mask: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GPU-native SAM 3 post-processing (~40x faster than HF full-res int64 mask upsampling).

    Computes exact `sigmoid(pred_logits) * sigmoid(presence_logits)` scores and scales
    `pred_boxes` identically to `Sam3ImageProcessor.post_process_instance_segmentation`,
    while performing vectorized mask-box tightening directly at native 288x288 resolution
    on GPU and single-shot area downsampling to `grid_hw` (40x40 uint8).
    """
    w_img, h_img = float(im_wh[0]), float(im_wh[1])
    pred_logits = outputs.pred_logits[0].float()  # [Q]
    pred_boxes = outputs.pred_boxes[0].float()  # [Q, 4] normalized xyxy
    pred_masks = outputs.pred_masks[0].float()  # [Q, Hm, Wm]
    presence_logits = getattr(outputs, "presence_logits", None)

    scores = pred_logits.sigmoid()
    if presence_logits is not None:
        scores = scores * presence_logits[0].float().sigmoid()

    keep = scores > float(threshold)
    if not keep.any():
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, grid_hw[0], grid_hw[1]), dtype=np.uint8),
        )

    s_keep = scores[keep]
    b_keep = pred_boxes[keep].clone()
    b_keep[:, 0] = (b_keep[:, 0] * w_img).clamp(0.0, w_img)
    b_keep[:, 1] = (b_keep[:, 1] * h_img).clamp(0.0, h_img)
    b_keep[:, 2] = (b_keep[:, 2] * w_img).clamp(0.0, w_img)
    b_keep[:, 3] = (b_keep[:, 3] * h_img).clamp(0.0, h_img)

    m_bin = pred_masks[keep].sigmoid() > float(mask_threshold)  # [K, Hm, Wm] bool on GPU
    Hm, Wm = m_bin.shape[-2], m_bin.shape[-1]

    if tighten_with_mask and m_bin.shape[0] > 0:
        ys_any = m_bin.any(dim=-1)  # [K, Hm]
        xs_any = m_bin.any(dim=-2)  # [K, Wm]
        has_fg = ys_any.any(dim=-1) & xs_any.any(dim=-1)
        if has_fg.any():
            y1 = ys_any.to(torch.int64).argmax(dim=-1).float() * (h_img / float(Hm))
            y2 = (Hm - ys_any.flip(-1).to(torch.int64).argmax(dim=-1)).float() * (h_img / float(Hm))
            x1 = xs_any.to(torch.int64).argmax(dim=-1).float() * (w_img / float(Wm))
            x2 = (Wm - xs_any.flip(-1).to(torch.int64).argmax(dim=-1)).float() * (w_img / float(Wm))
            m_box = torch.stack([x1, y1, x2, y2], dim=-1)
            m_box[:, 0::2] = m_box[:, 0::2].clamp(0.0, w_img)
            m_box[:, 1::2] = m_box[:, 1::2].clamp(0.0, h_img)

            # Vectorized guard matching `tighten_box_with_mask` (IoU >= 0.35, 0.25 <= area_ratio <= 1.25)
            ix1 = torch.maximum(b_keep[:, 0], m_box[:, 0])
            iy1 = torch.maximum(b_keep[:, 1], m_box[:, 1])
            ix2 = torch.minimum(b_keep[:, 2], m_box[:, 2])
            iy2 = torch.minimum(b_keep[:, 3], m_box[:, 3])
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            area_b = (b_keep[:, 2] - b_keep[:, 0]).clamp(min=1e-6) * (b_keep[:, 3] - b_keep[:, 1]).clamp(min=1e-6)
            area_m = (m_box[:, 2] - m_box[:, 0]).clamp(min=1e-6) * (m_box[:, 3] - m_box[:, 1]).clamp(min=1e-6)
            iou = inter / (area_b + area_m - inter + 1e-6)
            ratio = area_m / area_b
            valid = has_fg & (iou >= 0.35) & (ratio >= 0.25) & (ratio <= 1.25)
            b_keep = torch.where(valid.unsqueeze(-1), m_box, b_keep)

    grid_masks = (
        F.interpolate(m_bin.float().unsqueeze(1), size=grid_hw, mode="area")
        .squeeze(1)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return (
        b_keep.cpu().numpy().astype(np.float32),
        s_keep.cpu().numpy().astype(np.float32),
        grid_masks,
    )


def _to_coco(props: Dict[int, ProposalSet]) -> List[dict]:
    dets = []
    for iid, p in props.items():
        clean_iid = iid if isinstance(iid, str) else int(iid)
        for b, s, c in zip(p.boxes_xyxy.tolist(), p.scores.tolist(), p.category_ids.tolist()):
            if int(c) < 0:
                continue
            dets.append(
                {
                    "image_id": clean_iid,
                    "category_id": int(c),
                    "bbox": [b[0], b[1], max(1e-6, b[2] - b[0]), max(1e-6, b[3] - b[1])],
                    "score": float(s),
                }
            )
    return dets


@torch.no_grad()
def _run_sam3_split(
    sam3: SAM3ExemplarEngine,
    records,
    cat_prompts: Dict[int, str],
    super_concept: str,
    extract_gt_masks: bool = False,
    grid_hw: Tuple[int, int] = (40, 40),
    score_thr: float = 0.08,
    topk: int = 150,
) -> Tuple[Dict[int, ProposalSet], Dict[int, ProposalSet], Dict[str, np.ndarray]]:
    """Run SAM 3 ONCE per image: per-class concepts + super_concept + optional GT masks (GPU-native)."""
    sam3.load()
    assert sam3.processor is not None and sam3.model is not None
    use_cuda = "cuda" in sam3.device

    sorted_cids = sorted(cat_prompts.keys())
    prompt_list = [cat_prompts[c] for c in sorted_cids]
    has_sup = bool(super_concept.strip())
    if has_sup:
        prompt_list.append(super_concept.strip())
    n_p = len(prompt_list)

    # Pre-encode prompt chunks of <=11 prompts cleanly ONCE per domain (6.11x faster decoder, zero ModelOutput slicing!)
    chunk_p = 11
    text_chunks = []
    for st_p in range(0, n_p, chunk_p):
        ed_p = min(n_p, st_p + chunk_p)
        t_in = sam3.processor(text=prompt_list[st_p:ed_p], return_tensors="pt", padding=True)
        t_ids = t_in["input_ids"].to(sam3.device)
        t_mask = t_in["attention_mask"].to(sam3.device)
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=sam3.amp_dtype, enabled=use_cuda):
            t_emb = sam3.model.get_text_features(input_ids=t_ids, attention_mask=t_mask, return_dict=True)
        text_chunks.append((st_p, ed_p, t_emb, t_mask))

    cls_props: Dict[int, ProposalSet] = {}
    sup_props: Dict[int, ProposalSet] = {}
    mask_arrays: Dict[str, np.ndarray] = {}

    for rec in records:
        im = Image.open(rec.image_path).convert("RGB")
        im_wh = (im.width, im.height)
        img_enc = sam3.processor(images=im, return_tensors="pt")
        orig_sizes = img_enc.get("original_sizes")
        pixel_values = img_enc["pixel_values"].to(sam3.device)
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=sam3.amp_dtype, enabled=use_cuda):
            vision_embeds = sam3.model.get_vision_features(pixel_values)

        # 1) Batched per-class + super_concept decoding across pre-encoded chunks
        b_chunks: List[np.ndarray] = []
        s_chunks: List[np.ndarray] = []
        c_chunks: List[np.ndarray] = []
        m_chunks: List[np.ndarray] = []
        sb_arr = np.zeros((0, 4), dtype=np.float32)
        ss_arr = np.zeros((0,), dtype=np.float32)
        sc_arr = np.zeros((0,), dtype=np.int64)
        sm_arr = np.zeros((0, grid_hw[0], grid_hw[1]), dtype=np.uint8)

        class _SliceOut:
            def __init__(self, bo, idx: int):
                self.pred_logits = bo.pred_logits[idx : idx + 1]
                self.pred_boxes = bo.pred_boxes[idx : idx + 1]
                self.pred_masks = bo.pred_masks[idx : idx + 1]
                pl = getattr(bo, "presence_logits", None)
                self.presence_logits = pl[idx : idx + 1] if pl is not None else None

        for st_p, ed_p, te_sub, tm_sub in text_chunks:
            cur_n = ed_p - st_p
            with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=sam3.amp_dtype, enabled=use_cuda):
                ve_b = deepcopy(vision_embeds)
                for k, v in ve_b.items():
                    if torch.is_tensor(v):
                        ve_b[k] = v.expand(cur_n, *v.shape[1:])
                    elif isinstance(v, (list, tuple)):
                        ve_b[k] = type(v)(x.expand(cur_n, *x.shape[1:]) if torch.is_tensor(x) else x for x in v)
                batched_out = sam3.model(vision_embeds=ve_b, text_embeds=te_sub, attention_mask=tm_sub)

            for loc_i, glob_i in enumerate(range(st_p, ed_p)):
                if glob_i < len(sorted_cids):
                    cid = sorted_cids[glob_i]
                    b_np, s_np, m_np = _fast_gpu_sam3_postprocess(
                        _SliceOut(batched_out, loc_i), im_wh=im_wh, threshold=score_thr, mask_threshold=0.50, grid_hw=grid_hw, tighten_with_mask=True
                    )
                    if len(s_np) == 0:
                        continue
                    b_chunks.append(b_np)
                    s_chunks.append(s_np)
                    c_chunks.append(np.full((len(s_np),), int(cid), dtype=np.int64))
                    m_chunks.append(m_np)
                else:
                    sb_np, ss_np, sm_np = _fast_gpu_sam3_postprocess(
                        _SliceOut(batched_out, loc_i),
                        im_wh=im_wh,
                        threshold=max(0.05, score_thr * 0.75),
                        mask_threshold=0.50,
                        grid_hw=grid_hw,
                        tighten_with_mask=True,
                    )
                    if len(ss_np) > 0:
                        order_s = np.argsort(-ss_np)[:topk]
                        sb_arr = sb_np[order_s]
                        ss_arr = ss_np[order_s]
                        sc_arr = np.full((len(ss_arr),), -1, dtype=np.int64)
                        sm_arr = sm_np[order_s]

        if b_chunks:
            b_arr = np.concatenate(b_chunks, axis=0)
            s_arr = np.concatenate(s_chunks, axis=0)
            c_arr = np.concatenate(c_chunks, axis=0)
            m_arr = np.concatenate(m_chunks, axis=0)
            if len(s_arr) > topk:
                order = np.argsort(-s_arr)[:topk]
                b_arr, s_arr, c_arr, m_arr = b_arr[order], s_arr[order], c_arr[order], m_arr[order]
            else:
                order = np.argsort(-s_arr)
                b_arr, s_arr, c_arr, m_arr = b_arr[order], s_arr[order], c_arr[order], m_arr[order]
        else:
            b_arr = np.zeros((0, 4), dtype=np.float32)
            s_arr = np.zeros((0,), dtype=np.float32)
            c_arr = np.zeros((0,), dtype=np.int64)
            m_arr = np.zeros((0, grid_hw[0], grid_hw[1]), dtype=np.uint8)

        cls_props[rec.image_id] = ProposalSet(rec.image_id, b_arr, s_arr, c_arr, "sam3_class")
        mask_arrays[f"cls_mask_{rec.image_id}"] = m_arr

        sup_props[rec.image_id] = ProposalSet(rec.image_id, sb_arr, ss_arr, sc_arr, "sam3_super")
        mask_arrays[f"sup_mask_{rec.image_id}"] = sm_arr

        # 3) Optional support GT mask extraction (for mask-purified DB-Proto positive prototypes!)
        if extract_gt_masks and rec.annotations:
            gt_ms: List[np.ndarray] = []
            for ann in rec.annotations:
                b = np.asarray(ann.bbox_xyxy, dtype=np.float32)
                try:
                    box_in = sam3.processor(
                        input_boxes=[[b.tolist()]],
                        input_boxes_labels=[[1]],
                        original_sizes=orig_sizes,
                        return_tensors="pt",
                    )
                    fk = {
                        k: v.to(sam3.device) if torch.is_tensor(v) else v
                        for k, v in box_in.items()
                        if k not in {"pixel_values", "original_sizes"}
                    }
                    with torch.amp.autocast(
                        device_type="cuda" if use_cuda else "cpu", dtype=sam3.amp_dtype, enabled=use_cuda
                    ):
                        g_out = sam3.model(vision_embeds=vision_embeds, **fk)
                    gb_np, gs_np, gm_np = _fast_gpu_sam3_postprocess(
                        g_out, im_wh=im_wh, threshold=0.05, mask_threshold=0.50, grid_hw=grid_hw, tighten_with_mask=True
                    )
                    chosen = np.zeros(grid_hw, dtype=np.uint8)
                    if len(gs_np) > 0:
                        # Pick highest-IoU valid mask against GT box `b`
                        ix1 = np.maximum(gb_np[:, 0], b[0])
                        iy1 = np.maximum(gb_np[:, 1], b[1])
                        ix2 = np.minimum(gb_np[:, 2], b[2])
                        iy2 = np.minimum(gb_np[:, 3], b[3])
                        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                        ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                        ag = np.maximum(1e-6, (gb_np[:, 2] - gb_np[:, 0]) * (gb_np[:, 3] - gb_np[:, 1]))
                        ious = inter / (ab + ag - inter + 1e-6)
                        best_i = int(np.argmax(ious))
                        if float(ious[best_i]) >= 0.30:
                            chosen = gm_np[best_i]
                    gt_ms.append(chosen)
                except Exception:
                    gt_ms.append(np.zeros(grid_hw, dtype=np.uint8))
            mask_arrays[f"gt_mask_{rec.image_id}"] = np.stack(gt_ms, axis=0)

    return cls_props, sup_props, mask_arrays


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage F1 & F2 Frontier Vision Caching (SAM3 + VLM-LLMDet + DINOv3-7B).")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--concepts_json", required=True)
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--dinov3_size", type=int, default=640)
    ap.add_argument("--device_index", type=int, default=0)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--domains", default="")
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    tier_cfg = cfg["tiers"]["frontier"]
    data_root = Path(cfg["paths"]["data_root"])
    concepts = json.loads(Path(args.concepts_json).read_text(encoding="utf-8"))
    resume = not args.no_resume
    grid_side = args.dinov3_size // 16
    grid_hw = (grid_side, grid_side)

    all_domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)
    if args.domains.strip():
        want = [x.strip() for x in args.domains.split(",") if x.strip()]
        my_domains = [d for d in want if d in all_domains]
    else:
        my_domains = [d for i, d in enumerate(all_domains) if i % args.num_shards == args.shard_id]
    print(
        f"[FRONTIER] benchmark={args.benchmark} shard={args.shard_id}/{args.num_shards} "
        f"dinov3={args.dinov3_variant}@{args.dinov3_size} domains({len(my_domains)})={my_domains}",
        flush=True,
    )

    episodes = {}
    cache_dirs = {}
    legacy_dirs = {}
    for dom in my_domains:
        episodes[dom] = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        cdir = Path(cfg["paths"]["cache_root"]) / f"frontier_{args.dinov3_variant}" / f"{dom}_k{args.shot}_s{args.seed}"
        cdir.mkdir(parents=True, exist_ok=True)
        cache_dirs[dom] = cdir
        legacy_dirs[dom] = Path(cfg["paths"]["cache_root"]) / "legacy" / f"{dom}_k{args.shot}_s{args.seed}"

    # --- STAGE F1a: VLM-Prompted LLMDet-Large ---
    need_t = [
        d
        for d in my_domains
        if not (
            resume
            and (cache_dirs[d] / "proposals_llmdet_vlm_support.json").is_file()
            and (cache_dirs[d] / "proposals_llmdet_vlm_query.json").is_file()
        )
    ]
    if need_t:
        t0 = time.time()
        print(f"[STAGE F1a] Loading VLM-Prompted LLMDet-Large for {len(need_t)} domains...", flush=True)
        det_t = ZeroShotTextDetector(model_id=tier_cfg["text_detector"], device_index=args.device_index).load()
        for dom in need_t:
            dt0 = time.time()
            ep = episodes[dom]
            cdir = cache_dirs[dom]
            c_info = concepts.get(dom, {})
            custom_p = {int(k): str(v) for k, v in c_info.get("class_prompts", {}).items()}
            p_sup = det_t.predict_images(ep.support.images, ep.support.category_id_to_name, custom_prompts=custom_p)
            p_qry = det_t.predict_images(ep.query.images, ep.support.category_id_to_name, custom_prompts=custom_p)
            save_proposal_cache(p_sup, cdir / "proposals_llmdet_vlm_support.json", {"model": "llmdet_vlm", "split": "support"})
            save_proposal_cache(p_qry, cdir / "proposals_llmdet_vlm_query.json", {"model": "llmdet_vlm", "split": "query"})
            ev = evaluate_coco_detections(ep.query.annotation_path, _to_coco(p_qry))
            print(
                f"  [F1a LLMDet-VLM] {dom:26s}: mAP={ev['mAP']:5.2f} AP50={ev['AP50']:5.2f} AR={ev['AR100']:5.1f} ({time.time()-dt0:.1f}s)",
                flush=True,
            )
        del det_t
        _clear_cuda()
        print(f"[STAGE F1a] Finished VLM-LLMDet in {time.time() - t0:.1f}s", flush=True)

    # --- STAGE F1b: SAM 3 (VLM class concepts + super_concept + GT masks + query masks) ---
    need_s = [
        d
        for d in my_domains
        if not (
            resume
            and (cache_dirs[d] / "proposals_sam3_cls_support.json").is_file()
            and (cache_dirs[d] / "proposals_sam3_cls_query.json").is_file()
            and (cache_dirs[d] / "sam3_masks_support.npz").is_file()
            and (cache_dirs[d] / "sam3_masks_query.npz").is_file()
        )
    ]
    if need_s:
        t0 = time.time()
        print(f"[STAGE F1b] Loading SAM 3 ({tier_cfg['visual_engine']}) for {len(need_s)} domains...", flush=True)
        sam3 = SAM3ExemplarEngine(model_id=tier_cfg["visual_engine"], device_index=args.device_index).load()
        for dom in need_s:
            dt0 = time.time()
            ep = episodes[dom]
            cdir = cache_dirs[dom]
            c_info = concepts.get(dom, {})
            cat_map = ep.support.category_id_to_name
            custom_p = {
                cid: str(c_info.get("class_prompts", {}).get(str(cid), cat_map[cid])).strip() or cat_map[cid]
                for cid in sorted(cat_map.keys())
            }
            super_c = str(c_info.get("super_concept", "")).strip()

            s_cls, s_sup, s_masks = _run_sam3_split(
                sam3, ep.support.images, custom_p, super_c, extract_gt_masks=True, grid_hw=grid_hw
            )
            q_cls, q_sup, q_masks = _run_sam3_split(
                sam3, ep.query.images, custom_p, super_c, extract_gt_masks=False, grid_hw=grid_hw
            )
            save_proposal_cache(s_cls, cdir / "proposals_sam3_cls_support.json", {"model": "sam3_cls", "split": "support"})
            save_proposal_cache(q_cls, cdir / "proposals_sam3_cls_query.json", {"model": "sam3_cls", "split": "query"})
            save_proposal_cache(s_sup, cdir / "proposals_sam3_super_support.json", {"model": "sam3_super", "split": "support"})
            save_proposal_cache(q_sup, cdir / "proposals_sam3_super_query.json", {"model": "sam3_super", "split": "query"})
            atomic_save_npz(cdir / "sam3_masks_support.npz", **s_masks)
            atomic_save_npz(cdir / "sam3_masks_query.npz", **q_masks)
            ev = evaluate_coco_detections(ep.query.annotation_path, _to_coco(q_cls))
            print(
                f"  [F1b SAM3-VLM]   {dom:26s}: mAP={ev['mAP']:5.2f} AP50={ev['AP50']:5.2f} AR={ev['AR100']:5.1f} ({time.time()-dt0:.1f}s)",
                flush=True,
            )
        del sam3
        _clear_cuda()
        print(f"[STAGE F1b] Finished SAM 3 in {time.time() - t0:.1f}s", flush=True)

    # --- STAGE F2: DINOv3-ViT-7B (4096-D @ 640px) Mask-Weighted Feature Cache ---
    feat_fname = f"dinov3_{args.dinov3_variant}_{args.dinov3_size}_fp16.npz"
    need_f = [d for d in my_domains if not (resume and (cache_dirs[d] / feat_fname).is_file())]
    if need_f:
        t0 = time.time()
        enc_id = (
            tier_cfg["prototype_encoder"]
            if args.dinov3_variant == "vit7b16"
            else tier_cfg["prototype_encoder_light"]
        )
        print(f"[STAGE F2] Loading {enc_id} @ {args.dinov3_size}px for {len(need_f)} domains...", flush=True)
        ext = DenseFeatureExtractor(model_id=enc_id, device_index=args.device_index, input_size=args.dinov3_size).load()

        for dom in need_f:
            dt0 = time.time()
            ep = episodes[dom]
            cdir = cache_dirs[dom]
            ldir = legacy_dirs[dom]

            # Load all proposal streams (strictly separated support vs query)
            t_vlm_s, _ = load_proposal_cache(cdir / "proposals_llmdet_vlm_support.json")
            t_vlm_q, _ = load_proposal_cache(cdir / "proposals_llmdet_vlm_query.json")
            sam_c_s, _ = load_proposal_cache(cdir / "proposals_sam3_cls_support.json")
            sam_c_q, _ = load_proposal_cache(cdir / "proposals_sam3_cls_query.json")
            sam_u_s, _ = load_proposal_cache(cdir / "proposals_sam3_super_support.json")
            sam_u_q, _ = load_proposal_cache(cdir / "proposals_sam3_super_query.json")
            s_masks = np.load(cdir / "sam3_masks_support.npz")
            q_masks = np.load(cdir / "sam3_masks_query.npz")

            # Also reuse Phase-1 Legacy LLMDet-Raw + OWLv2 visual + objectness proposals if present
            has_owl = (ldir / "proposals_visual_query.json").is_file()
            has_t_raw = (ldir / "proposals_text_query.json").is_file()
            t_raw_s, _ = load_proposal_cache(ldir / "proposals_text_support.json") if has_t_raw else ({}, {})
            t_raw_q, _ = load_proposal_cache(ldir / "proposals_text_query.json") if has_t_raw else ({}, {})
            owl_v_s, _ = load_proposal_cache(ldir / "proposals_visual_support.json") if has_owl else ({}, {})
            owl_v_q, _ = load_proposal_cache(ldir / "proposals_visual_query.json") if has_owl else ({}, {})
            owl_o_s, _ = load_proposal_cache(ldir / "proposals_obj_support.json") if has_owl else ({}, {})
            owl_o_q, _ = load_proposal_cache(ldir / "proposals_obj_query.json") if has_owl else ({}, {})

            def _load_rgb(path: str) -> Image.Image:
                with Image.open(path) as im_f:
                    return im_f.convert("RGB")

            bs = 8 if "cuda" in ext.device else 1
            arrays: Dict[str, np.ndarray] = {}

            with ThreadPoolExecutor(max_workers=4) as io_pool:
                for st in range(0, len(ep.support.images), bs):
                    batch_recs = ep.support.images[st : st + bs]
                    batch_ims = list(io_pool.map(_load_rgb, [r.image_path for r in batch_recs]))
                    grids_gpu = ext.extract_batch_patch_grids_gpu(batch_ims)
                    for b_i, (rec, im) in enumerate(zip(batch_recs, batch_ims)):
                        grid_g = grids_gpu[b_i]
                        gt_boxes = np.asarray([a.bbox_xyxy for a in rec.annotations], dtype=np.float32).reshape(-1, 4)
                        gt_cids = np.asarray([a.category_id for a in rec.annotations], dtype=np.int64)
                        gt_m = s_masks[f"gt_mask_{rec.image_id}"] if f"gt_mask_{rec.image_id}" in s_masks else None
                        arrays[f"sup_pos_cid_{rec.image_id}"] = gt_cids

                        # Hard-negative boxes mined from union of SAM3 + LLMDet-VLM
                        u_boxes = np.concatenate([sam_c_s[rec.image_id].boxes_xyxy, t_vlm_s[rec.image_id].boxes_xyxy], axis=0)
                        u_scores = np.concatenate([sam_c_s[rec.image_id].scores, t_vlm_s[rec.image_id].scores], axis=0)
                        hn_boxes = mine_hard_negative_boxes_on_support(u_boxes, u_scores, gt_boxes, iou_max=0.10, topk=20)
                        grid_bg = sample_grid_background_boxes(im.size, gt_boxes, iou_max=0.10, max_boxes=10)
                        hn_all = np.concatenate([hn_boxes, grid_bg], axis=0) if hn_boxes.shape[0] > 0 else grid_bg

                        specs: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = [
                            (f"sup_pos_feat_{rec.image_id}", gt_boxes, gt_m),
                            (f"sup_pos_box_feat_{rec.image_id}", gt_boxes, None),
                            (f"sup_neg_feat_{rec.image_id}", hn_all, None),
                            (f"sup_sam_cls_feat_{rec.image_id}", sam_c_s[rec.image_id].boxes_xyxy, s_masks[f"cls_mask_{rec.image_id}"]),
                            (f"sup_sam_sup_feat_{rec.image_id}", sam_u_s[rec.image_id].boxes_xyxy, s_masks[f"sup_mask_{rec.image_id}"]),
                            (f"sup_t_vlm_feat_{rec.image_id}", t_vlm_s[rec.image_id].boxes_xyxy, None),
                        ]
                        if has_t_raw:
                            specs.append((f"sup_t_raw_feat_{rec.image_id}", t_raw_s[rec.image_id].boxes_xyxy, None))
                        if has_owl:
                            specs.append((f"sup_owl_v_feat_{rec.image_id}", owl_v_s[rec.image_id].boxes_xyxy, None))
                            specs.append((f"sup_owl_o_feat_{rec.image_id}", owl_o_s[rec.image_id].boxes_xyxy, None))
                        arrays.update(pool_streams_on_gpu(grid_g, im.size, specs))
                    del grids_gpu

                for st in range(0, len(ep.query.images), bs):
                    batch_recs = ep.query.images[st : st + bs]
                    batch_ims = list(io_pool.map(_load_rgb, [r.image_path for r in batch_recs]))
                    grids_gpu = ext.extract_batch_patch_grids_gpu(batch_ims)
                    for b_i, (rec, im) in enumerate(zip(batch_recs, batch_ims)):
                        grid_g = grids_gpu[b_i]
                        specs_q: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = [
                            (f"qry_sam_cls_feat_{rec.image_id}", sam_c_q[rec.image_id].boxes_xyxy, q_masks[f"cls_mask_{rec.image_id}"]),
                            (f"qry_sam_sup_feat_{rec.image_id}", sam_u_q[rec.image_id].boxes_xyxy, q_masks[f"sup_mask_{rec.image_id}"]),
                            (f"qry_t_vlm_feat_{rec.image_id}", t_vlm_q[rec.image_id].boxes_xyxy, None),
                        ]
                        if has_t_raw:
                            specs_q.append((f"qry_t_raw_feat_{rec.image_id}", t_raw_q[rec.image_id].boxes_xyxy, None))
                        if has_owl:
                            specs_q.append((f"qry_owl_v_feat_{rec.image_id}", owl_v_q[rec.image_id].boxes_xyxy, None))
                            specs_q.append((f"qry_owl_o_feat_{rec.image_id}", owl_o_q[rec.image_id].boxes_xyxy, None))
                        arrays.update(pool_streams_on_gpu(grid_g, im.size, specs_q))
                    del grids_gpu

            atomic_save_npz(cdir / feat_fname, **arrays)
            print(
                f"  [F2 DINOv3-7B]   {dom:26s}: cached sup={len(ep.support.images)} qry={len(ep.query.images)} in {time.time()-dt0:.1f}s",
                flush=True,
            )
        del ext
        _clear_cuda()
        print(f"[STAGE F2] Finished DINOv3 in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

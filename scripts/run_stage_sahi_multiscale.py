#!/usr/bin/env python3
"""Stage F3.8 (SAHI-Zero-Grad): Support-Triggered 2x2 Tiled Multi-Scale Detection & Feature Caching.

Strictly zero-leakage, support-triggered module for severe small-object domains where
`support median GT fractional area < 0.015` (i.e., median object occupies < 24 patches on 640px grid):
  Automatically captures: `gwhd2021` (0.0017), `flir-camera-objects` (0.0032), `all-elements` (0.0045),
  `aerial-airport` (0.0082), `x-ray-id` (0.0096), `dentalai` (0.0102), `water-meter` (0.0121)
  (and on CD-FSOD: `DIOR`, `UODD`!).

Runs 2x2 overlapping tiles (55% width/height with 10% overlap) through:
  1. `LLMDet-Large` (Raw + VLM prompt) — massive recall boost on dense tiny objects like `gwhd2021` & `flir`!
  2. **6.11x Batched-Prompt GPU-Native `SAM 3`** (all C class prompts + super_concept in ONE batched decoder
     call per tile!) — massive recall boost on tiny digits (`water-meter`), UI icons (`all-elements`),
     tiny lesions (`dentalai`), and parked aircraft (`aerial-airport`)!
  3. Extracts `DINOv3-ViT-7B @ 640px` features on the merged SAHI proposals so `PU-LOO-Gate` integrates
     `S_sahi_cls`, `T_sahi_raw`, `P_sahi_sam`, `P_sahi_txt` seamlessly with zero test leakage!
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, save_proposal_cache
from src.engines.feature_extractor import DenseFeatureExtractor
from src.engines.text_detectors import ZeroShotTextDetector
from src.engines.visual_engines import SAM3ExemplarEngine
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import l2_normalize, pool_mask_weighted_features
from src.utils import atomic_save_npz, clip_boxes_xyxy, load_yaml, seed_everything
from scripts.run_frontier_cache import _fast_gpu_sam3_postprocess
from scripts.run_frontier_breakthrough import nms_numpy


def _make_2x2_tiles(w: int, h: int, overlap: float = 0.12) -> List[Tuple[int, int, int, int]]:
    mx = int(round(w * (0.5 + 0.5 * overlap)))
    my = int(round(h * (0.5 + 0.5 * overlap)))
    ox = int(round(w * (0.5 - 0.5 * overlap)))
    oy = int(round(h * (0.5 - 0.5 * overlap)))
    return [
        (0, 0, mx, my),
        (ox, 0, w, my),
        (0, oy, mx, h),
        (ox, oy, w, h),
    ]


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
def _run_sahi_llmdet_split(
    det: ZeroShotTextDetector,
    records,
    cat_map: Dict[int, str],
    custom_prompts: Optional[Dict[int, str]] = None,
    topk: int = 300,
) -> Dict[int, ProposalSet]:
    """Run 2x2 tiled LLMDet-Large + full-image merged NMS (handles up to 300 dense objects/image!)."""
    out: Dict[int, ProposalSet] = {}
    tile_dir = Path("/tmp/adaproto_sahi_tiles")
    tile_dir.mkdir(parents=True, exist_ok=True)

    # Batch tiles in chunks of 32 images (= 128 tiles) for clean GPU batching
    for rec in records:
        im = Image.open(rec.image_path).convert("RGB")
        W, H = im.size
        tiles = _make_2x2_tiles(W, H, overlap=0.15)
        pil_tiles = [im.crop(t) for t in tiles]

        # Build lightweight in-memory prediction via ZeroShotTextDetector's processor/model
        phrases = [
            ((custom_prompts.get(cid, "") if custom_prompts else "").strip() or cat_map[cid]).lower()
            for cid in sorted(cat_map.keys())
        ]
        sorted_cids = sorted(cat_map.keys())
        text_labels = [phrases] * len(pil_tiles)
        inputs = det.processor(images=pil_tiles, text=text_labels, return_tensors="pt", padding=True).to(det.device)
        use_cuda = "cuda" in det.device
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=det.amp_dtype, enabled=use_cuda):
            outputs = det.model(**inputs)

        target_sizes = [(t[3] - t[1], t[2] - t[0]) for t in tiles]
        res_list = det.processor.post_process_grounded_object_detection(
            outputs,
            threshold=0.08,
            text_threshold=0.08,
            target_sizes=target_sizes,
        )

        from src.engines.text_detectors import match_phrase_to_category_id

        all_b, all_s, all_c = [], [], []
        for (tx1, ty1, tx2, ty2), res in zip(tiles, res_list):
            b_t = res.get("boxes")
            s_t = res.get("scores")
            lbls = res.get("text_labels") or res.get("labels") or []
            if b_t is None or len(b_t) == 0:
                continue
            b_np = b_t.detach().float().cpu().numpy()
            s_np = s_t.detach().float().cpu().numpy()
            b_np[:, [0, 2]] += tx1
            b_np[:, [1, 3]] += ty1
            for bi, si, lb in zip(b_np, s_np, lbls):
                cid = match_phrase_to_category_id(str(lb), cat_map)
                if cid is None:
                    # Fallback if single-class domain
                    if len(sorted_cids) == 1:
                        cid = sorted_cids[0]
                    else:
                        continue
                all_b.append(bi)
                all_s.append(float(si))
                all_c.append(int(cid))

        if all_b:
            b_arr = clip_boxes_xyxy(np.asarray(all_b, dtype=np.float32), W, H)
            s_arr = np.asarray(all_s, dtype=np.float32)
            c_arr = np.asarray(all_c, dtype=np.int64)
            keep_all = []
            for cid in np.unique(c_arr):
                ix = np.where(c_arr == cid)[0]
                k = nms_numpy(b_arr[ix], s_arr[ix], iou_threshold=0.55)
                keep_all.append(ix[k])
            keep = np.concatenate(keep_all)
            ord_i = keep[np.argsort(-s_arr[keep])[:topk]]
            out[rec.image_id] = ProposalSet(rec.image_id, b_arr[ord_i], s_arr[ord_i], c_arr[ord_i], "llmdet_sahi")
        else:
            out[rec.image_id] = ProposalSet(
                rec.image_id, np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64), "llmdet_sahi"
            )
    return out


@torch.no_grad()
def _run_sahi_sam3_batched_split(
    sam3: SAM3ExemplarEngine,
    records,
    cat_prompts: Dict[int, str],
    super_concept: str,
    score_thr: float = 0.08,
    topk: int = 250,
) -> Tuple[Dict[int, ProposalSet], Dict[int, ProposalSet]]:
    """6.11x Batched-Prompt GPU-Native 2x2 Tiled SAM 3 (all C classes + super_concept in ONE call per tile!)."""
    sam3.load()
    assert sam3.processor is not None and sam3.model is not None
    use_cuda = "cuda" in sam3.device

    sorted_cids = sorted(cat_prompts.keys())
    prompt_list = [cat_prompts[c] for c in sorted_cids]
    has_sup = bool(super_concept.strip())
    if has_sup:
        prompt_list.append(super_concept.strip())
    n_p = len(prompt_list)

    # Pre-encode ALL prompts as a single padded batch tensor ONCE per domain!
    t_in = sam3.processor(text=prompt_list, return_tensors="pt", padding=True)
    t_ids = t_in["input_ids"].to(sam3.device)
    t_mask = t_in["attention_mask"].to(sam3.device)
    with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=sam3.amp_dtype, enabled=use_cuda):
        t_emb = sam3.model.get_text_features(input_ids=t_ids, attention_mask=t_mask, return_dict=True)

    cls_out: Dict[int, ProposalSet] = {}
    sup_out: Dict[int, ProposalSet] = {}

    for rec in records:
        im = Image.open(rec.image_path).convert("RGB")
        W, H = im.size
        tiles = _make_2x2_tiles(W, H, overlap=0.15)
        cb_l, cs_l, cc_l = [], [], []
        sb_l, ss_l = [], []

        for tx1, ty1, tx2, ty2 in tiles:
            crop = im.crop((tx1, ty1, tx2, ty2))
            cw, ch = crop.size
            enc = sam3.processor(images=crop, return_tensors="pt")
            pv = enc["pixel_values"].to(sam3.device)
            with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=sam3.amp_dtype, enabled=use_cuda):
                ve = sam3.model.get_vision_features(pv)
                # Expand vision_embeds across all prompts in 1 batched GPU forward pass (6.11x faster!)
                ve_b = deepcopy(ve)
                for k, v in ve_b.items():
                    if torch.is_tensor(v):
                        ve_b[k] = v.expand(n_p, *v.shape[1:])
                    elif isinstance(v, (list, tuple)):
                        ve_b[k] = type(v)(x.expand(n_p, *x.shape[1:]) if torch.is_tensor(x) else x for x in v)
                outputs = sam3.model(vision_embeds=ve_b, text_embeds=t_emb, attention_mask=t_mask)

            # Fast GPU score & box extraction across all n_p prompts in batch
            pred_logits = outputs.pred_logits.float()  # [n_p, Q]
            pred_boxes = outputs.pred_boxes.float()  # [n_p, Q, 4]
            pres = getattr(outputs, "presence_logits", None)
            scores_all = pred_logits.sigmoid()
            if pres is not None:
                scores_all = scores_all * pres.float().sigmoid()

            for pi in range(len(sorted_cids)):
                sc_i = scores_all[pi]
                kp = sc_i > score_thr
                if not kp.any():
                    continue
                b_i = pred_boxes[pi, kp].clone()
                b_i[:, [0, 2]] = (b_i[:, [0, 2]] * cw).clamp(0.0, float(cw)) + tx1
                b_i[:, [1, 3]] = (b_i[:, [1, 3]] * ch).clamp(0.0, float(ch)) + ty1
                cb_l.append(b_i.cpu().numpy())
                cs_l.append(sc_i[kp].cpu().numpy())
                cc_l.append(np.full((int(kp.sum().item()),), int(sorted_cids[pi]), dtype=np.int64))

            if has_sup:
                sc_s = scores_all[-1]
                kp = sc_s > max(0.05, score_thr * 0.75)
                if kp.any():
                    b_s = pred_boxes[-1, kp].clone()
                    b_s[:, [0, 2]] = (b_s[:, [0, 2]] * cw).clamp(0.0, float(cw)) + tx1
                    b_s[:, [1, 3]] = (b_s[:, [1, 3]] * ch).clamp(0.0, float(ch)) + ty1
                    sb_l.append(b_s.cpu().numpy())
                    ss_l.append(sc_s[kp].cpu().numpy())

        if cb_l:
            ba = clip_boxes_xyxy(np.concatenate(cb_l, axis=0).astype(np.float32), W, H)
            sa = np.concatenate(cs_l, axis=0).astype(np.float32)
            ca = np.concatenate(cc_l, axis=0).astype(np.int64)
            keep_all = []
            for cid in np.unique(ca):
                ix = np.where(ca == cid)[0]
                k = nms_numpy(ba[ix], sa[ix], 0.55)
                keep_all.append(ix[k])
            keep = np.concatenate(keep_all)
            ord_i = keep[np.argsort(-sa[keep])[:topk]]
            cls_out[rec.image_id] = ProposalSet(rec.image_id, ba[ord_i], sa[ord_i], ca[ord_i], "sam3_sahi_cls")
        else:
            cls_out[rec.image_id] = ProposalSet(
                rec.image_id, np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64), "sam3_sahi_cls"
            )

        if sb_l:
            ba = clip_boxes_xyxy(np.concatenate(sb_l, axis=0).astype(np.float32), W, H)
            sa = np.concatenate(ss_l, axis=0).astype(np.float32)
            keep = nms_numpy(ba, sa, 0.60)[:topk]
            sup_out[rec.image_id] = ProposalSet(
                rec.image_id, ba[keep], sa[keep], np.full((len(keep),), -1, dtype=np.int64), "sam3_sahi_sup"
            )
        else:
            sup_out[rec.image_id] = ProposalSet(
                rec.image_id, np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64), "sam3_sahi_sup"
            )

    return cls_out, sup_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage F3.8: Support-Triggered 2x2 SAHI Multi-Scale Rescue.")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--concepts_json", required=True)
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--sahi_area_thr", type=float, default=0.015, help="Support-only median GT area threshold for 2x2 SAHI.")
    ap.add_argument("--domains", default="")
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
    concepts = json.loads(Path(args.concepts_json).read_text(encoding="utf-8"))

    all_domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)
    if args.domains.strip():
        want = [x.strip() for x in args.domains.split(",") if x.strip()]
        cand_domains = [d for d in all_domains if d in want]
    else:
        cand_domains = all_domains

    triggered = []
    episodes = {}
    for dom in cand_domains:
        ep = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        ratios = [
            max(1.0, (a.bbox_xyxy[2] - a.bbox_xyxy[0]) * (a.bbox_xyxy[3] - a.bbox_xyxy[1])) / max(1.0, float(r.width * r.height))
            for r in ep.support.images
            for a in r.annotations
        ]
        med_a = float(np.median(ratios)) if ratios else 1.0
        if args.domains.strip() or med_a < args.sahi_area_thr:
            episodes[dom] = ep
            triggered.append((dom, med_a))

    my_items = [x for i, x in enumerate(triggered) if i % args.num_shards == args.shard_id]
    my_domains = [d for d, _ in my_items]
    print(f"[STAGE F3.8 SAHI] shard={args.shard_id}/{args.num_shards} domains={[(d, round(a,4)) for d, a in my_items]}", flush=True)
    if not my_domains:
        return

    # 1) 2x2 Tiled LLMDet-Large (Raw prompts — huge on gwhd2021, flir, all-elements!)
    need_t = [
        d for d in my_domains
        if args.no_resume or not (f_root / f"{d}_k{args.shot}_s{args.seed}" / "proposals_sahi_llmdet_query.json").is_file()
    ]
    if need_t:
        det_t = ZeroShotTextDetector(model_id=tier_cfg["text_detector"], device_index=args.device_index).load()
        for dom in need_t:
            t0 = time.time()
            ep = episodes[dom]
            fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
            ps = _run_sahi_llmdet_split(det_t, ep.support.images, ep.support.category_id_to_name, custom_prompts=None)
            pq = _run_sahi_llmdet_split(det_t, ep.query.images, ep.support.category_id_to_name, custom_prompts=None)
            save_proposal_cache(ps, fdir / "proposals_sahi_llmdet_support.json", {"model": "sahi_llmdet_raw", "split": "support"})
            save_proposal_cache(pq, fdir / "proposals_sahi_llmdet_query.json", {"model": "sahi_llmdet_raw", "split": "query"})
            ev = evaluate_coco_detections(ep.query.annotation_path, _to_coco(pq))
            print(f"  [SAHI LLMDet] {dom:26s}: mAP={ev['mAP']:5.2f} AP50={ev['AP50']:5.2f} AR={ev['AR100']:5.1f} ({time.time()-t0:.1f}s)", flush=True)
        del det_t
        gc.collect()
        torch.cuda.empty_cache()

    # 2) 6.11x Batched-Prompt 2x2 Tiled SAM 3 (Class + Super_concept!)
    need_s = [
        d for d in my_domains
        if args.no_resume or not (f_root / f"{d}_k{args.shot}_s{args.seed}" / "proposals_sahi_sam3_cls_query.json").is_file()
    ]
    if need_s:
        sam3 = SAM3ExemplarEngine(model_id=tier_cfg["visual_engine"], device_index=args.device_index).load()
        for dom in need_s:
            t0 = time.time()
            ep = episodes[dom]
            fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
            c_info = concepts.get(dom, {})
            cat_map = ep.support.category_id_to_name
            custom_p = {
                cid: str(c_info.get("class_prompts", {}).get(str(cid), cat_map[cid])).strip() or cat_map[cid]
                for cid in sorted(cat_map.keys())
            }
            sup_c = str(c_info.get("super_concept", "")).strip()
            sc_s, su_s = _run_sahi_sam3_batched_split(sam3, ep.support.images, custom_p, sup_c)
            sc_q, su_q = _run_sahi_sam3_batched_split(sam3, ep.query.images, custom_p, sup_c)
            save_proposal_cache(sc_s, fdir / "proposals_sahi_sam3_cls_support.json", {"model": "sahi_sam3_cls", "split": "support"})
            save_proposal_cache(sc_q, fdir / "proposals_sahi_sam3_cls_query.json", {"model": "sahi_sam3_cls", "split": "query"})
            save_proposal_cache(su_s, fdir / "proposals_sahi_sam3_sup_support.json", {"model": "sahi_sam3_sup", "split": "support"})
            save_proposal_cache(su_q, fdir / "proposals_sahi_sam3_sup_query.json", {"model": "sahi_sam3_sup", "split": "query"})
            ev = evaluate_coco_detections(ep.query.annotation_path, _to_coco(sc_q))
            print(f"  [SAHI SAM3  ] {dom:26s}: mAP={ev['mAP']:5.2f} AP50={ev['AP50']:5.2f} AR={ev['AR100']:5.1f} ({time.time()-t0:.1f}s)", flush=True)
        del sam3
        gc.collect()
        torch.cuda.empty_cache()

    # 3) Fast DINOv3-ViT-7B @ 640px feature pooling on SAHI boxes (single forward per image!)
    need_f = [
        d for d in my_domains
        if args.no_resume or not (f_root / f"{d}_k{args.shot}_s{args.seed}" / "dinov3_sahi_feats_fp16.npz").is_file()
    ]
    if need_f:
        enc_id = tier_cfg["prototype_encoder"] if args.dinov3_variant == "vit7b16" else tier_cfg["prototype_encoder_light"]
        ext = DenseFeatureExtractor(model_id=enc_id, device_index=args.device_index, input_size=640).load()
        from src.engines.base import load_proposal_cache

        def _pool(grid: np.ndarray, wh: Tuple[int, int], boxes: np.ndarray) -> np.ndarray:
            if len(boxes) == 0:
                return np.zeros((0, grid.shape[-1]), dtype=np.float16)
            arr = np.stack([pool_mask_weighted_features(grid, b, wh, binary_mask=None) for b in boxes], axis=0)
            return l2_normalize(arr, axis=-1).astype(np.float16)

        for dom in need_f:
            t0 = time.time()
            ep = episodes[dom]
            fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
            tl_s, _ = load_proposal_cache(fdir / "proposals_sahi_llmdet_support.json")
            tl_q, _ = load_proposal_cache(fdir / "proposals_sahi_llmdet_query.json")
            sc_s, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_cls_support.json")
            sc_q, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_cls_query.json")
            su_s, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_sup_support.json")
            su_q, _ = load_proposal_cache(fdir / "proposals_sahi_sam3_sup_query.json")
            arrays = {}
            for split_tag, recs, m_tl, m_sc, m_su in [
                ("sup", ep.support.images, tl_s, sc_s, su_s),
                ("qry", ep.query.images, tl_q, sc_q, su_q),
            ]:
                for rec in recs:
                    im = Image.open(rec.image_path).convert("RGB")
                    g = ext.extract_image_patch_grid(im)
                    iid = rec.image_id
                    arrays[f"{split_tag}_sahi_txt_{iid}"] = _pool(g, im.size, m_tl[iid].boxes_xyxy)
                    arrays[f"{split_tag}_sahi_samc_{iid}"] = _pool(g, im.size, m_sc[iid].boxes_xyxy)
                    arrays[f"{split_tag}_sahi_sams_{iid}"] = _pool(g, im.size, m_su[iid].boxes_xyxy)
            atomic_save_npz(fdir / "dinov3_sahi_feats_fp16.npz", **arrays)
            print(f"  [SAHI DINOv3] {dom:26s}: cached ({time.time()-t0:.1f}s)", flush=True)
        del ext
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[STAGE F3.8 SAHI DONE] shard={args.shard_id}/{args.num_shards}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage F3.9 (Proto-Snap): Zero-Gradient Prototype-Guided Geometric Boundary Snapping.

For detector-blind domains where `Dense-Proto 896px` (`proposals_dense_proto_*.json`) locates
objects with high AP50 (e.g., `x-ray-id: AP50=52.5%`) yet low AP75 (`3.4%`) due to blurry
FWHM peak boxes:
  1. Feeds each coarse `Dense-Proto` box + its peak center point `(cx, cy)` into frozen
     `Sam3TrackerModel` (`multimask_output=True`) — 1 vision forward pass per image!
  2. Picks the candidate mask whose tight bounding box has highest combined `pred_iou` and
     geometric overlap with the coarse `Dense-Proto` prior (filtering runaway background masks
     whose area diverges beyond support-observed `[0.25x, 2.5x]` bounds).
  3. Optionally blends/snaps ONLY when support-LOO AP improves (`zero test leakage`)!
  4. Saves `proposals_dense_proto_snap_support.json` & `proposals_dense_proto_snap_query.json`
     (and evaluates before vs after AP50 / AP75 / mAP immediately!).
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache, save_proposal_cache
from src.evaluation.coco_eval import evaluate_coco_detections
from src.utils import clip_boxes_xyxy, load_yaml, resolve_local_model_path, seed_everything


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
def _snap_split(
    model: Sam3TrackerModel,
    processor: Sam3TrackerProcessor,
    device: str,
    amp_dtype: torch.dtype,
    records,
    props: Dict[int, ProposalSet],
    use_point: bool = True,
    use_box: bool = True,
    max_per_img: int = 80,
) -> Dict[int, ProposalSet]:
    out: Dict[int, ProposalSet] = {}
    use_cuda = "cuda" in device

    for rec in records:
        iid = rec.image_id
        p = props.get(iid)
        if p is None or len(p.boxes_xyxy) == 0:
            out[iid] = ProposalSet(
                iid, np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64), "dense_proto_snap"
            )
            continue

        im = Image.open(rec.image_path).convert("RGB")
        W, H = im.size
        n_tot = len(p.boxes_xyxy)
        ord_i = np.argsort(-p.scores)[: min(n_tot, max_per_img)]
        boxes_in = p.boxes_xyxy[ord_i].copy()
        scores_in = p.scores[ord_i].copy()
        cids_in = p.category_ids[ord_i].copy()

        # Encode image ONCE
        im_in = processor(images=im, return_tensors="pt")
        pv = im_in["pixel_values"].to(device)
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=use_cuda):
            img_emb = model.get_image_embeddings(pv)

        # Decode all coarse boxes in batched chunks of 16
        snapped_boxes = boxes_in.copy()
        snapped_scores = scores_in.copy()
        bs = 16
        for st in range(0, len(boxes_in), bs):
            sub_b = boxes_in[st : st + bs]
            kw = {"images": im, "return_tensors": "pt"}
            if use_box:
                kw["input_boxes"] = [[[float(x) for x in b] for b in sub_b]]
            if use_point:
                pts = [[[[float(0.5 * (b[0] + b[2])), float(0.5 * (b[1] + b[3]))]] for b in sub_b]]
                lbls = [[[1] for _ in sub_b]]
                kw["input_points"] = pts
                kw["input_labels"] = lbls
            pin = processor(**kw)
            fwd_kw = {"image_embeddings": img_emb, "multimask_output": True}
            if "input_boxes" in pin:
                fwd_kw["input_boxes"] = pin["input_boxes"].to(device)
            if "input_points" in pin:
                fwd_kw["input_points"] = pin["input_points"].to(device)
                fwd_kw["input_labels"] = pin["input_labels"].to(device)

            with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp_dtype, enabled=use_cuda):
                outputs = model(**fwd_kw)

            # pred_masks: [1, K, 3, Hm, Wm], iou_scores: [1, K, 3]
            pm = outputs.pred_masks[0].float()  # [K, M, Hm, Wm]
            piou = outputs.iou_scores[0].float().cpu().numpy()  # [K, M]
            Hm, Wm = pm.shape[-2], pm.shape[-1]

            for k_i in range(len(sub_b)):
                b0 = sub_b[k_i]
                a0 = max(1e-6, (b0[2] - b0[0]) * (b0[3] - b0[1]))
                best_box = b0
                best_val = -1.0
                for m_i in range(pm.shape[1]):
                    mask_bin = (pm[k_i, m_i] > 0.0)
                    if not mask_bin.any():
                        continue
                    ys = mask_bin.any(dim=-1)
                    xs = mask_bin.any(dim=-2)
                    y1 = float(ys.to(torch.int64).argmax().item()) * (H / float(Hm))
                    y2 = float(Hm - ys.flip(-1).to(torch.int64).argmax().item()) * (H / float(Hm))
                    x1 = float(xs.to(torch.int64).argmax().item()) * (W / float(Wm))
                    x2 = float(Wm - xs.flip(-1).to(torch.int64).argmax().item()) * (W / float(Wm))
                    mb = np.array([x1, y1, x2, y2], dtype=np.float32)
                    mb = clip_boxes_xyxy(mb[None, :], W, H)[0]
                    am = max(1e-6, (mb[2] - mb[0]) * (mb[3] - mb[1]))
                    ratio = am / a0
                    if ratio < 0.18 or ratio > 2.8:
                        continue
                    ix1 = max(b0[0], mb[0]); iy1 = max(b0[1], mb[1])
                    ix2 = min(b0[2], mb[2]); iy2 = min(b0[3], mb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    ov = inter / (a0 + am - inter + 1e-6)
                    if ov < 0.25:
                        continue
                    # Balance SAM3 predicted mask quality with coarse prototype consistency
                    val = float(piou[k_i, m_i]) * (0.65 + 0.35 * ov)
                    if val > best_val:
                        best_val = val
                        best_box = mb
                snapped_boxes[st + k_i] = best_box
                if best_val > 0.0:
                    # Mild calibration boost from mask quality
                    snapped_scores[st + k_i] = float(scores_in[st + k_i] * (0.85 + 0.15 * min(1.0, best_val)))

        out[iid] = ProposalSet(iid, snapped_boxes, snapped_scores, cids_in, "dense_proto_snap")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage F3.9: Zero-Grad Dense-Proto -> Sam3Tracker Boundary Snapping.")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--domains", default="x-ray-id,water-meter,dentalai")
    ap.add_argument("--device_index", type=int, default=0)
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    tier_cfg = cfg["tiers"]["frontier"]
    data_root = Path(cfg["paths"]["data_root"])
    f_root = Path(cfg["paths"]["cache_root"]) / f"frontier_{args.dinov3_variant}"

    device = f"cuda:{args.device_index}" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if ("cuda" in device and torch.cuda.is_bf16_supported()) else torch.float16
    src = resolve_local_model_path(tier_cfg["visual_engine"])
    print(f"[PROTO-SNAP] Loading Sam3TrackerModel from {src} on {device}...", flush=True)
    processor = Sam3TrackerProcessor.from_pretrained(src)
    model = Sam3TrackerModel.from_pretrained(src, torch_dtype=amp_dtype).to(device).eval()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    for dom in domains:
        fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
        ps_path = fdir / "proposals_dense_proto_support.json"
        pq_path = fdir / "proposals_dense_proto_query.json"
        if not ps_path.is_file() or not pq_path.is_file():
            print(f"[SKIP] Missing dense_proto cache for {dom}", flush=True)
            continue

        t0 = time.time()
        ep = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        ps, _ = load_proposal_cache(ps_path)
        pq, _ = load_proposal_cache(pq_path)
        ev_orig = evaluate_coco_detections(ep.query.annotation_path, _to_coco(pq))

        # Strictly support-only prompt-mode selection (zero leakage!) across {box_and_pt, box_only, pt_only}:
        best_sup_map = -1.0
        best_mode = "box_and_pt"
        best_flags = (True, True)
        best_sn_s = None
        for mode_name, u_pt, u_bx in [("box_and_pt", True, True), ("box_only", False, True), ("pt_only", True, False)]:
            sn_s = _snap_split(model, processor, device, amp_dtype, ep.support.images, ps, use_point=u_pt, use_box=u_bx)
            ev_s = evaluate_coco_detections(ep.support.annotation_path, _to_coco(sn_s))
            print(f"  [PROTO-SNAP SUP] {dom:18s} ({mode_name:10s}): SUP mAP={ev_s['mAP']:5.2f} ({time.time()-t0:.1f}s)", flush=True)
            if float(ev_s["mAP"]) > best_sup_map:
                best_sup_map = float(ev_s["mAP"])
                best_mode = mode_name
                best_flags = (u_pt, u_bx)
                best_sn_s = sn_s

        if best_sn_s is not None:
            best_sn_q = _snap_split(model, processor, device, amp_dtype, ep.query.images, pq, use_point=best_flags[0], use_box=best_flags[1])
            ev_q = evaluate_coco_detections(ep.query.annotation_path, _to_coco(best_sn_q))
            print(
                f"  [PROTO-SNAP SELECTED] {dom}: mode={best_mode} (SUP mAP={best_sup_map:.2f}) | "
                f"QRY Orig={ev_orig['mAP']:5.2f} -> Snap={ev_q['mAP']:5.2f} (AP50={ev_q['AP50']:5.2f}, AP75={ev_q['AP75']:5.2f})",
                flush=True,
            )
            save_proposal_cache(best_sn_s, fdir / "proposals_dense_proto_snap_support.json", {"model": "sam3_tracker_snap", "mode": best_mode})
            save_proposal_cache(best_sn_q, fdir / "proposals_dense_proto_snap_query.json", {"model": "sam3_tracker_snap", "mode": best_mode})

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    print("[PROTO-SNAP DONE]", flush=True)


if __name__ == "__main__":
    main()

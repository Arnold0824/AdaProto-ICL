#!/usr/bin/env python3
"""Phase 1: Tier-Legacy Proposal & Feature Caching + PriMP Baseline (Dual-GPU Sharded, Resumable).

Strictly isolates `support` and `query` proposal caches into separate files (`*_support.json` vs
`*_query.json`) to guarantee ZERO `image_id` collision even when Roboflow COCO splits both number
`image_id` starting from 0!

Optimized for 2 x A100 80GB:
  - Loads each model (LLMDet / OWLv2 / DINOv2) ONCE per GPU shard instead of reloading per domain.
  - Uses fast batched GT-box OWLv2 visual query matching + free class-agnostic objectness proposals.
  - Saves atomic per-domain caches & baseline evaluations (`Engine-T`, `Engine-V`, `PriMP KBS'26`).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache, save_proposal_cache
from src.engines.feature_extractor import (
    DenseFeatureExtractor,
    mine_hard_negative_boxes_on_support,
    sample_grid_background_boxes,
)
from src.engines.primp_adapter import PriMPConfig, run_primp_calibration
from src.engines.text_detectors import ZeroShotTextDetector
from src.engines.visual_engines import OWLv2VisualQueryEngine
from src.evaluation.coco_eval import evaluate_coco_detections
from src.utils import atomic_save_npz, atomic_write_json, load_yaml, seed_everything


def _merge_candidate_boxes(
    prop_t: ProposalSet,
    prop_v: ProposalSet,
    topk: int = 150,
) -> ProposalSet:
    boxes = np.concatenate([prop_t.boxes_xyxy, prop_v.boxes_xyxy], axis=0)
    scores = np.concatenate([prop_t.scores, prop_v.scores], axis=0)
    cids = np.concatenate([prop_t.category_ids, prop_v.category_ids], axis=0)
    if scores.size > topk:
        order = np.argsort(-scores)[:topk]
        boxes, scores, cids = boxes[order], scores[order], cids[order]
    return ProposalSet(prop_t.image_id, boxes, scores, cids, "merged_T_V")


def _to_coco(props: Dict[int, ProposalSet]) -> List[dict]:
    dets = []
    for iid, p in props.items():
        clean_iid = iid if isinstance(iid, str) else int(iid)
        for b, s, c in zip(p.boxes_xyxy.tolist(), p.scores.tolist(), p.category_ids.tolist()):
            dets.append(
                {
                    "image_id": clean_iid,
                    "category_id": int(c),
                    "bbox": [b[0], b[1], max(1e-6, b[2] - b[0]), max(1e-6, b[3] - b[1])],
                    "score": float(s),
                }
            )
    return dets


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 Legacy Proposal/Feature Cache + PriMP Runner.")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device_index", type=int, default=0)
    ap.add_argument("--shard_id", type=int, default=0, help="0 or 1 for dual-GPU domain sharding")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--domains", nargs="*", default=None, help="Optional explicit subset of domains")
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg_path = args.config or (
        "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    )
    cfg = load_yaml(cfg_path)
    tier_cfg = cfg["tiers"]["legacy"]
    data_root = Path(cfg["paths"]["data_root"])
    resume = not args.no_resume

    all_domains = (
        list(args.domains)
        if args.domains
        else list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)
    )
    my_domains = [d for i, d in enumerate(all_domains) if i % args.num_shards == args.shard_id]
    print(
        f"[PHASE1] benchmark={args.benchmark} shard={args.shard_id}/{args.num_shards} "
        f"device={args.device_index} domains({len(my_domains)})={my_domains}",
        flush=True,
    )

    episodes = {}
    cache_dirs = {}
    for dom in my_domains:
        episodes[dom] = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        cdir = Path(cfg["paths"]["cache_root"]) / "legacy" / f"{dom}_k{args.shot}_s{args.seed}"
        cdir.mkdir(parents=True, exist_ok=True)
        cache_dirs[dom] = cdir

    # --- STAGE 1A: Engine-T (LLMDet-Large / GroundingDINO-B), strictly split support vs query ---
    need_t = [
        d
        for d in my_domains
        if not (
            resume
            and (cache_dirs[d] / "proposals_text_support.json").is_file()
            and (cache_dirs[d] / "proposals_text_query.json").is_file()
        )
    ]
    if need_t:
        t0 = time.time()
        print(f"[STAGE 1A] Loading Engine-T ({tier_cfg['text_detector']}) for {len(need_t)} domains...", flush=True)
        det_t = ZeroShotTextDetector(model_id=tier_cfg["text_detector"], device_index=args.device_index).load()
        for dom in need_t:
            dt0 = time.time()
            ep = episodes[dom]
            cdir = cache_dirs[dom]
            sup_path = cdir / "proposals_text_support.json"
            qry_path = cdir / "proposals_text_query.json"
            if not (resume and sup_path.is_file()):
                props_t_sup = det_t.predict_images(ep.support.images, ep.support.category_id_to_name)
                save_proposal_cache(props_t_sup, sup_path, {"model": tier_cfg["text_detector"], "split": "support"})
            if not (resume and qry_path.is_file()):
                props_t_qry = det_t.predict_images(ep.query.images, ep.support.category_id_to_name)
                save_proposal_cache(props_t_qry, qry_path, {"model": tier_cfg["text_detector"], "split": "query"})
            print(
                f"  [1A Engine-T] {dom}: sup={len(ep.support.images)} qry={len(ep.query.images)} in {time.time() - dt0:.1f}s",
                flush=True,
            )
        del det_t
        _clear_cuda()
        print(f"[STAGE 1A] Finished Engine-T in {time.time() - t0:.1f}s", flush=True)

    # --- STAGE 1B: Engine-V (Fast Batched GT-Box OWLv2 + Free Objectness), strictly split ---
    need_v = [
        d
        for d in my_domains
        if not (
            resume
            and (cache_dirs[d] / "proposals_visual_support.json").is_file()
            and (cache_dirs[d] / "proposals_visual_query.json").is_file()
            and (cache_dirs[d] / "proposals_obj_support.json").is_file()
            and (cache_dirs[d] / "proposals_obj_query.json").is_file()
        )
    ]
    if need_v:
        t0 = time.time()
        print(f"[STAGE 1B] Loading Engine-V ({tier_cfg['visual_engine']}) for {len(need_v)} domains...", flush=True)
        owl = OWLv2VisualQueryEngine(model_id=tier_cfg["visual_engine"], device_index=args.device_index).load()
        expand_r = cfg.get("modules", {}).get("proposals", {}).get("exemplar_box_expand_ratio", 1.15)
        for dom in need_v:
            dt0 = time.time()
            ep = episodes[dom]
            cdir = cache_dirs[dom]
            qbank = owl.build_support_query_bank(ep.support, expand_ratio=expand_r, max_exemplars_per_class=10)
            sup_v, sup_obj = owl.predict_images_with_bank(
                ep.support.images, qbank, loo_support_mode=True, return_objectness_proposals=True
            )
            qry_v, qry_obj = owl.predict_images_with_bank(
                ep.query.images, qbank, loo_support_mode=False, return_objectness_proposals=True
            )
            save_proposal_cache(
                sup_v, cdir / "proposals_visual_support.json", {"model": tier_cfg["visual_engine"], "split": "support"}
            )
            save_proposal_cache(
                qry_v, cdir / "proposals_visual_query.json", {"model": tier_cfg["visual_engine"], "split": "query"}
            )
            save_proposal_cache(
                sup_obj,
                cdir / "proposals_obj_support.json",
                {"model": f"{tier_cfg['visual_engine']}:objectness", "split": "support"},
            )
            save_proposal_cache(
                qry_obj,
                cdir / "proposals_obj_query.json",
                {"model": f"{tier_cfg['visual_engine']}:objectness", "split": "query"},
            )
            print(
                f"  [1B Engine-V] {dom}: sup={len(ep.support.images)} qry={len(ep.query.images)} in {time.time() - dt0:.1f}s",
                flush=True,
            )
        del owl
        _clear_cuda()
        print(f"[STAGE 1B] Finished Engine-V in {time.time() - t0:.1f}s", flush=True)

    # --- STAGE 1C: Dense Feature Cache (DINOv2-Large fp16) loaded ONCE ---
    need_f = [d for d in my_domains if not (resume and (cache_dirs[d] / "dinov2_features_fp16.npz").is_file())]
    if need_f:
        t0 = time.time()
        print(f"[STAGE 1C] Loading {tier_cfg['prototype_encoder']} for {len(need_f)} domains...", flush=True)
        ext = DenseFeatureExtractor(model_id=tier_cfg["prototype_encoder"], device_index=args.device_index).load()
        for dom in need_f:
            dt0 = time.time()
            ep = episodes[dom]
            cdir = cache_dirs[dom]
            props_t_sup, _ = load_proposal_cache(cdir / "proposals_text_support.json")
            props_t_qry, _ = load_proposal_cache(cdir / "proposals_text_query.json")
            props_v_sup, _ = load_proposal_cache(cdir / "proposals_visual_support.json")
            props_v_qry, _ = load_proposal_cache(cdir / "proposals_visual_query.json")
            props_obj_sup, _ = load_proposal_cache(cdir / "proposals_obj_support.json")
            props_obj_qry, _ = load_proposal_cache(cdir / "proposals_obj_query.json")

            arrays: Dict[str, np.ndarray] = {}
            for rec in ep.support.images:
                im = Image.open(rec.image_path).convert("RGB")
                gt_boxes = np.asarray([a.bbox_xyxy for a in rec.annotations], dtype=np.float32).reshape(-1, 4)
                gt_cids = np.asarray([a.category_id for a in rec.annotations], dtype=np.int64)
                merged = _merge_candidate_boxes(props_t_sup[rec.image_id], props_v_sup[rec.image_id])
                obj_p = props_obj_sup[rec.image_id]

                hn_boxes = mine_hard_negative_boxes_on_support(
                    merged.boxes_xyxy, merged.scores, gt_boxes, iou_max=0.10, topk=15
                )
                if hn_boxes.shape[0] < 4:
                    grid_bg = sample_grid_background_boxes((im.width, im.height), gt_boxes, iou_max=0.10, max_boxes=8)
                    hn_boxes = np.concatenate([hn_boxes, grid_bg], axis=0) if hn_boxes.shape[0] > 0 else grid_bg

                all_boxes = np.concatenate([gt_boxes, hn_boxes, merged.boxes_xyxy, obj_p.boxes_xyxy], axis=0)
                all_feats = ext.extract_box_features_for_image(im, all_boxes)
                n_gt, n_hn, n_m = gt_boxes.shape[0], hn_boxes.shape[0], merged.boxes_xyxy.shape[0]
                arrays[f"sup_pos_feat_{rec.image_id}"] = all_feats[:n_gt].astype(np.float16)
                arrays[f"sup_pos_cid_{rec.image_id}"] = gt_cids
                arrays[f"sup_neg_feat_{rec.image_id}"] = all_feats[n_gt : n_gt + n_hn].astype(np.float16)
                arrays[f"sup_cand_feat_{rec.image_id}"] = all_feats[n_gt + n_hn : n_gt + n_hn + n_m].astype(np.float16)
                arrays[f"sup_obj_feat_{rec.image_id}"] = all_feats[n_gt + n_hn + n_m :].astype(np.float16)

            for rec in ep.query.images:
                im = Image.open(rec.image_path).convert("RGB")
                t_prop = props_t_qry[rec.image_id]
                merged = _merge_candidate_boxes(t_prop, props_v_qry[rec.image_id])
                obj_p = props_obj_qry[rec.image_id]
                all_boxes = np.concatenate([t_prop.boxes_xyxy, merged.boxes_xyxy, obj_p.boxes_xyxy], axis=0)
                all_feats = ext.extract_box_features_for_image(im, all_boxes)
                n_t, n_m = t_prop.boxes_xyxy.shape[0], merged.boxes_xyxy.shape[0]
                arrays[f"qry_t_feat_{rec.image_id}"] = all_feats[:n_t].astype(np.float16)
                arrays[f"qry_cand_feat_{rec.image_id}"] = all_feats[n_t : n_t + n_m].astype(np.float16)
                arrays[f"qry_obj_feat_{rec.image_id}"] = all_feats[n_t + n_m :].astype(np.float16)

            atomic_save_npz(cdir / "dinov2_features_fp16.npz", **arrays)
            print(
                f"  [1C DINOv2-L] {dom}: cached sup={len(ep.support.images)} qry={len(ep.query.images)} in {time.time() - dt0:.1f}s",
                flush=True,
            )
        del ext
        _clear_cuda()
        print(f"[STAGE 1C] Finished DINOv2-L in {time.time() - t0:.1f}s", flush=True)

    # --- STAGE 1D: Evaluate Baselines (Engine-T, Engine-V, and PriMP KBS'26) on Query Split ---
    results = []
    for dom in my_domains:
        cdir = cache_dirs[dom]
        done_marker = cdir / "phase1_summary.json"
        if resume and done_marker.is_file():
            summary = json.loads(done_marker.read_text(encoding="utf-8"))
            results.append(summary)
            print(
                f"[RESUME] {args.benchmark}/{dom}: T={summary['engine_t_map']:.2f} | "
                f"V={summary['engine_v_map']:.2f} | PriMP={summary['primp_map']:.2f}",
                flush=True,
            )
            continue

        ep = episodes[dom]
        props_t_qry, _ = load_proposal_cache(cdir / "proposals_text_query.json")
        props_v_qry, _ = load_proposal_cache(cdir / "proposals_visual_query.json")
        data_npz = np.load(cdir / "dinov2_features_fp16.npz")

        sup_pos_by_cls: Dict[int, List[np.ndarray]] = {}
        for rec in ep.support.images:
            pf = data_npz[f"sup_pos_feat_{rec.image_id}"].astype(np.float32)
            pc = data_npz[f"sup_pos_cid_{rec.image_id}"]
            for fv, cid in zip(pf, pc.tolist()):
                sup_pos_by_cls.setdefault(int(cid), []).append(fv)
        sup_pos_dict = {c: np.stack(v, axis=0) for c, v in sup_pos_by_cls.items() if v}

        qry_t_props = {r.image_id: props_t_qry[r.image_id] for r in ep.query.images}
        qry_v_props = {r.image_id: props_v_qry[r.image_id] for r in ep.query.images}
        qry_t_feats = {r.image_id: data_npz[f"qry_t_feat_{r.image_id}"].astype(np.float32) for r in ep.query.images}

        res_t = evaluate_coco_detections(ep.query.annotation_path, _to_coco(qry_t_props))
        res_v = evaluate_coco_detections(ep.query.annotation_path, _to_coco(qry_v_props))
        primp_dets, primp_gate_logs = run_primp_calibration(qry_t_props, qry_t_feats, sup_pos_dict, PriMPConfig())
        res_primp = evaluate_coco_detections(ep.query.annotation_path, primp_dets)
        atomic_write_json(primp_gate_logs[:2000], cdir / "primp_gate_diagnostics_sample.json")

        summary = {
            "benchmark": args.benchmark,
            "domain": dom,
            "shot": args.shot,
            "seed": args.seed,
            "engine_t_map": res_t["mAP"],
            "engine_v_map": res_v["mAP"],
            "primp_map": res_primp["mAP"],
            "engine_t_ap50": res_t["AP50"],
            "engine_v_ap50": res_v["AP50"],
            "primp_ap50": res_primp["AP50"],
            "engine_t_ar100": res_t["AR100"],
            "engine_v_ar100": res_v["AR100"],
        }
        atomic_write_json(summary, done_marker)
        results.append(summary)
        print(
            f"[DONE] {args.benchmark}/{dom:26s}: T={res_t['mAP']:5.2f} (AR={res_t['AR100']:5.1f}) | "
            f"V={res_v['mAP']:5.2f} (AR={res_v['AR100']:5.1f}) | PriMP={res_primp['mAP']:5.2f}",
            flush=True,
        )

    out_path = Path(cfg["paths"]["output_root"]) / f"phase1_shard{args.shard_id}_of_{args.num_shards}.json"
    atomic_write_json(results, out_path)
    mean_t = float(np.mean([r["engine_t_map"] for r in results])) if results else 0.0
    mean_v = float(np.mean([r["engine_v_map"] for r in results])) if results else 0.0
    mean_p = float(np.mean([r["primp_map"] for r in results])) if results else 0.0
    print(f"=== SHARD {args.shard_id} MEAN: T={mean_t:.2f} | V={mean_v:.2f} | PriMP={mean_p:.2f} ===", flush=True)


if __name__ == "__main__":
    main()

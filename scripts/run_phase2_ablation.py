#!/usr/bin/env python3
"""Phase 2: Cache-First Fast Ablation Runner (A0 -> A7 + DB-Proto sub-ablations, 0-GPU / CPU)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import ProposalSet, load_proposal_cache
from src.evaluation.coco_eval import evaluate_coco_detections
from src.pipeline import ABLATION_PRESETS, AdaProtoICLPipeline, SupportFeaturePack
from src.prototypes.db_proto import DBProtoConfig
from src.routing.loo_gate import LOOGateConfig
from src.utils import atomic_write_json, load_yaml


def _merge_props(p_t: ProposalSet, p_v: ProposalSet, topk: int = 150) -> ProposalSet:
    boxes = np.concatenate([p_t.boxes_xyxy, p_v.boxes_xyxy], axis=0)
    scores = np.concatenate([p_t.scores, p_v.scores], axis=0)
    cids = np.concatenate([p_t.category_ids, p_v.category_ids], axis=0)
    if scores.size > topk:
        order = np.argsort(-scores)[:topk]
        boxes, scores, cids = boxes[order], scores[order], cids[order]
    return ProposalSet(p_t.image_id, boxes, scores, cids, "merged")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 fast cache-based ablation suite (A0->A6/A7).")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--tier", choices=["legacy", "frontier"], default="legacy")
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--ablations", nargs="+", default=["A0_text_only", "A2_visual_only", "A3_naive_ensemble", "A5_db_proto_fixed", "A6_loo_gate"])
    args = ap.parse_args()

    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)

    summary_table: Dict[str, Dict[str, float]] = {ab: {} for ab in args.ablations}

    for dom in domains:
        cache_dir = Path(cfg["paths"]["cache_root"]) / args.tier / f"{dom}_k{args.shot}_s{args.seed}"
        if not (cache_dir / "dinov2_features_fp16.npz").is_file():
            print(f"[SKIP] Missing cache for {dom}: {cache_dir}")
            continue

        ep = (
            load_rf20vl_episode(cfg["paths"]["data_root"], dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(cfg["paths"]["data_root"], dom, shot=args.shot, seed=args.seed)
        )
        props_t_sup, _ = load_proposal_cache(cache_dir / "proposals_text_support.json")
        props_t_qry, _ = load_proposal_cache(cache_dir / "proposals_text_query.json")
        props_v_sup, _ = load_proposal_cache(cache_dir / "proposals_visual_support.json")
        props_v_qry, _ = load_proposal_cache(cache_dir / "proposals_visual_query.json")
        npz = np.load(cache_dir / "dinov2_features_fp16.npz")

        sup_pack = SupportFeaturePack(
            pos_features_by_img={
                r.image_id: (npz[f"sup_pos_feat_{r.image_id}"].astype(np.float32), npz[f"sup_pos_cid_{r.image_id}"])
                for r in ep.support.images
            },
            hard_neg_by_img={
                r.image_id: npz[f"sup_neg_feat_{r.image_id}"].astype(np.float32)
                for r in ep.support.images
            },
            gt_by_img={
                r.image_id: (
                    np.asarray([a.bbox_xyxy for a in r.annotations], dtype=np.float32).reshape(-1, 4),
                    np.asarray([a.category_id for a in r.annotations], dtype=np.int64),
                )
                for r in ep.support.images
            },
        )
        sup_cands = {r.image_id: _merge_props(props_t_sup[r.image_id], props_v_sup[r.image_id]) for r in ep.support.images}
        sup_cand_feats = {r.image_id: npz[f"sup_cand_feat_{r.image_id}"].astype(np.float32) for r in ep.support.images}

        for ab_name in args.ablations:
            flags = ABLATION_PRESETS[ab_name]
            pipe = AdaProtoICLPipeline(
                db_cfg=DBProtoConfig(**{k: v for k, v in cfg["modules"]["db_proto"].items() if hasattr(DBProtoConfig, k)}),
                loo_cfg=LOOGateConfig(
                    tau_gate=cfg["modules"]["loo_gate"]["tau_gate"],
                    prior_epsilon=cfg["modules"]["loo_gate"].get("prior_epsilon", 0.02),
                    wbf_iou_thr=cfg["modules"]["loo_gate"].get("wbf_iou_thr", 0.55),
                ),
                ablation=flags,
            )
            pipe.fit_support(
                support_pack=sup_pack,
                support_props_t={r.image_id: props_t_sup[r.image_id] for r in ep.support.images},
                support_props_v={r.image_id: props_v_sup[r.image_id] for r in ep.support.images},
                support_cand_props=sup_cands,
                support_cand_feats=sup_cand_feats,
                class_ids=ep.support.sorted_category_ids,
            )

            all_dets: List[dict] = []
            for rec in ep.query.images:
                q_cand = _merge_props(props_t_qry[rec.image_id], props_v_qry[rec.image_id])
                q_feats = npz[f"qry_cand_feat_{rec.image_id}"].astype(np.float32)
                dets_i, _ = pipe.predict_query_image(
                    image_id=rec.image_id,
                    prop_t=props_t_qry[rec.image_id],
                    prop_v=props_v_qry[rec.image_id],
                    cand_prop=q_cand,
                    cand_feats=q_feats,
                )
                all_dets.extend(dets_i)

            ev = evaluate_coco_detections(ep.query.annotation_path, all_dets)
            summary_table[ab_name][dom] = ev["mAP"]

        print(f"[{dom}] " + " | ".join(f"{ab}={summary_table[ab].get(dom, 0.0):.2f}" for ab in args.ablations))

    means = {
        ab: round(float(np.mean(list(vals.values()))), 4) if vals else 0.0
        for ab, vals in summary_table.items()
    }
    out = {"benchmark": args.benchmark, "tier": args.tier, "means": means, "per_domain": summary_table}
    out_path = Path(cfg["paths"]["output_root"]) / f"phase2_{args.tier}_ablation_k{args.shot}_s{args.seed}.json"
    atomic_write_json(out, out_path)
    print("=== PHASE 2 MEAN mAP ===", means)


if __name__ == "__main__":
    main()

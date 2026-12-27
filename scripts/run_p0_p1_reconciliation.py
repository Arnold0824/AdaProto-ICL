#!/usr/bin/env python3
"""Controlled 2-Backbone, Sensitivity, Uniform Budget (K=16), and Calibration Verification Suite (0 GPU):

Reproduces five controlled verification studies deterministically from cached visual features:
  1. Override threshold sensitivity (`tau_override_loo`, `tau_override_acc`) & 19-domain stats
     excluding `water-meter` on RF20-VL (8B & 32B).
  2. Uniform query budget `K = 16` across all 20 RF20-VL domains for both 8B and 32B VLM judges.
  3. CD-FSOD Vision-Saturation Guard threshold sweep (`tau_vs` in {0.70..1.05}) and pruning rate.
  4. Strict 2-backbone controlled `AdaProto-ICL (2-BB)` matching `PriMP` backbones identically
     on both RF20-VL (20 domains) and CD-FSOD (6 domains).
  5. Calibration ECE / Brier / Prec@0.5 diagnostics for `PriMP` on both benchmarks.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import load_proposal_cache
from src.engines.primp_adapter import PriMPConfig, run_primp_calibration
from src.evaluation.coco_eval import evaluate_coco_detections
from src.prototypes.db_proto import DBProtoBank, DBProtoConfig
from src.routing.loo_gate import BranchDetections, MonotonicCalibrator, reliability_weighted_box_fusion
from src.utils import atomic_write_json, box_iou_matrix, load_yaml
from scripts.eval_frontier_f4_final import _load_best_ujudge_cache, evaluate_domain_f4_unified
from scripts.probe_breakthrough_algorithms import _build_coupled_proto_dets, compute_pu_aware_ap
from scripts.run_frontier_breakthrough import _build_oof_banks, _fit_dual_banks, _nms_branch_dets
from scripts.run_phase2_stats_and_diagnostics import paired_stats


def _eval_rf20vl_p1_domain(job: dict) -> Tuple[str, dict]:
    dom = job["dom"]
    cfg = load_yaml("configs/rf20vl_adaproto_icl.yaml")
    ep = load_rf20vl_episode(Path(cfg["paths"]["data_root"]), dom, seed=20261215)
    fdir = Path(cfg["paths"]["cache_root"]) / "frontier_vit7b16" / f"{dom}_k10_s20261215"
    fused = json.loads((fdir / "frontier_f39c_fused_dets.json").read_text(encoding="utf-8"))
    max_loo = float(job["max_loo_ap"])

    audit32, sc32 = _load_best_ujudge_cache(fdir, "qwen3_vl_32b_instruct")
    audit8, sc8 = _load_best_ujudge_cache(fdir, "qwen3_vl_8b_instruct")

    out = {"override_sweep_32b": {}, "uniform16": {}}
    # 1) Override threshold sweeps (32B)
    for name, kw in job["override_grid"].items():
        ev, _, meta = evaluate_domain_f4_unified(ep, fused, audit32, sc32, max_loo_ap=max_loo, **kw)
        out["override_sweep_32b"][name] = {"mAP": round(ev["mAP"], 3), "regime": meta["regime"]}

    # 2) Uniform max_boxes=16 fairness check (32B & 8B)
    ev32_16, _, m32 = evaluate_domain_f4_unified(ep, fused, audit32, sc32, max_loo_ap=max_loo, max_boxes_cap=16)
    ev8_16, _, m8 = evaluate_domain_f4_unified(ep, fused, audit8, sc8, max_loo_ap=max_loo, max_boxes_cap=16)
    out["uniform16"]["32b"] = {"mAP": round(ev32_16["mAP"], 4), "AP50": round(ev32_16["AP50"], 4), "AP75": round(ev32_16["AP75"], 4), "regime": m32["regime"]}
    out["uniform16"]["8b"] = {"mAP": round(ev8_16["mAP"], 4), "AP50": round(ev8_16["AP50"], 4), "AP75": round(ev8_16["AP75"], 4), "regime": m8["regime"]}
    return dom, out


def _eval_cdfsod_tau_vs_domain(job: dict) -> Tuple[str, dict]:
    dom = job["dom"]
    cfg = load_yaml("configs/cdfsod_adaproto_icl.yaml")
    ep = load_cdfsod_episode(Path(cfg["paths"]["data_root"]), dom, shot=10, seed=20261215)
    fdir = Path(cfg["paths"]["cache_root"]) / "frontier_vit7b16" / f"{dom}_k10_s20261215"
    fused = json.loads((fdir / "frontier_f39c_fused_dets.json").read_text(encoding="utf-8"))
    max_loo = float(job["max_loo_ap"])
    audit, sc = _load_best_ujudge_cache(fdir, "qwen3_vl_32b_instruct")

    res = {}
    for tv in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.05):
        ev, _, meta = evaluate_domain_f4_unified(ep, fused, audit, sc, max_loo_ap=max_loo, tau_vs=tv)
        res[f"tau_vs_{tv:.2f}"] = {"mAP": round(ev["mAP"], 4), "regime": meta["regime"], "n_qry": len(ep.query.images)}
    return dom, res


def _ece_prec50(scores: np.ndarray, tps: np.ndarray, n_bins: int = 10) -> dict:
    if len(scores) == 0:
        return {"ece": 0.0, "brier": 0.0, "prec_at_05": None, "fp_rate_at_05": None, "n_above_05": 0}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (scores >= edges[i]) & (scores < edges[i + 1] if i < n_bins - 1 else scores <= edges[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(tps[m].mean()) - float(scores[m].mean()))
    brier = float(np.mean((scores - tps) ** 2))
    hi = scores >= 0.50
    n_hi = int(hi.sum())
    p50 = float(tps[hi].mean()) if n_hi > 0 else float("nan")
    return {
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "prec_at_05": None if math.isnan(p50) else round(p50, 4),
        "fp_rate_at_05": None if math.isnan(p50) else round(1.0 - p50, 4),
        "n_above_05": n_hi,
    }


def _match_dets(boxes: np.ndarray, scores: np.ndarray, cids: np.ndarray, gt_b: np.ndarray, gt_c: np.ndarray) -> Tuple[List[float], List[float]]:
    if len(scores) == 0:
        return [], []
    order = np.argsort(-scores)
    boxes, scores, cids = boxes[order], scores[order], cids[order]
    used = np.zeros(len(gt_b), dtype=bool)
    ious = box_iou_matrix(boxes, gt_b) if len(gt_b) > 0 else np.zeros((len(boxes), 0), dtype=np.float32)
    tp_list = []
    for i in range(len(boxes)):
        hit = 0.0
        if len(gt_b) > 0:
            cand = np.where((gt_c == cids[i]) & (~used))[0]
            if len(cand) > 0:
                bi = cand[int(np.argmax(ious[i, cand]))]
                if float(ious[i, bi]) >= 0.50:
                    used[bi] = True
                    hit = 1.0
        tp_list.append(hit)
    return scores.tolist(), tp_list


def _eval_2bb_and_primp_ece_domain(job: dict) -> Tuple[str, dict]:
    """Strict 2-backbone AdaProto-2BB (T_raw + P_t ONLY, zero OWLv2!) + PriMP ECE on one domain."""
    bench, dom = job["bench"], job["dom"]
    cfg = load_yaml("configs/rf20vl_adaproto_icl.yaml" if bench == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml")
    ep = load_rf20vl_episode(Path(cfg["paths"]["data_root"]), dom, seed=20261215) if bench == "rf20vl" else load_cdfsod_episode(Path(cfg["paths"]["data_root"]), dom, shot=10, seed=20261215)
    ldir = Path(cfg["paths"]["cache_root"]) / "legacy" / f"{dom}_k10_s20261215"

    t_sup, _ = load_proposal_cache(ldir / "proposals_text_support.json")
    t_qry, _ = load_proposal_cache(ldir / "proposals_text_query.json")
    npz = np.load(ldir / "dinov2_features_fp16.npz")

    cids = ep.support.sorted_category_ids
    sup_ids = [r.image_id for r in ep.support.images]
    gt_by_img = {
        r.image_id: (
            np.asarray([a.bbox_xyxy for a in r.annotations], np.float32).reshape(-1, 4),
            np.asarray([a.category_id for a in r.annotations], np.int64),
        )
        for r in ep.support.images
    }
    pos_map = {r.image_id: (npz[f"sup_pos_feat_{r.image_id}"].astype(np.float32), npz[f"sup_pos_cid_{r.image_id}"]) for r in ep.support.images}
    neg_map = {r.image_id: npz[f"sup_neg_feat_{r.image_id}"].astype(np.float32) for r in ep.support.images}

    # Check if sup_t_feat exists; else align against sup_cand_feat (which starts with T_raw boxes on legacy phase1 cache!)
    db_cfg = DBProtoConfig(num_sub_prototypes=3, shrinkage_alpha=0.50, whitening_mode="within_class", lambda_bg=0.35, lambda_inter=0.20, pu_filter_hard_neg=True)
    db_f, lda_f = _fit_dual_banks(pos_map, neg_map, cids, db_cfg, 0.50)
    loo_b = _build_oof_banks(sup_ids, pos_map, neg_map, cids, db_cfg, 0.50)

    bl = {"T": {}, "P_t": {}}
    for r in ep.support.images:
        iid = r.image_id
        dbk, ldak = loo_b[iid]
        tb, ts, tc = t_sup[iid].boxes_xyxy, t_sup[iid].scores, t_sup[iid].category_ids
        bl["T"][iid] = BranchDetections(iid, tb, ts, tc, "T")
        f_key = f"sup_t_feat_{iid}" if f"sup_t_feat_{iid}" in npz else f"sup_cand_feat_{iid}"
        tf = npz[f_key].astype(np.float32)
        nt = min(len(tb), len(tf))
        bl["P_t"][iid] = _nms_branch_dets(_build_coupled_proto_dets(iid, tb[:nt], ts[:nt], tf[:nt], dbk, ldak, mode="hybrid_coupled", eta_loc=0.35, top_cls_per_box=2, branch_name="P_t"))

    lap, cal = {}, {}
    for bn in ("T", "P_t"):
        ap, rs, tp = compute_pu_aware_ap(bl[bn], gt_by_img, None, cids, iou_thr=0.50)
        lap[bn] = float(ap)
        cal[bn] = MonotonicCalibrator.fit_zero_grad(rs, tp, branch_name=bn)
    lg = np.array([(lap[b] + 0.02) / 0.08 for b in ("T", "P_t")], np.float64)
    lg -= lg.max(); ex = np.exp(lg); w = {b: float(p) for b, p in zip(("T", "P_t"), ex / ex.sum())}

    dets_2bb = []
    for r in ep.query.images:
        iid = r.image_id; ci = iid if isinstance(iid, str) else int(iid)
        tb, ts, tc = t_qry[iid].boxes_xyxy, t_qry[iid].scores, t_qry[iid].category_ids
        tf = npz[f"qry_t_feat_{iid}"].astype(np.float32); nt = min(len(tb), len(tf))
        bd = {
            "T": BranchDetections(iid, tb, ts, tc, "T"),
            "P_t": _nms_branch_dets(_build_coupled_proto_dets(iid, tb[:nt], ts[:nt], tf[:nt], db_f, lda_f, mode="hybrid_coupled", eta_loc=0.35, top_cls_per_box=2, branch_name="P_t")),
        }
        fu = reliability_weighted_box_fusion(bd, w, calibrators=cal, iou_thr=0.55, score_floor=0.001, topk=150)
        for bx, sc, c in zip(fu["boxes_xyxy"].tolist(), fu["scores"].tolist(), fu["category_ids"].tolist()):
            dets_2bb.append({"image_id": ci, "category_id": int(c), "bbox": [bx[0], bx[1], max(1e-6, bx[2]-bx[0]), max(1e-6, bx[3]-bx[1])], "score": float(sc)})
    ev_2bb = evaluate_coco_detections(ep.query.annotation_path, dets_2bb)

    # PriMP (KBS'26) exact detections for ECE / Brier / Prec@0.5!
    sup_pos_by_cls: Dict[int, List[np.ndarray]] = {}
    for r in ep.support.images:
        pf = npz[f"sup_pos_feat_{r.image_id}"].astype(np.float32)
        pc = npz[f"sup_pos_cid_{r.image_id}"]
        for fv, cid in zip(pf, pc.tolist()):
            sup_pos_by_cls.setdefault(int(cid), []).append(fv)
    sup_pos_dict = {c: np.stack(v, axis=0) for c, v in sup_pos_by_cls.items() if v}
    qry_t_props = {r.image_id: t_qry[r.image_id] for r in ep.query.images}
    qry_t_feats = {r.image_id: npz[f"qry_t_feat_{r.image_id}"].astype(np.float32) for r in ep.query.images}
    primp_dets, _ = run_primp_calibration(qry_t_props, qry_t_feats, sup_pos_dict, PriMPConfig())
    ev_primp = evaluate_coco_detections(ep.query.annotation_path, primp_dets)

    by_img: Dict[str, Tuple[list, list, list]] = {}
    for d in primp_dets:
        k = str(d["image_id"]); x, y, ww, hh = d["bbox"]
        b, s, c = by_img.setdefault(k, ([], [], []))
        b.append([x, y, x + ww, y + hh]); s.append(float(d["score"])); c.append(int(d["category_id"]))
    ps_all, pt_all = [], []
    for r in ep.query.images:
        gt_b = np.asarray([a.bbox_xyxy for a in r.annotations], np.float32).reshape(-1, 4)
        gt_c = np.asarray([a.category_id for a in r.annotations], np.int64)
        ent = by_img.get(str(r.image_id))
        if ent:
            s0, t0 = _match_dets(np.asarray(ent[0], np.float32), np.asarray(ent[1], np.float32), np.asarray(ent[2], np.int64), gt_b, gt_c)
            ps_all.extend(s0); pt_all.extend(t0)

    return dom, {
        "adaproto_2bb_mAP": round(ev_2bb["mAP"], 4),
        "adaproto_2bb_AP50": round(ev_2bb["AP50"], 4),
        "primp_mAP": round(ev_primp["mAP"], 4),
        "primp_scores": ps_all,
        "primp_tps": pt_all,
    }


def main() -> None:
    t0 = time.time()
    rf_doms = list(RF20VL_CANONICAL_DOMAINS)
    cd_doms = list(CDFSOD_CANONICAL_DOMAINS)

    # Use clean per-branch F3.9c max_loo_ap
    rf_f39c = json.loads(Path("experiments/rf20vl/frontier_abl_bma_perbranch_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))["per_domain"]
    cd_f39c = json.loads(Path("experiments/cd_fsod/frontier_f39c_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))["per_domain"]

    override_grid = {
        "ov_loo_0.20": {"tau_override_loo": 0.20, "tau_override_acc": 0.85},
        "ov_loo_0.25": {"tau_override_loo": 0.25, "tau_override_acc": 0.85},
        "ov_loo_0.30": {"tau_override_loo": 0.30, "tau_override_acc": 0.85},
        "ov_loo_0.35_def": {"tau_override_loo": 0.35, "tau_override_acc": 0.85},
        "ov_loo_0.40": {"tau_override_loo": 0.40, "tau_override_acc": 0.85},
        "ov_loo_0.50": {"tau_override_loo": 0.50, "tau_override_acc": 0.85},
        "ov_acc_0.75": {"tau_override_loo": 0.35, "tau_override_acc": 0.75},
        "ov_acc_0.80": {"tau_override_loo": 0.35, "tau_override_acc": 0.80},
        "ov_acc_0.90": {"tau_override_loo": 0.35, "tau_override_acc": 0.90},
    }

    with ProcessPoolExecutor(max_workers=8) as pool:
        rf_p1 = dict(pool.map(_eval_rf20vl_p1_domain, [{"dom": d, "max_loo_ap": float(max(rf_f39c[d]["loo_ap"].values())), "override_grid": override_grid} for d in rf_doms]))
        cd_tv = dict(pool.map(_eval_cdfsod_tau_vs_domain, [{"dom": d, "max_loo_ap": float(max(cd_f39c[d]["loo_ap"].values()))} for d in cd_doms]))
        rf_2bb = dict(pool.map(_eval_2bb_and_primp_ece_domain, [{"bench": "rf20vl", "dom": d} for d in rf_doms]))
        cd_2bb = dict(pool.map(_eval_2bb_and_primp_ece_domain, [{"bench": "cdfsod", "dom": d} for d in cd_doms]))

    # Aggregate results
    ov_summary = {}
    for k in override_grid:
        maps = [rf_p1[d]["override_sweep_32b"][k]["mAP"] for d in rf_doms]
        ov_doms = [d for d in rf_doms if rf_p1[d]["override_sweep_32b"][k]["regime"] == "OVERRIDE"]
        ov_summary[k] = {"mean_mAP": round(float(np.mean(maps)), 3), "n_override": len(ov_doms), "override_domains": ov_doms}

    u16_32 = [rf_p1[d]["uniform16"]["32b"]["mAP"] for d in rf_doms]
    u16_8 = [rf_p1[d]["uniform16"]["8b"]["mAP"] for d in rf_doms]

    # Excluding water-meter (19 domains) F4 paired stats
    f4_32 = json.loads(Path("experiments/rf20vl/frontier_f4_final_f39c_qwen3_vl_32b_instruct_k10_s20261215.json").read_text(encoding="utf-8"))["per_domain"]
    f4_8 = json.loads(Path("experiments/rf20vl/frontier_f4_final_f39c_qwen3_vl_8b_instruct_k10_s20261215.json").read_text(encoding="utf-8"))["per_domain"]
    doms_no_wm = [d for d in rf_doms if d != "water-meter"]
    excl_wm_32b = paired_stats([f4_32[d]["f4_mAP"] for d in doms_no_wm], [f4_32[d]["base_mAP"] for d in doms_no_wm])
    excl_wm_8b = paired_stats([f4_8[d]["f4_mAP"] for d in doms_no_wm], [f4_8[d]["base_mAP"] for d in doms_no_wm])

    # CD-FSOD tau_vs summary
    cd_tv_sum = {}
    for tv in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.05):
        k = f"tau_vs_{tv:.2f}"
        maps = [cd_tv[d][k]["mAP"] for d in cd_doms]
        skipped_imgs = sum(cd_tv[d][k]["n_qry"] for d in cd_doms if cd_tv[d][k]["regime"] == "SKIP")
        tot_imgs = sum(cd_tv[d][k]["n_qry"] for d in cd_doms)
        cd_tv_sum[k] = {
            "mean_mAP": round(float(np.mean(maps)), 3),
            "skipped_domains": [d for d in cd_doms if cd_tv[d][k]["regime"] == "SKIP"],
            "skipped_query_imgs": skipped_imgs,
            "skipped_pct": round(100.0 * skipped_imgs / max(1, tot_imgs), 1),
        }

    # Strict 2-backbone AdaProto-2BB vs PriMP + PriMP ECE
    rf_2bb_stats = paired_stats([rf_2bb[d]["adaproto_2bb_mAP"] for d in rf_doms], [rf_2bb[d]["primp_mAP"] for d in rf_doms])
    cd_2bb_stats = paired_stats([cd_2bb[d]["adaproto_2bb_mAP"] for d in cd_doms], [cd_2bb[d]["primp_mAP"] for d in cd_doms])

    rf_ps = np.concatenate([np.asarray(rf_2bb[d]["primp_scores"], np.float64) for d in rf_doms])
    rf_pt = np.concatenate([np.asarray(rf_2bb[d]["primp_tps"], np.float64) for d in rf_doms])
    cd_ps = np.concatenate([np.asarray(cd_2bb[d]["primp_scores"], np.float64) for d in cd_doms])
    cd_pt = np.concatenate([np.asarray(cd_2bb[d]["primp_tps"], np.float64) for d in cd_doms])

    report = {
        "P1_1_override_threshold_sweep_rf20vl_32b": ov_summary,
        "P1_1_rf20vl_f4_excluding_water_meter_19dom": {"32b": excl_wm_32b, "8b": excl_wm_8b},
        "P1_3_uniform_max_boxes_16_rf20vl": {
            "32b_mean_mAP": round(float(np.mean(u16_32)), 4),
            "32b_water_meter": rf_p1["water-meter"]["uniform16"]["32b"],
            "8b_mean_mAP": round(float(np.mean(u16_8)), 4),
            "8b_water_meter": rf_p1["water-meter"]["uniform16"]["8b"],
        },
        "P1_4_cdfsod_tau_vs_sweep_32b": cd_tv_sum,
        "P1_5_strict_2backbone_adaproto_vs_primp": {
            "rf20vl_20dom": rf_2bb_stats,
            "rf20vl_per_domain": {d: {"adaproto_2bb": rf_2bb[d]["adaproto_2bb_mAP"], "primp": rf_2bb[d]["primp_mAP"]} for d in rf_doms},
            "cdfsod_6dom": cd_2bb_stats,
            "cdfsod_per_domain": {d: {"adaproto_2bb": cd_2bb[d]["adaproto_2bb_mAP"], "primp": cd_2bb[d]["primp_mAP"]} for d in cd_doms},
        },
        "P1_8_primp_calibration_ece": {
            "rf20vl": _ece_prec50(rf_ps, rf_pt),
            "cdfsod": _ece_prec50(cd_ps, cd_pt),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_p = Path("experiments/rf20vl/phase2_controlled_reconciliation.json")
    atomic_write_json(report, out_p)
    print(f"=== SAVED {out_p} ({report['elapsed_s']}s) ===", flush=True)
    print("\n--- P1-1 OVERRIDE THRESHOLD SWEEP (RF20-VL 32B) ---")
    for k, v in ov_summary.items():
        print(f"  {k:16s}: mAP={v['mean_mAP']:6.2f} n_ov={v['n_override']} ({v['override_domains']})")
    print("\n--- P1-1 EXCLUDING WATER-METER (19 doms) ---")
    print("  32B:", excl_wm_32b)
    print("  8B :", excl_wm_8b)
    print("\n--- P1-3 UNIFORM max_boxes=16 (ALL 20 RF20-VL doms) ---")
    print(" ", report["P1_3_uniform_max_boxes_16_rf20vl"])
    print("\n--- P1-4 CD-FSOD tau_vs SWEEP (6 doms 32B) ---")
    for k, v in cd_tv_sum.items():
        print(f"  {k:12s}: mAP={v['mean_mAP']:6.2f} skipped={v['skipped_domains']} ({v['skipped_pct']}% imgs)")
    print("\n--- P1-5 STRICT 2-BACKBONE (T_raw + P_t, 0 OWLv2) vs PriMP ---")
    print("  RF20-VL:", rf_2bb_stats)
    print("  CD-FSOD:", cd_2bb_stats)
    print("\n--- P1-8 PriMP CALIBRATION ECE ---")
    print(" ", report["P1_8_primp_calibration_ece"])


if __name__ == "__main__":
    main()

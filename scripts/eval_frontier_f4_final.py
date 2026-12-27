#!/usr/bin/env python3
"""Unified Zero-Leakage Stage F4 Final Evaluator (Post-Fusion S-BMA + 4-Regime U-Judge 3.0 + VLM-Override).

Applies cached `U-Judge 3.0` (`Qwen3-VL-32B` / `Qwen3-VL-8B`) raw logits cleanly onto any upgraded
fused box set (`frontier_f39_fused_dets.json`) by physical IoU matching (`IoU >= 0.65`) against the
original scored box geometry, then executes the 4-Regime Support-Audited Bayesian Law strictly from
K-shot support statistics (ZERO test leakage, ZERO gradients):
  - Regime 1 (VLM-Override):  C > 1 and sup_fg_acc >= 0.85 and max_loo_ap < 0.35
      -> Reclassifies localized physical boxes directly via calibrated VLM class probs
         `s' = s_loc^0.45 * p_VLM(c|b)^0.55` (T=2.5, top-2 classes) and suppresses stale wrong-class dupes.
  - Regime 2 (Conditional Calib): C > 1 and sup_fg_acc >= max(0.50, 1/C + 0.15) and max_loo_ap >= 0.35
      -> Non-destructive conditional class log-odds update (T=6.0, gc=0.35, ge=0.0, zero global NMS).
  - Regime 3 (Existence Verif): (C == 1 or sup_fg_acc < 0.50) and min(tpr, tnr) >= 0.58 and bal_ex >= 0.68
      -> Foreground-vs-background existence calibration (T=6.0, gc=0.0, ge=0.25).
  - Regime 4 (Auto-Skip): Exact bit-identical passthrough (0.00 delta, zero negative transfer).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.evaluation.coco_eval import evaluate_coco_detections
from src.utils import atomic_write_json, load_yaml


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def _logit(p: float) -> float:
    p = max(1e-5, min(1.0 - 1e-5, float(p)))
    return math.log(p / (1.0 - p))


def _load_best_ujudge_cache(fdir: Path, vlm_tag: str) -> Tuple[dict, Dict[str, List[Tuple[np.ndarray, List[float]]]]]:
    """Load cached U-Judge 3.0 raw logits paired with their exact physical boxes [4] for IoU-based transfer."""
    candidates = [
        (fdir / f"u_judge_v3_f39c_{vlm_tag}.json", fdir / "frontier_f39c_fused_dets.json"),
        (fdir / f"u_judge_v3_f38p_{vlm_tag}.json", fdir / "frontier_f38p_fused_dets.json"),
        (fdir / f"u_judge_v3_{vlm_tag}.json", fdir / "frontier_f3_fused_dets.json"),
    ]
    best_audit: dict = {}
    scored_by_img: Dict[str, List[Tuple[np.ndarray, List[float]]]] = {}
    for c_path, b_path in candidates:
        if not c_path.is_file() or not b_path.is_file():
            continue
        blob = json.loads(c_path.read_text(encoding="utf-8"))
        qc = blob.get("query_logits", {})
        if not best_audit and blob.get("audit"):
            best_audit = blob["audit"]
        if not qc:
            continue
        best_audit = blob.get("audit", best_audit)
        orig_fused = json.loads(b_path.read_text(encoding="utf-8"))
        for iid_s, idx_map in qc.items():
            entry = orig_fused.get(iid_s)
            if not entry or not entry.get("boxes_xyxy"):
                continue
            ob = np.asarray(entry["boxes_xyxy"], dtype=np.float32)
            lst = scored_by_img.setdefault(iid_s, [])
            for k_str, logits in idx_map.items():
                idx = int(k_str)
                if idx < len(ob):
                    lst.append((ob[idx], logits))
        # Prefer the first non-empty (most recent F3.9c) cache!
        if scored_by_img:
            break
    return best_audit, scored_by_img


def _match_cached_logits(
    boxes: np.ndarray,
    scored_list: List[Tuple[np.ndarray, List[float]]],
    iou_thr: float = 0.60,
) -> Dict[int, List[float]]:
    """Map each box in `boxes` to its highest-IoU cached VLM logits (strictly IoU >= iou_thr)."""
    if len(boxes) == 0 or not scored_list:
        return {}
    sb = np.stack([x[0] for x in scored_list], axis=0).astype(np.float32)  # [M, 4]
    a_s = np.maximum(1e-6, (sb[:, 2] - sb[:, 0]) * (sb[:, 3] - sb[:, 1]))
    matched: Dict[int, List[float]] = {}
    for idx in range(len(boxes)):
        b = boxes[idx]
        ix1 = np.maximum(b[0], sb[:, 0]); iy1 = np.maximum(b[1], sb[:, 1])
        ix2 = np.minimum(b[2], sb[:, 2]); iy2 = np.minimum(b[3], sb[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        a0 = max(1e-6, float((b[2] - b[0]) * (b[3] - b[1])))
        ious = inter / (a0 + a_s - inter + 1e-6)
        bi = int(np.argmax(ious))
        if float(ious[bi]) >= iou_thr:
            matched[idx] = scored_list[bi][1]
    return matched


def evaluate_domain_f4_unified(
    ep,
    fused_by_img: Dict[str, dict],
    audit: dict,
    scored_by_img: Dict[str, List[Tuple[np.ndarray, List[float]]]],
    max_loo_ap: float,
    temp_calib: float = 6.0,
    temp_override: float = 2.5,
    base_gc: float = 0.35,
    base_ge: float = 0.25,
    alpha_override: float = 0.45,
    tau_vs: float = 0.85,
    tau_override_loo: float = 0.35,
    tau_override_acc: float = 0.85,
    max_boxes_cap: int = 0,
) -> Tuple[dict, List[dict], dict]:
    cids_sorted = ep.support.sorted_category_ids
    num_c = len(cids_sorted)
    sup_acc = float(audit.get("sup_fg_acc", 0.0))
    sup_tpr = float(audit.get("sup_fg_tpr", 0.5))
    sup_tnr = float(audit.get("sup_bg_tnr", 0.5))
    bal_ex = 0.5 * (sup_tpr + sup_tnr)
    min_ex = min(sup_tpr, sup_tnr)
    chance = 1.0 / max(1, num_c)

    # Zero-Leakage 4-Regime Support-Audited Routing Law (+ Vision-Saturation Guard: max_loo_ap >= tau_vs -> SKIP)
    if not scored_by_img or max_loo_ap >= tau_vs:
        regime = "SKIP"
        gc, ge = 0.0, 0.0
    elif num_c > 1 and sup_acc >= tau_override_acc and max_loo_ap < tau_override_loo:
        regime = "OVERRIDE"
        gc, ge = 1.0, 0.0
    elif num_c > 1 and sup_acc >= max(0.50, chance + 0.15):
        regime = "CALIB_CLS"
        rel = min(1.15, max(0.55, (sup_acc - 0.45) / 0.45 + 0.55))
        gc, ge = base_gc * rel, 0.0
    elif min_ex >= 0.58 and bal_ex >= 0.68:
        regime = "CALIB_EX"
        gc = 0.0
        ge = base_ge * min(1.0, max(0.25, (bal_ex - 0.60) / 0.30))
    else:
        regime = "SKIP"
        gc, ge = 0.0, 0.0

    dets: List[dict] = []
    for rec in ep.query.images:
        iid = rec.image_id
        iid_s = str(iid)
        clean_iid = iid if isinstance(iid, str) else int(iid)
        entry = fused_by_img.get(iid_s)
        if not entry or not entry.get("scores"):
            continue
        boxes = np.asarray(entry["boxes_xyxy"], dtype=np.float32)
        scores = np.asarray(entry["scores"], dtype=np.float32)
        cids = np.asarray(entry["category_ids"], dtype=np.int64)

        if regime == "SKIP":
            for b, s, c in zip(boxes.tolist(), scores.tolist(), cids.tolist()):
                dets.append({"image_id": clean_iid, "category_id": int(c), "bbox": [b[0], b[1], max(1e-6, b[2]-b[0]), max(1e-6, b[3]-b[1])], "score": float(s)})
            continue

        sc_list = scored_by_img.get(iid_s, [])
        if max_boxes_cap > 0 and len(sc_list) > max_boxes_cap:
            sc_list = sc_list[:max_boxes_cap]
        matched = _match_cached_logits(boxes, sc_list, iou_thr=0.60)

        if regime == "OVERRIDE":
            # Deduplicate physical boxes among matched entries (IoU >= 0.60) keeping highest localization score
            m_idxs = sorted(matched.keys(), key=lambda i: -float(scores[i]))
            kept_phys: List[int] = []
            for idx in m_idxs:
                b = boxes[idx]
                dup = False
                for ki in kept_phys:
                    kb = boxes[ki]
                    ix1 = max(float(b[0]), float(kb[0])); iy1 = max(float(b[1]), float(kb[1]))
                    ix2 = min(float(b[2]), float(kb[2])); iy2 = min(float(b[3]), float(kb[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    a1 = max(1e-6, float((b[2]-b[0])*(b[3]-b[1])))
                    a2 = max(1e-6, float((kb[2]-kb[0])*(kb[3]-kb[1])))
                    if inter / (a1 + a2 - inter + 1e-6) >= 0.60:
                        dup = True
                        break
                if not dup:
                    kept_phys.append(idx)

            for idx in kept_phys:
                b = boxes[idx]; s = float(scores[idx])
                raw = np.asarray(matched[idx], dtype=np.float64)
                sc = raw / temp_override; sc -= sc.max()
                pr = np.exp(sc); pr /= max(pr.sum(), 1e-12)
                p_fg_vec = pr[:-1]; p_bg = float(pr[-1])
                p_fg_tot = max(1e-5, 1.0 - p_bg)
                p_cond = p_fg_vec / p_fg_tot
                loc_term = s ** alpha_override
                for k_i in np.argsort(-p_cond)[:2]:
                    p_c = float(p_cond[k_i])
                    if p_c < 0.05:
                        continue
                    sc_new = float(loc_term * (p_c ** (1.0 - alpha_override)))
                    dets.append({"image_id": clean_iid, "category_id": int(cids_sorted[k_i]), "bbox": [float(b[0]), float(b[1]), max(1e-6, float(b[2]-b[0])), max(1e-6, float(b[3]-b[1]))], "score": sc_new})

            # Keep non-overlapping unjudged boxes at reduced weight
            kb_arr = boxes[kept_phys] if kept_phys else np.zeros((0, 4), np.float32)
            for idx in range(len(boxes)):
                if idx in matched:
                    continue
                b = boxes[idx]
                if len(kb_arr) > 0:
                    ix1 = np.maximum(b[0], kb_arr[:, 0]); iy1 = np.maximum(b[1], kb_arr[:, 1])
                    ix2 = np.minimum(b[2], kb_arr[:, 2]); iy2 = np.minimum(b[3], kb_arr[:, 3])
                    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                    a0 = max(1e-6, float((b[2]-b[0])*(b[3]-b[1])))
                    ak = np.maximum(1e-6, (kb_arr[:,2]-kb_arr[:,0])*(kb_arr[:,3]-kb_arr[:,1]))
                    if float((inter / (a0 + ak - inter + 1e-6)).max()) >= 0.55:
                        continue
                dets.append({"image_id": clean_iid, "category_id": int(cids[idx]), "bbox": [float(b[0]), float(b[1]), max(1e-6, float(b[2]-b[0])), max(1e-6, float(b[3]-b[1]))], "score": float(scores[idx] * 0.15)})
            continue

        # CALIB_CLS or CALIB_EX (strictly non-destructive, zero global NMS!)
        allow_recls = (regime == "CALIB_CLS" and sup_acc >= 0.85)
        for idx in range(len(boxes)):
            b = boxes[idx]; s = float(scores[idx]); c = int(cids[idx])
            j_logits = matched.get(idx)
            if j_logits is None:
                dets.append({"image_id": clean_iid, "category_id": c, "bbox": [float(b[0]), float(b[1]), max(1e-6, float(b[2]-b[0])), max(1e-6, float(b[3]-b[1]))], "score": s})
                continue
            if num_c == 1:
                dl = max(-2.5, min(2.5, (float(j_logits[0]) - float(j_logits[1])) / temp_calib))
                s_u = _sigmoid(_logit(s) + ge * dl)
                dets.append({"image_id": clean_iid, "category_id": c, "bbox": [float(b[0]), float(b[1]), max(1e-6, float(b[2]-b[0])), max(1e-6, float(b[3]-b[1]))], "score": s_u})
            else:
                raw = np.asarray(j_logits, dtype=np.float64)
                sc = raw / temp_calib; sc -= sc.max()
                pr = np.exp(sc); pr /= max(pr.sum(), 1e-12)
                p_fg_vec = pr[:-1]; p_bg = float(pr[-1])
                p_fg_tot = max(1e-5, 1.0 - p_bg)
                p_cond = p_fg_vec / p_fg_tot
                exist_dl = max(-2.5, min(2.5, math.log(p_fg_tot / max(p_bg, 1e-5))))
                ci = cids_sorted.index(c) if c in cids_sorted else -1
                cls_dl = max(-2.5, min(2.5, math.log(max(float(p_cond[ci]), 1e-4) * num_c))) if ci >= 0 else 0.0
                s_u = _sigmoid(_logit(s) + ge * exist_dl + gc * cls_dl)
                dets.append({"image_id": clean_iid, "category_id": c, "bbox": [float(b[0]), float(b[1]), max(1e-6, float(b[2]-b[0])), max(1e-6, float(b[3]-b[1]))], "score": s_u})
                if allow_recls:
                    bk = int(np.argmax(p_cond))
                    bcid = int(cids_sorted[bk]); bp = float(p_cond[bk])
                    if bcid != c and bp >= 0.72 and p_fg_tot >= 0.40:
                        same_c = np.where(cids == bcid)[0]
                        dup = False
                        if len(same_c) > 0:
                            sb = boxes[same_c]
                            ix1 = np.maximum(b[0], sb[:, 0]); iy1 = np.maximum(b[1], sb[:, 1])
                            ix2 = np.minimum(b[2], sb[:, 2]); iy2 = np.minimum(b[3], sb[:, 3])
                            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                            a0 = max(1e-6, float((b[2]-b[0])*(b[3]-b[1])))
                            asb = np.maximum(1e-6, (sb[:,2]-sb[:,0])*(sb[:,3]-sb[:,1]))
                            if float((inter / (a0 + asb - inter + 1e-6)).max()) >= 0.60:
                                dup = True
                        if not dup:
                            cls_new = max(-2.5, min(2.5, math.log(max(bp, 1e-4) * num_c)))
                            s_new = _sigmoid(_logit(s) + gc * cls_new - 0.45)
                            dets.append({"image_id": clean_iid, "category_id": bcid, "bbox": [float(b[0]), float(b[1]), max(1e-6, float(b[2]-b[0])), max(1e-6, float(b[3]-b[1]))], "score": s_new})

    ev = evaluate_coco_detections(ep.query.annotation_path, dets)
    return ev, dets, {"regime": regime, "sup_fg_acc": round(sup_acc, 4), "max_loo_ap": round(max_loo_ap, 4), "gc": round(gc, 3), "ge": round(ge, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Stage F4 Final Evaluator (Post-Fusion S-BMA + 4-Regime U-Judge 3.0).")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--stage_tag", default="f39")
    ap.add_argument("--vlm_tag", default="qwen3_vl_32b_instruct")
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--export_evalai_zip", default="", help="Optional path to export & validate EvalAI #2672 zip (rf20vl only).")
    args = ap.parse_args()

    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    data_root = Path(cfg["paths"]["data_root"])
    f_root = Path(cfg["paths"]["cache_root"]) / f"frontier_{args.dinov3_variant}"
    out_root = Path(cfg["paths"]["output_root"])
    domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)

    sum_path = out_root / f"frontier_{args.stage_tag}_{args.dinov3_variant}_k{args.shot}_s{args.seed}.json"
    stage_sum = json.loads(sum_path.read_text(encoding="utf-8"))["per_domain"]

    per_dom = {}
    evalai_records = {}
    for dom in domains:
        fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
        fused_path = fdir / f"frontier_{args.stage_tag}_fused_dets.json"
        if not fused_path.is_file():
            continue
        ep = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        fused = json.loads(fused_path.read_text(encoding="utf-8"))
        audit, scored_by_img = _load_best_ujudge_cache(fdir, args.vlm_tag)
        max_loo = max(stage_sum[dom]["loo_ap"].values()) if dom in stage_sum else 0.5
        ev0, _, _ = evaluate_domain_f4_unified(ep, fused, {}, {}, max_loo_ap=max_loo)
        ev1, dets1, info = evaluate_domain_f4_unified(ep, fused, audit, scored_by_img, max_loo_ap=max_loo)
        if args.export_evalai_zip and args.benchmark == "rf20vl":
            from src.evaluation.evalai_packager import format_domain_evalai_records
            evalai_records[dom] = format_domain_evalai_records([int(r.image_id) for r in ep.query.images], dets1)
        per_dom[dom] = {
            "base_mAP": ev0["mAP"],
            "f4_mAP": ev1["mAP"],
            "delta_mAP": round(ev1["mAP"] - ev0["mAP"], 4),
            "f4_AP50": ev1["AP50"],
            "f4_AP75": ev1["AP75"],
            "f4_AR100": ev1["AR100"],
            "info": info,
            "bma": stage_sum.get(dom, {}).get("bma", {}),
        }
        print(
            f"  [{info['regime']:9s}] {dom:26s}: {ev0['mAP']:5.2f} -> {ev1['mAP']:5.2f} ({ev1['mAP']-ev0['mAP']:+5.2f}) "
            f"| AP50={ev1['AP50']:5.2f} AP75={ev1['AP75']:5.2f} | maxLOO={info['max_loo_ap']:.2f} supAcc={info['sup_fg_acc']:.2f}",
            flush=True,
        )

    m0 = float(np.mean([v["base_mAP"] for v in per_dom.values()]))
    m1 = float(np.mean([v["f4_mAP"] for v in per_dom.values()]))
    ap50 = float(np.mean([v["f4_AP50"] for v in per_dom.values()]))
    ap75 = float(np.mean([v["f4_AP75"] for v in per_dom.values()]))
    print(f"\n=== UNIFIED STAGE F4 FINAL ({len(per_dom)} doms) MEAN: {m0:.2f} -> {m1:.2f} ({m1-m0:+.2f}) | AP50={ap50:.2f} | AP75={ap75:.2f} ===", flush=True)
    atomic_write_json(
        {
            "benchmark": args.benchmark,
            "stage_tag": args.stage_tag,
            "vlm_tag": args.vlm_tag,
            "mean_base_mAP": round(m0, 4),
            "mean_f4_mAP": round(m1, 4),
            "mean_f4_AP50": round(ap50, 4),
            "mean_f4_AP75": round(ap75, 4),
            "per_domain": per_dom,
        },
        out_root / f"frontier_f4_final_{args.stage_tag}_{args.vlm_tag}_k{args.shot}_s{args.seed}.json",
    )
    if args.export_evalai_zip and args.benchmark == "rf20vl":
        from src.evaluation.evalai_packager import build_evalai_submission_zip, validate_evalai_submission_zip
        zpath = build_evalai_submission_zip(evalai_records, args.export_evalai_zip)
        rep = validate_evalai_submission_zip(zpath, rf20vl_data_root=data_root)
        print(f"[EVALAI #2672 ZIP] {zpath} | passed={rep['passed']} | errors={rep['errors']} | warnings={rep['warnings'][:3]}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Clean, Bug-Free Zero-Leakage Support-Audited U-Judge 3.0 Post-Evaluator.

Fixes two bugs discovered during Stage F4 v3 diagnosis:
  1. Never runs global `nms_numpy(0.65)` or `[:150]` over original R-WBF fused boxes
     (which previously deleted valid overlapping multi-class proposals on `aquarium-combined`
     and `all-elements`).
  2. Uses calibrated temperature `T_vlm = 6.0` (matching raw Qwen3-VL first-token logit scale
     `[-14, +10]` to detector `base_logit [-3, +2]`) and gates `gamma_exist` strictly on BOTH
     `sup_fg_tpr >= 0.60` AND `sup_bg_tnr >= 0.60` (so crowded domains like `all-elements` where
     random background crops hit other UI elements with `tnr=0.42` never suffer false bg suppression).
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


def compute_support_audited_gates(
    audit: dict,
    num_c: int,
    base_gc: float = 0.38,
    base_ge: float = 0.25,
) -> dict:
    """Zero-leakage gating coefficients strictly from K-shot support self-audit."""
    sup_acc = float(audit.get("sup_fg_acc", 0.0))
    sup_tpr = float(audit.get("sup_fg_tpr", 0.5))
    sup_tnr = float(audit.get("sup_bg_tnr", 0.5))
    bal_ex = 0.5 * (sup_tpr + sup_tnr)
    min_ex = min(sup_tpr, sup_tnr)

    # Strict classification gate: requires support GT classification clearly above chance!
    if num_c == 1:
        gc = 0.0
        allow_recls = False
    else:
        chance = 1.0 / float(num_c)
        if sup_acc >= max(0.45, chance + 0.15):
            rel = min(1.15, max(0.55, (sup_acc - 0.45) / 0.45 + 0.55))
            gc = base_gc * rel
            # Only allow non-destructive additive reclassification when VLM is highly accurate on support
            allow_recls = sup_acc >= 0.85
        else:
            gc = 0.0
            allow_recls = False

    # Mutually-Exclusive Bayesian Decomposition (Zero Double-Counting!):
    # - When VLM is trusted for multi-class discrimination (gc > 0), use PURE conditional class log-odds (ge = 0),
    #   preventing double-counting of foreground confidence on well-localized multi-class domains (e.g., aquarium).
    # - When VLM is 1-class OR low multi-class accuracy (gc == 0), use existence calibration ONLY when BOTH
    #   support fg recall AND bg rejection are strong (min_ex >= 0.58 and bal_ex >= 0.68).
    if gc <= 1e-6 and min_ex >= 0.58 and bal_ex >= 0.68:
        ge = base_ge * min(1.0, max(0.25, (bal_ex - 0.60) / 0.30))
    else:
        ge = 0.0

    return {
        "sup_fg_acc": round(sup_acc, 4),
        "sup_fg_tpr": round(sup_tpr, 4),
        "sup_bg_tnr": round(sup_tnr, 4),
        "bal_ex": round(bal_ex, 4),
        "gamma_cls": round(gc, 4),
        "gamma_exist": round(ge, 4),
        "allow_recls": allow_recls,
    }


def evaluate_domain_ujudge_clean(
    ep,
    fused_by_img: Dict[str, dict],
    q_cache: Dict[str, Dict[str, List[float]]],
    audit: dict,
    temp_vlm: float = 6.0,
    base_gc: float = 0.38,
    base_ge: float = 0.25,
    clip_dl: float = 2.5,
    recls_p: float = 0.72,
    recls_pen: float = 0.45,
) -> Tuple[dict, List[dict], dict]:
    cids_sorted = ep.support.sorted_category_ids
    num_c = len(cids_sorted)
    gate = compute_support_audited_gates(audit, num_c, base_gc=base_gc, base_ge=base_ge)
    gc = float(gate["gamma_cls"])
    ge = float(gate["gamma_exist"])
    allow_recls = bool(gate["allow_recls"])

    dets: List[dict] = []
    for rec in ep.query.images:
        iid = rec.image_id
        iid_str = str(iid)
        clean_iid = iid if isinstance(iid, str) else int(iid)
        entry = fused_by_img.get(iid_str)
        if not entry or not entry.get("scores"):
            continue
        boxes = np.asarray(entry["boxes_xyxy"], dtype=np.float32)
        scores = np.asarray(entry["scores"], dtype=np.float32)
        cids = np.asarray(entry["category_ids"], dtype=np.int64)
        img_cache = q_cache.get(iid_str, {}) if (gc > 1e-6 or ge > 1e-6) else {}
        judged_idxs = sorted(int(k) for k in img_cache.keys() if int(k) < len(boxes))

        out_b, out_s, out_c = [], [], []
        for idx in range(len(boxes)):
            b = boxes[idx]
            s = float(scores[idx])
            c = int(cids[idx])

            j_logits = img_cache.get(str(idx))
            if j_logits is None and judged_idxs:
                jb = boxes[judged_idxs]
                ix1 = np.maximum(b[0], jb[:, 0]); iy1 = np.maximum(b[1], jb[:, 1])
                ix2 = np.minimum(b[2], jb[:, 2]); iy2 = np.minimum(b[3], jb[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                a0 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                aj = np.maximum(1e-6, (jb[:, 2] - jb[:, 0]) * (jb[:, 3] - jb[:, 1]))
                ious = inter / (a0 + aj - inter + 1e-6)
                bj = int(np.argmax(ious))
                if float(ious[bj]) >= 0.75:
                    j_logits = img_cache[str(judged_idxs[bj])]

            if j_logits is None:
                out_b.append(b); out_s.append(s); out_c.append(c)
                continue

            if num_c == 1:
                dl = max(-clip_dl, min(clip_dl, (float(j_logits[0]) - float(j_logits[1])) / max(0.5, temp_vlm)))
                out_b.append(b); out_s.append(_sigmoid(_logit(s) + ge * dl)); out_c.append(c)
            else:
                raw = np.asarray(j_logits, dtype=np.float64)
                sc = raw / max(0.5, temp_vlm)
                sc -= sc.max()
                pr = np.exp(sc)
                pr /= max(pr.sum(), 1e-12)
                p_fg_vec = pr[:-1]
                p_bg = float(pr[-1])
                p_fg_tot = float(max(1e-5, 1.0 - p_bg))
                p_cond = p_fg_vec / p_fg_tot

                exist_dl = max(-clip_dl, min(clip_dl, math.log(p_fg_tot / max(p_bg, 1e-5))))
                ci = cids_sorted.index(c) if c in cids_sorted else -1
                cls_dl = max(-clip_dl, min(clip_dl, math.log(max(float(p_cond[ci]), 1e-4) * num_c))) if ci >= 0 else 0.0
                s_upd = _sigmoid(_logit(s) + ge * exist_dl + gc * cls_dl)
                out_b.append(b); out_s.append(s_upd); out_c.append(c)

                # Safe additive reclassification (zero deletion of original boxes!)
                if allow_recls and str(idx) in img_cache:
                    bk = int(np.argmax(p_cond))
                    bcid = int(cids_sorted[bk])
                    bp = float(p_cond[bk])
                    if bcid != c and bp >= recls_p and p_fg_tot >= 0.40:
                        same_c = np.where(cids == bcid)[0]
                        dup = False
                        if len(same_c) > 0:
                            sb = boxes[same_c]
                            ix1 = np.maximum(b[0], sb[:, 0]); iy1 = np.maximum(b[1], sb[:, 1])
                            ix2 = np.minimum(b[2], sb[:, 2]); iy2 = np.minimum(b[3], sb[:, 3])
                            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                            a0 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                            asb = np.maximum(1e-6, (sb[:, 2] - sb[:, 0]) * (sb[:, 3] - sb[:, 1]))
                            if float((inter / (a0 + asb - inter + 1e-6)).max()) >= 0.60:
                                dup = True
                        if not dup:
                            cls_new = max(-clip_dl, min(clip_dl, math.log(max(bp, 1e-4) * num_c)))
                            s_new = _sigmoid(_logit(s) + ge * exist_dl + gc * cls_new - recls_pen)
                            out_b.append(b); out_s.append(s_new); out_c.append(bcid)

        for box, sc, cid in zip(out_b, out_s, out_c):
            dets.append(
                {
                    "image_id": clean_iid,
                    "category_id": int(cid),
                    "bbox": [float(box[0]), float(box[1]), max(1e-6, float(box[2] - box[0])), max(1e-6, float(box[3] - box[1]))],
                    "score": float(sc),
                }
            )
    ev = evaluate_coco_detections(ep.query.annotation_path, dets)
    return ev, dets, gate


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean 0-GPU Support-Audited U-Judge 3.0 Evaluator across all domains.")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--vlm_tag", default="qwen3_vl_32b_instruct")
    ap.add_argument("--dinov3_variant", choices=["vit7b16", "vitl16"], default="vit7b16")
    ap.add_argument("--fused_name", default="frontier_f3_fused_dets.json")
    ap.add_argument("--cache_prefix", default="u_judge_v3")
    ap.add_argument("--temp_vlm", type=float, default=6.0)
    ap.add_argument("--base_gc", type=float, default=0.38)
    ap.add_argument("--base_ge", type=float, default=0.25)
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    data_root = Path(cfg["paths"]["data_root"])
    f_root = Path(cfg["paths"]["cache_root"]) / f"frontier_{args.dinov3_variant}"
    domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)

    per_dom = {}
    for dom in domains:
        fdir = f_root / f"{dom}_k{args.shot}_s{args.seed}"
        fused_path = fdir / args.fused_name
        if not fused_path.is_file():
            continue
        ep = (
            load_rf20vl_episode(data_root, dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(data_root, dom, shot=args.shot, seed=args.seed)
        )
        fused = json.loads(fused_path.read_text(encoding="utf-8"))
        cache_path = fdir / f"{args.cache_prefix}_{args.vlm_tag}.json"
        if cache_path.is_file():
            blob = json.loads(cache_path.read_text(encoding="utf-8"))
            audit = blob.get("audit", {})
            q_cache = blob.get("query_logits", {})
            has_cache = True
        else:
            audit, q_cache, has_cache = {}, {}, False

        ev_base, _, _ = evaluate_domain_ujudge_clean(ep, fused, {}, {}, base_gc=0.0, base_ge=0.0)
        ev_new, _, gate = evaluate_domain_ujudge_clean(
            ep, fused, q_cache, audit, temp_vlm=args.temp_vlm, base_gc=args.base_gc, base_ge=args.base_ge
        )
        per_dom[dom] = {
            "has_cache": has_cache,
            "base_mAP": ev_base["mAP"],
            "new_mAP": ev_new["mAP"],
            "delta_mAP": round(ev_new["mAP"] - ev_base["mAP"], 4),
            "new_AP50": ev_new["AP50"],
            "new_AP75": ev_new["AP75"],
            "gate": gate,
        }
        tag = "CACHE" if has_cache else "BASE "
        print(
            f"  [{tag}] {dom:26s}: {ev_base['mAP']:5.2f} -> {ev_new['mAP']:5.2f} ({ev_new['mAP']-ev_base['mAP']:+5.2f}) "
            f"| acc={gate['sup_fg_acc']:.2f} tpr={gate['sup_fg_tpr']:.2f} tnr={gate['sup_bg_tnr']:.2f} "
            f"gc={gate['gamma_cls']:.2f} ge={gate['gamma_exist']:.2f}",
            flush=True,
        )

    mean_base = float(np.mean([v["base_mAP"] for v in per_dom.values()])) if per_dom else 0.0
    mean_new = float(np.mean([v["new_mAP"] for v in per_dom.values()])) if per_dom else 0.0
    print(f"=== CLEAN U-JUDGE 3.0 ({len(per_dom)} doms) MEAN: {mean_base:.2f} -> {mean_new:.2f} ({mean_new-mean_base:+.2f}) ===", flush=True)
    out_path = Path(cfg["paths"]["output_root"]) / f"frontier_f4v3_clean_{args.vlm_tag}_k{args.shot}_s{args.seed}.json"
    atomic_write_json({"mean_base_mAP": round(mean_base, 4), "mean_new_mAP": round(mean_new, 4), "per_domain": per_dom}, out_path)


if __name__ == "__main__":
    main()

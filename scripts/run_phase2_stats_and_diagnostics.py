#!/usr/bin/env python3
"""Phase 2: Comprehensive Statistical Significance, Mechanism Diagnostics & Sensitivity Sweeps (0 GPU).

Computes and atomically persists:
  1. Paired Wilcoxon signed-rank tests + 10,000-resample Paired Bootstrap 95% CIs + Win/Tie/Loss
     across all 20 RF20-VL domains AND all 6 CD-FSOD domains (plus 54-episode 3-seed stats if present).
  2. Mechanism Diagnostic A: PU-LOO-Gate support-only LOO-AP vs unseen query solo_mAP correlation
     (global & per-domain Spearman rho, Pearson r, top-1 / top-3 branch recall) across 26 domains.
  3. Mechanism Diagnostic B: S-BMA AP50 -> AP75 Localization Cliff Closure across 20 RF20-VL domains
     (w/o S-BMA vs Post-Fusion vs Per-Branch vs Dual-Stage S-BMA, paired Wilcoxon on AP75).
  4. Mechanism Diagnostic C: Vision-Saturation Guard (max_loo_ap >= tau_vs) 26-Domain Law &
     threshold sensitivity sweep tau_vs in {0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01}.
  5. Mechanism Diagnostic D: U-Judge 3.0 hyperparameter sensitivity plateau across 20 RF20-VL domains
     (temp_calib, base_gc, temp_override, alpha_override) via parallel CPU workers.
  6. Mechanism Diagnostic E: Calibration (ECE, Brier, High-Confidence Precision@0.5) comparing
     uncalibrated text/visual/PriMP vs calibrated AdaProto-ICL F3.9c / F4.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.base import load_proposal_cache
from src.utils import atomic_write_json, box_iou_matrix, load_yaml
from scripts.eval_frontier_f4_final import _load_best_ujudge_cache, evaluate_domain_f4_unified


def paired_stats(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 20261215) -> dict:
    """Paired non-parametric comparison of method A vs baseline B (delta = A - B)."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert va.shape == vb.shape and len(va) > 0
    diff = va - vb
    mean_a = float(np.mean(va))
    mean_b = float(np.mean(vb))
    mean_d = float(np.mean(diff))
    median_d = float(np.median(diff))

    wins = int(np.sum(diff > 1e-6))
    ties = int(np.sum(np.abs(diff) <= 1e-6))
    losses = int(np.sum(diff < -1e-6))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) >= 2:
        try:
            w_stat, p_two = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
            _, p_gt = wilcoxon(nz, alternative="greater", zero_method="wilcox")
            w_stat, p_two, p_gt = float(w_stat), float(p_two), float(p_gt)
        except Exception:
            w_stat, p_two, p_gt = float("nan"), float("nan"), float("nan")
    else:
        w_stat, p_two, p_gt = float("nan"), float("nan"), float("nan")

    return {
        "n": int(len(diff)),
        "mean_A": round(mean_a, 3),
        "mean_B": round(mean_b, 3),
        "mean_delta": round(mean_d, 3),
        "median_delta": round(median_d, 3),
        "bootstrap_95ci": [round(ci_lo, 3), round(ci_hi, 3)],
        "wins_ties_losses": [wins, ties, losses],
        "wilcoxon_stat": None if math.isnan(w_stat) else round(w_stat, 3),
        "wilcoxon_p_two_sided": None if math.isnan(p_two) else float(f"{p_two:.6g}"),
        "wilcoxon_p_greater": None if math.isnan(p_gt) else float(f"{p_gt:.6g}"),
    }


def _extract_dom_map(blob: dict, domains: Sequence[str], key_candidates: Sequence[str] = ("mAP", "f4_mAP", "v3_mAP")) -> Optional[List[float]]:
    pd = blob.get("per_domain", {})
    out = []
    for d in domains:
        if d not in pd:
            return None
        row = pd[d]
        val = None
        for k in key_candidates:
            if k in row and row[k] is not None:
                val = float(row[k])
                break
        if val is None:
            return None
        out.append(val)
    return out


def _extract_phase1_primp(rf_exp: Path, domains: Sequence[str]) -> Optional[List[float]]:
    leg_p = rf_exp / "legacy_v2c_vs_primp_k10_s20261215.json"
    if leg_p.is_file():
        blob = json.loads(leg_p.read_text(encoding="utf-8"))
        doms = blob.get("domains", {})
        if all(d in doms and "primp_kbs2026" in doms[d] for d in domains):
            return [float(doms[d]["primp_kbs2026"]) for d in domains]
    rows = []
    for p in sorted(rf_exp.glob("phase1_shard*_of_*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            rows.extend(obj)
    by_dom = {r["domain"]: r for r in rows if isinstance(r, dict) and "domain" in r}
    out = []
    for d in domains:
        if d not in by_dom:
            return None
        r = by_dom[d]
        val = r.get("primp_map")
        if val is None and isinstance(r.get("primp_kbs26"), dict):
            val = r["primp_kbs26"].get("mAP")
        if val is None:
            return None
        out.append(float(val))
    return out


def _extract_legacy_v2c(rf_exp: Path, domains: Sequence[str]) -> Optional[List[float]]:
    p1 = rf_exp / "legacy_breakthrough_probe.json"
    if p1.is_file():
        blob = json.loads(p1.read_text(encoding="utf-8"))
        m = blob.get("per_domain", {}).get("V2c_Hybrid_Coupled_Obj", {})
        if all(d in m for d in domains):
            return [float(m[d]) for d in domains]
    p2 = rf_exp / "legacy_v2c_vs_primp_k10_s20261215.json"
    if p2.is_file():
        blob = json.loads(p2.read_text(encoding="utf-8"))
        doms = blob.get("domains", {})
        if all(d in doms and "adaproto_legacy_v2c" in doms[d] for d in domains):
            return [float(doms[d]["adaproto_legacy_v2c"]) for d in domains]
    return None


def compute_loo_correlation(rf_f39c: dict, cd_f39c: dict) -> dict:
    """Diagnostic A: Support-only PU-LOO-AP vs unseen query solo_mAP across all 26 domains."""
    all_loo, all_qry = [], []
    dom_rhos = []
    top1_hits, top1_within_2pt, top3_hits, n_doms = 0, 0, 0, 0
    per_dom_diag = {}

    for bench, blob in (("rf20vl", rf_f39c), ("cdfsod", cd_f39c)):
        for dom, row in sorted(blob.get("per_domain", {}).items()):
            loo = row.get("loo_ap", {})
            solo = row.get("solo_mAP", {})
            common = sorted(set(loo.keys()) & set(solo.keys()))
            if len(common) < 3:
                continue
            xl = np.array([float(loo[b]) for b in common], dtype=np.float64)
            yq = np.array([float(solo[b]) for b in common], dtype=np.float64)
            all_loo.extend(xl.tolist())
            all_qry.extend(yq.tolist())

            rho = float(spearmanr(xl, yq).statistic) if np.std(xl) > 1e-9 and np.std(yq) > 1e-9 else float("nan")
            r_p = float(pearsonr(xl, yq).statistic) if np.std(xl) > 1e-9 and np.std(yq) > 1e-9 else float("nan")
            best_loo_b = common[int(np.argmax(xl))]
            best_qry_b = common[int(np.argmax(yq))]
            top3_loo = {common[i] for i in np.argsort(-xl)[:3]}
            hit1 = int(best_loo_b == best_qry_b)
            hit_near = int((float(solo[best_qry_b]) - float(solo[best_loo_b])) <= 2.5)
            hit3 = int(best_qry_b in top3_loo)
            top1_hits += hit1
            top1_within_2pt += hit_near
            top3_hits += hit3
            n_doms += 1
            if not math.isnan(rho):
                dom_rhos.append(rho)
            per_dom_diag[f"{bench}:{dom}"] = {
                "n_branches": len(common),
                "spearman_rho": None if math.isnan(rho) else round(rho, 4),
                "pearson_r": None if math.isnan(r_p) else round(r_p, 4),
                "top1_loo_branch": best_loo_b,
                "top1_qry_branch": best_qry_b,
                "top1_loo_qry_mAP": round(float(solo[best_loo_b]), 2),
                "oracle_best_qry_mAP": round(float(solo[best_qry_b]), 2),
                "fused_mAP": round(float(row["mAP"]), 2),
                "fused_minus_oracle_solo": round(float(row["mAP"]) - float(solo[best_qry_b]), 2),
            }

    g_rho, g_rho_p = spearmanr(all_loo, all_qry)
    g_r, g_r_p = pearsonr(all_loo, all_qry)
    return {
        "n_domains": n_doms,
        "n_branch_domain_pairs": len(all_loo),
        "global_spearman_rho": round(float(g_rho), 4),
        "global_spearman_p": float(f"{g_rho_p:.4g}"),
        "global_pearson_r": round(float(g_r), 4),
        "global_pearson_p": float(f"{g_r_p:.4g}"),
        "mean_within_domain_spearman_rho": round(float(np.mean(dom_rhos)), 4),
        "median_within_domain_spearman_rho": round(float(np.median(dom_rhos)), 4),
        "top1_exact_match_rate": round(top1_hits / max(1, n_doms), 4),
        "top1_within_2.5mAP_rate": round(top1_within_2pt / max(1, n_doms), 4),
        "top3_contains_oracle_rate": round(top3_hits / max(1, n_doms), 4),
        "n_fused_beats_oracle_solo": int(sum(1 for v in per_dom_diag.values() if v["fused_minus_oracle_solo"] > 0)),
        "mean_fused_minus_oracle_solo": round(float(np.mean([v["fused_minus_oracle_solo"] for v in per_dom_diag.values()])), 3),
        "per_domain": per_dom_diag,
    }


def compute_sbma_cliff_closure(rf_exp: Path, domains: Sequence[str]) -> dict:
    """Diagnostic B: AP50 -> AP75 localization cliff closure via S-BMA."""
    files = {
        "no_bma": rf_exp / "frontier_abl_bma_none_vit7b16_k10_s20261215.json",
        "post_only": rf_exp / "frontier_abl_bma_post_vit7b16_k10_s20261215.json",
        "per_branch": rf_exp / "frontier_abl_bma_perbranch_vit7b16_k10_s20261215.json",
        "dual_bma": rf_exp / "frontier_f39c_vit7b16_k10_s20261215.json",
    }
    loaded = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items() if p.is_file()}
    out = {"summary": {}, "paired_tests": {}, "per_domain_delta_AP75": {}}
    for k, blob in loaded.items():
        pd = blob["per_domain"]
        maps = [float(pd[d]["mAP"]) for d in domains]
        ap50s = [float(pd[d]["AP50"]) for d in domains]
        ap75s = [float(pd[d]["AP75"]) for d in domains]
        ratios = [a75 / max(a50, 1e-6) for a50, a75 in zip(ap50s, ap75s)]
        out["summary"][k] = {
            "mAP": round(float(np.mean(maps)), 3),
            "AP50": round(float(np.mean(ap50s)), 3),
            "AP75": round(float(np.mean(ap75s)), 3),
            "AP75_over_AP50": round(float(np.mean(ratios)), 4),
            "cliff_AP50_minus_AP75": round(float(np.mean(ap50s) - np.mean(ap75s)), 3),
        }
    if "per_branch" in loaded and "no_bma" in loaded:
        pd_d, pd_n = loaded["per_branch"]["per_domain"], loaded["no_bma"]["per_domain"]
        out["paired_tests"]["mAP_perbranch_vs_none"] = paired_stats([pd_d[d]["mAP"] for d in domains], [pd_n[d]["mAP"] for d in domains])
        out["paired_tests"]["AP50_perbranch_vs_none"] = paired_stats([pd_d[d]["AP50"] for d in domains], [pd_n[d]["AP50"] for d in domains])
        out["paired_tests"]["AP75_perbranch_vs_none"] = paired_stats([pd_d[d]["AP75"] for d in domains], [pd_n[d]["AP75"] for d in domains])
        for d in domains:
            out["per_domain_delta_AP75"][d] = {
                "no_bma_mAP": round(float(pd_n[d]["mAP"]), 2),
                "perbranch_mAP": round(float(pd_d[d]["mAP"]), 2),
                "delta_mAP": round(float(pd_d[d]["mAP"] - pd_n[d]["mAP"]), 2),
                "no_bma_AP75": round(float(pd_n[d]["AP75"]), 2),
                "perbranch_AP75": round(float(pd_d[d]["AP75"]), 2),
                "delta_AP75": round(float(pd_d[d]["AP75"] - pd_n[d]["AP75"]), 2),
            }
    return out


def _eval_ujudge_grid_domain(job: dict) -> Tuple[str, dict]:
    dom = job["dom"]
    cfg = load_yaml("configs/rf20vl_adaproto_icl.yaml")
    ep = load_rf20vl_episode(Path(cfg["paths"]["data_root"]), dom, seed=20261215)
    fdir = Path(cfg["paths"]["cache_root"]) / "frontier_vit7b16" / f"{dom}_k10_s20261215"
    fused = json.loads((fdir / "frontier_f39c_fused_dets.json").read_text(encoding="utf-8"))
    audit, scored = _load_best_ujudge_cache(fdir, job["vlm_tag"])
    max_loo = float(job["max_loo_ap"])

    res = {}
    for name, params in job["grid"].items():
        # Support sweeping tau_vs too by passing effective max_loo
        tau_vs = float(params.get("tau_vs", 0.85))
        eff_loo = 0.99 if max_loo >= tau_vs else min(max_loo, 0.84)
        ev, _, meta = evaluate_domain_f4_unified(
            ep, fused, audit, scored,
            max_loo_ap=eff_loo,
            temp_calib=float(params.get("temp_calib", 6.0)),
            temp_override=float(params.get("temp_override", 2.5)),
            base_gc=float(params.get("base_gc", 0.35)),
            base_ge=float(params.get("base_ge", 0.25)),
            alpha_override=float(params.get("alpha_override", 0.45)),
        )
        res[name] = {"mAP": round(ev["mAP"], 3), "AP50": round(ev["AP50"], 3), "AP75": round(ev["AP75"], 3), "regime": meta["regime"]}
    return dom, res


def compute_calibration_ece(benchmark: str, domains: Sequence[str], max_domains: int = 20) -> dict:
    """Diagnostic E: Expected Calibration Error (ECE) & Precision@0.5 of uncalibrated raw vs calibrated F3.9c / F4."""
    cfg_p = "configs/rf20vl_adaproto_icl.yaml" if benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_p)
    data_root = Path(cfg["paths"]["data_root"])
    cache_root = Path(cfg["paths"]["cache_root"])
    loader = load_rf20vl_episode if benchmark == "rf20vl" else load_cdfsod_episode

    def _ece_and_prec50(scores: np.ndarray, tps: np.ndarray, n_bins: int = 10) -> dict:
        if len(scores) == 0:
            return {"ece": 0.0, "brier": 0.0, "prec_at_05": 0.0, "n_above_05": 0, "fp_rate_at_05": 0.0}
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

    raw_s, raw_tp, sam_s, sam_tp, f39_s, f39_tp = [], [], [], [], [], []
    for dom in domains[:max_domains]:
        ep = load_rf20vl_episode(data_root, dom, seed=20261215) if benchmark == "rf20vl" else load_cdfsod_episode(data_root, dom, shot=10, seed=20261215)
        fdir = cache_root / "frontier_vit7b16" / f"{dom}_k10_s20261215"
        ldir = cache_root / "legacy" / f"{dom}_k10_s20261215"
        fused_p = fdir / "frontier_f39c_fused_dets.json"
        traw_p = ldir / "proposals_text_query.json"
        scls_p = fdir / "proposals_sam3_cls_query.json"
        if not fused_p.is_file() or not traw_p.is_file():
            continue
        fused = json.loads(fused_p.read_text(encoding="utf-8"))
        traw, _ = load_proposal_cache(traw_p)
        scls, _ = load_proposal_cache(scls_p) if scls_p.is_file() else ({}, {})
        for rec in ep.query.images:
            gt_b = np.asarray([a.bbox_xyxy for a in rec.annotations], dtype=np.float32).reshape(-1, 4)
            gt_c = np.asarray([a.category_id for a in rec.annotations], dtype=np.int64)
            iid = rec.image_id
            iid_s = str(iid)
            te = traw.get(iid)
            if te is not None and len(te.scores) > 0:
                s0, t0 = _match_dets(te.boxes_xyxy, te.scores, te.category_ids, gt_b, gt_c)
                raw_s.extend(s0); raw_tp.extend(t0)
            se = scls.get(iid)
            if se is not None and len(se.scores) > 0:
                ss, ts = _match_dets(se.boxes_xyxy, se.scores, se.category_ids, gt_b, gt_c)
                sam_s.extend(ss); sam_tp.extend(ts)
            fe = fused.get(iid_s)
            if fe and fe.get("scores"):
                s1, t1 = _match_dets(np.asarray(fe["boxes_xyxy"], np.float32), np.asarray(fe["scores"], np.float32), np.asarray(fe["category_ids"], np.int64), gt_b, gt_c)
                f39_s.extend(s1); f39_tp.extend(t1)

    return {
        "uncalibrated_T_raw": _ece_and_prec50(np.asarray(raw_s, np.float64), np.asarray(raw_tp, np.float64)),
        "uncalibrated_S_cls": _ece_and_prec50(np.asarray(sam_s, np.float64), np.asarray(sam_tp, np.float64)),
        "calibrated_F39c": _ece_and_prec50(np.asarray(f39_s, np.float64), np.asarray(f39_tp, np.float64)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip_grid", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    rf_exp = Path("experiments/rf20vl")
    cd_exp = Path("experiments/cd_fsod")
    rf_doms = list(RF20VL_CANONICAL_DOMAINS)
    cd_doms = list(CDFSOD_CANONICAL_DOMAINS)

    report: dict = {"rf20vl_significance": {}, "cdfsod_significance": {}}

    # 1) RF20-VL 20-domain paired statistical significance
    rf_series: Dict[str, List[float]] = {}
    p_primp = _extract_phase1_primp(rf_exp, rf_doms)
    if p_primp:
        rf_series["PriMP_KBS26"] = p_primp
    p_leg = _extract_legacy_v2c(rf_exp, rf_doms)
    if p_leg:
        rf_series["Legacy_V2c"] = p_leg

    json_specs = {
        "Frontier_Lite_300M": (rf_exp / "frontier_f39c_vitl_vitl16_k10_s20261215.json", ("mAP",)),
        "Frontier_Lite_300M_Rescued": (rf_exp / "frontier_f39c_vitl_rescued_vitl16_k10_s20261215.json", ("mAP",)),
        "F3_Pure9": (rf_exp / "frontier_f3_pure9_vit7b16_k10_s20261215.json", ("mAP",)),
        "F35_Base": (rf_exp / "frontier_f3_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_No_SBMA": (rf_exp / "frontier_abl_bma_none_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_Uniform_Fusion": (rf_exp / "frontier_abl_uniform_fusion_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_No_Mask_Purify": (rf_exp / "frontier_abl_no_mask_purify_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_No_Dual_LDA": (rf_exp / "frontier_abl_no_dual_lda_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_No_PU_All": (rf_exp / "frontier_abl_no_pu_all_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_No_PU_LOO_Only": (rf_exp / "frontier_abl_no_pu_loo_only_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_Post_BMA": (rf_exp / "frontier_abl_bma_post_vit7b16_k10_s20261215.json", ("mAP",)),
        "F39c_Full_0VLM": (rf_exp / "frontier_f39c_vit7b16_k10_s20261215.json", ("mAP",)),
        "F4_Final_32B_VSGuard": (rf_exp / "frontier_f4_final_f39c_qwen3_vl_32b_instruct_k10_s20261215.json", ("f4_mAP", "mAP")),
        "F4_Final_8B_VSGuard": (rf_exp / "frontier_f4_final_f39c_qwen3_vl_8b_instruct_k10_s20261215.json", ("f4_mAP", "mAP")),
    }
    for name, (fp, keys) in json_specs.items():
        if fp.is_file():
            vals = _extract_dom_map(json.loads(fp.read_text(encoding="utf-8")), rf_doms, keys)
            if vals:
                rf_series[name] = vals

    rf_pairs = [
        ("Legacy_V2c", "PriMP_KBS26"),
        ("Frontier_Lite_300M", "PriMP_KBS26"),
        ("Frontier_Lite_300M", "Legacy_V2c"),
        ("Frontier_Lite_300M_Rescued", "Frontier_Lite_300M"),
        ("F39c_Full_0VLM", "Frontier_Lite_300M_Rescued"),
        ("F39c_Full_0VLM", "F3_Pure9"),
        ("F39c_Full_0VLM", "F35_Base"),
        ("F39c_Full_0VLM", "F39c_No_SBMA"),
        ("F39c_Full_0VLM", "F39c_Uniform_Fusion"),
        ("F39c_Full_0VLM", "F39c_No_Mask_Purify"),
        ("F39c_Full_0VLM", "F39c_No_Dual_LDA"),
        ("F39c_Full_0VLM", "F39c_No_PU_All"),
        ("F39c_Full_0VLM", "F39c_No_PU_LOO_Only"),
        ("F39c_Full_0VLM", "F39c_Post_BMA"),
        ("F4_Final_32B_VSGuard", "F39c_Full_0VLM"),
        ("F4_Final_8B_VSGuard", "F39c_Full_0VLM"),
        ("F4_Final_32B_VSGuard", "F4_Final_8B_VSGuard"),
        ("F4_Final_32B_VSGuard", "PriMP_KBS26"),
    ]
    for a, b in rf_pairs:
        if a in rf_series and b in rf_series:
            report["rf20vl_significance"][f"{a}_vs_{b}"] = paired_stats(rf_series[a], rf_series[b])

    # 2) CD-FSOD 6-domain paired statistical significance (including published CD-ViTO ECCV'24 10-shot!)
    cd_series: Dict[str, List[float]] = {
        "CD_ViTO_ECCV24_FT": [60.5, 44.3, 30.8, 22.3, 12.8, 7.0],  # Canonical order: ArTaxOr, Clipart1k, DIOR, DeepFish, NEU-DET, UODD
    }
    cd_primp = _extract_phase1_primp(cd_exp, cd_doms)
    if cd_primp:
        cd_series["PriMP_KBS26"] = cd_primp
    cd_leg = _extract_legacy_v2c(cd_exp, cd_doms)
    if cd_leg:
        cd_series["Legacy_V2c"] = cd_leg
    for name, (fp, keys) in {
        "Frontier_Lite_300M": (cd_exp / "frontier_f39c_vitl_vitl16_k10_s20261215.json", ("mAP",)),
        "Frontier_Lite_300M_Rescued": (cd_exp / "frontier_f39c_vitl_rescued_vitl16_k10_s20261215.json", ("mAP",)),
        "F39c_Full_0VLM": (cd_exp / "frontier_f39c_vit7b16_k10_s20261215.json", ("mAP",)),
        "F4_Final_32B_VSGuard": (cd_exp / "frontier_f4_final_f39c_qwen3_vl_32b_instruct_k10_s20261215.json", ("f4_mAP", "mAP")),
        "F4_Final_8B_VSGuard": (cd_exp / "frontier_f4_final_f39c_qwen3_vl_8b_instruct_k10_s20261215.json", ("f4_mAP", "mAP")),
    }.items():
        if fp.is_file():
            vals = _extract_dom_map(json.loads(fp.read_text(encoding="utf-8")), cd_doms, keys)
            if vals:
                cd_series[name] = vals

    for a, b in [
        ("Legacy_V2c", "PriMP_KBS26"),
        ("Legacy_V2c", "CD_ViTO_ECCV24_FT"),
        ("Frontier_Lite_300M", "CD_ViTO_ECCV24_FT"),
        ("Frontier_Lite_300M_Rescued", "Frontier_Lite_300M"),
        ("Frontier_Lite_300M_Rescued", "CD_ViTO_ECCV24_FT"),
        ("F39c_Full_0VLM", "Frontier_Lite_300M_Rescued"),
        ("F39c_Full_0VLM", "PriMP_KBS26"),
        ("F39c_Full_0VLM", "CD_ViTO_ECCV24_FT"),
        ("F4_Final_32B_VSGuard", "F39c_Full_0VLM"),
        ("F4_Final_8B_VSGuard", "F39c_Full_0VLM"),
        ("F4_Final_32B_VSGuard", "F4_Final_8B_VSGuard"),
        ("F4_Final_32B_VSGuard", "CD_ViTO_ECCV24_FT"),
        ("F4_Final_8B_VSGuard", "CD_ViTO_ECCV24_FT"),
    ]:
        if a in cd_series and b in cd_series:
            report["cdfsod_significance"][f"{a}_vs_{b}"] = paired_stats(cd_series[a], cd_series[b])

    # 3) Diagnostic A: PU-LOO-Gate correlation across 26 domains
    rf_f39c = json.loads((rf_exp / "frontier_f39c_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))
    cd_f39c = json.loads((cd_exp / "frontier_f39c_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))
    report["diag_A_loo_correlation"] = compute_loo_correlation(rf_f39c, cd_f39c)

    # 4) Diagnostic B: S-BMA AP50->AP75 Cliff Closure
    report["diag_B_sbma_cliff_closure"] = compute_sbma_cliff_closure(rf_exp, rf_doms)

    # 5) Diagnostic C & D: U-Judge 3.0 & Vision-Saturation Guard Sensitivity Plateau on 20 RF20-VL domains
    if not args.skip_grid:
        grid = {
            "default": {"tau_vs": 0.85, "temp_calib": 6.0, "base_gc": 0.35, "temp_override": 2.5, "alpha_override": 0.45},
            # tau_vs sweep
            "tau_vs_0.70": {"tau_vs": 0.70},
            "tau_vs_0.75": {"tau_vs": 0.75},
            "tau_vs_0.80": {"tau_vs": 0.80},
            "tau_vs_0.90": {"tau_vs": 0.90},
            "tau_vs_0.95": {"tau_vs": 0.95},
            "tau_vs_none": {"tau_vs": 1.05},
            # temp_calib sweep
            "T_calib_3.0": {"temp_calib": 3.0},
            "T_calib_4.5": {"temp_calib": 4.5},
            "T_calib_8.0": {"temp_calib": 8.0},
            "T_calib_10.0": {"temp_calib": 10.0},
            # base_gc sweep
            "gc_0.20": {"base_gc": 0.20},
            "gc_0.30": {"base_gc": 0.30},
            "gc_0.45": {"base_gc": 0.45},
            "gc_0.60": {"base_gc": 0.60},
            # override alpha sweep
            "alpha_ov_0.30": {"alpha_override": 0.30},
            "alpha_ov_0.60": {"alpha_override": 0.60},
            "T_ov_1.5": {"temp_override": 1.5},
            "T_ov_4.0": {"temp_override": 4.0},
        }
        jobs = [
            {
                "dom": d,
                "vlm_tag": "qwen3_vl_32b_instruct",
                "max_loo_ap": float(max(rf_f39c["per_domain"][d]["loo_ap"].values())),
                "grid": grid,
            }
            for d in rf_doms
        ]
        per_dom_grid = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for d, r in pool.map(_eval_ujudge_grid_domain, jobs):
                per_dom_grid[d] = r
        sweep_summary = {}
        for gname in grid:
            maps = [per_dom_grid[d][gname]["mAP"] for d in rf_doms]
            ap50s = [per_dom_grid[d][gname]["AP50"] for d in rf_doms]
            ap75s = [per_dom_grid[d][gname]["AP75"] for d in rf_doms]
            n_skip = sum(1 for d in rf_doms if per_dom_grid[d][gname]["regime"] == "SKIP")
            sweep_summary[gname] = {
                "mAP": round(float(np.mean(maps)), 3),
                "AP50": round(float(np.mean(ap50s)), 3),
                "AP75": round(float(np.mean(ap75s)), 3),
                "n_skip": n_skip,
            }
        report["diag_CD_ujudge_sensitivity_rf20vl"] = sweep_summary
    else:
        prev_p = rf_exp / "phase2_stats_and_mechanism_diagnostics.json"
        if prev_p.is_file():
            prev_blob = json.loads(prev_p.read_text(encoding="utf-8"))
            if "diag_CD_ujudge_sensitivity_rf20vl" in prev_blob:
                report["diag_CD_ujudge_sensitivity_rf20vl"] = prev_blob["diag_CD_ujudge_sensitivity_rf20vl"]

    # 6) Diagnostic E: Calibration ECE & High-Confidence Precision@0.5
    report["diag_E_calibration_ece"] = {
        "rf20vl": compute_calibration_ece("rf20vl", rf_doms),
        "cdfsod": compute_calibration_ece("cdfsod", cd_doms),
    }

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_path = rf_exp / "phase2_stats_and_mechanism_diagnostics.json"
    atomic_write_json(report, out_path)
    print(f"=== SAVED {out_path} ({report['elapsed_s']}s) ===", flush=True)
    print("\n--- KEY STATISTICAL TESTS (RF20-VL 20 doms) ---")
    for k, v in report["rf20vl_significance"].items():
        print(f"  {k:44s}: {v['mean_A']:6.2f} vs {v['mean_B']:6.2f} (delta={v['mean_delta']:+6.2f}, 95%CI={v['bootstrap_95ci']}, W/T/L={v['wins_ties_losses']}, p={v['wilcoxon_p_two_sided']})")
    print("\n--- KEY STATISTICAL TESTS (CD-FSOD 6 doms) ---")
    for k, v in report["cdfsod_significance"].items():
        print(f"  {k:44s}: {v['mean_A']:6.2f} vs {v['mean_B']:6.2f} (delta={v['mean_delta']:+6.2f}, 95%CI={v['bootstrap_95ci']}, W/T/L={v['wins_ties_losses']}, p={v['wilcoxon_p_two_sided']})")
    da = report["diag_A_loo_correlation"]
    print(f"\n--- DIAG A (PU-LOO-Gate 26-dom): global Spearman={da['global_spearman_rho']} (p={da['global_spearman_p']}), within-dom mean rho={da['mean_within_domain_spearman_rho']}, top3-oracle={da['top3_contains_oracle_rate']}, fused>oracle={da['n_fused_beats_oracle_solo']}/{da['n_domains']} ({da['mean_fused_minus_oracle_solo']:+.2f} mAP) ---")
    print("\n--- DIAG B (S-BMA Cliff Closure) ---")
    for k, v in report["diag_B_sbma_cliff_closure"]["summary"].items():
        print(f"  {k:12s}: mAP={v['mAP']:6.2f} AP50={v['AP50']:6.2f} AP75={v['AP75']:6.2f} ratio={v['AP75_over_AP50']:.4f}")
    if "diag_CD_ujudge_sensitivity_rf20vl" in report:
        print("\n--- DIAG C/D (U-Judge 3.0 & VS-Guard Sensitivity Plateau) ---")
        for k, v in report["diag_CD_ujudge_sensitivity_rf20vl"].items():
            print(f"  {k:16s}: mAP={v['mAP']:6.2f} AP50={v['AP50']:6.2f} AP75={v['AP75']:6.2f} n_skip={v['n_skip']}")
    print("\n--- DIAG E (Calibration ECE) ---", report["diag_E_calibration_ece"])


if __name__ == "__main__":
    main()

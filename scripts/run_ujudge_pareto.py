#!/usr/bin/env python3
"""Reproducible U-Judge 3.0 Budget Pareto Frontier & Regime Ablation (RF20-VL 20 domains, 0 GPU).

Uses the finalized, reconciled F3.9c (36.8803 mAP) fused detections and cached U-Judge 3.0 logits
for BOTH Qwen3-VL-32B and Qwen3-VL-8B to compute:
  1. Budget Pareto frontier K in {0, 1, 2, 4, 8, 12, 16, full} (exact scored crops & mAP/AP50/AP75)
  2. Regime ablation: 0-VLM (36.88) -> Calib-Only (no VLM-Override) -> Full 4-Regime -> +VS-Guard
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.utils import atomic_write_json, load_yaml
from scripts.eval_frontier_f4_final import _load_best_ujudge_cache, evaluate_domain_f4_unified


TOPK_SWEEP = (0, 1, 2, 4, 8, 12, 16, 32)


def _eval_dom(job: dict) -> Tuple[str, dict]:
    dom = job["dom"]
    vlm_tag = job["vlm_tag"]
    max_loo = float(job["max_loo_ap"])
    cfg = load_yaml("configs/rf20vl_adaproto_icl.yaml")
    ep = load_rf20vl_episode(Path(cfg["paths"]["data_root"]), dom, seed=20261215)
    fdir = Path(cfg["paths"]["cache_root"]) / "frontier_vit7b16" / f"{dom}_k10_s20261215"
    fused = json.loads((fdir / "frontier_f39c_fused_dets.json").read_text(encoding="utf-8"))
    audit, scored = _load_best_ujudge_cache(fdir, vlm_tag)

    pareto = {}
    for k in TOPK_SWEEP:
        if k == 0:
            ev, _, meta = evaluate_domain_f4_unified(ep, fused, {}, {}, max_loo_ap=max_loo)
            n_crops = 0
        else:
            ev, _, meta = evaluate_domain_f4_unified(ep, fused, audit, scored, max_loo_ap=max_loo, max_boxes_cap=k)
            n_crops = 0 if meta["regime"] == "SKIP" else sum(min(k, len(v)) for v in scored.values())
        pareto[str(k)] = {"mAP": round(ev["mAP"], 4), "AP50": round(ev["AP50"], 4), "AP75": round(ev["AP75"], 4), "crops": int(n_crops), "regime": meta["regime"]}

    # Regime ablations: (a) Calib-Only (disable OVERRIDE via tau_override_loo=-1.0), (b) Full w/o VS-Guard (tau_vs=1.05), (c) Full + VS-Guard
    ev_cal, _, _ = evaluate_domain_f4_unified(ep, fused, audit, scored, max_loo_ap=max_loo, tau_override_loo=-1.0)
    ev_novs, _, _ = evaluate_domain_f4_unified(ep, fused, audit, scored, max_loo_ap=max_loo, tau_vs=1.05)
    ev_full, _, _ = evaluate_domain_f4_unified(ep, fused, audit, scored, max_loo_ap=max_loo, tau_vs=0.85)
    return dom, {
        "pareto": pareto,
        "calib_only": round(ev_cal["mAP"], 4),
        "full_no_vs_guard": round(ev_novs["mAP"], 4),
        "full_plus_vs_guard": round(ev_full["mAP"], 4),
    }


def main() -> None:
    t0 = time.time()
    rf_doms = list(RF20VL_CANONICAL_DOMAINS)
    f39c = json.loads(Path("experiments/rf20vl/frontier_f39c_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))["per_domain"]

    out_all = {}
    for label, vlm_tag in (("qwen3_vl_32b", "qwen3_vl_32b_instruct"), ("qwen3_vl_8b", "qwen3_vl_8b_instruct")):
        jobs = [{"dom": d, "vlm_tag": vlm_tag, "max_loo_ap": float(max(f39c[d]["loo_ap"].values()))} for d in rf_doms]
        with ProcessPoolExecutor(max_workers=8) as pool:
            per_dom = dict(pool.map(_eval_dom, jobs))

        pareto_sum = {}
        for k in TOPK_SWEEP:
            ks = str(k)
            pareto_sum[ks] = {
                "mAP": round(float(np.mean([per_dom[d]["pareto"][ks]["mAP"] for d in rf_doms])), 4),
                "AP50": round(float(np.mean([per_dom[d]["pareto"][ks]["AP50"] for d in rf_doms])), 4),
                "AP75": round(float(np.mean([per_dom[d]["pareto"][ks]["AP75"] for d in rf_doms])), 4),
                "total_active_crops": int(sum(per_dom[d]["pareto"][ks]["crops"] for d in rf_doms)),
            }
        reg_sum = {
            "f39c_no_vlm": pareto_sum["0"]["mAP"],
            "ujudge_calib_only_no_override": round(float(np.mean([per_dom[d]["calib_only"] for d in rf_doms])), 4),
            "ujudge_full_4regime_no_vs_guard": round(float(np.mean([per_dom[d]["full_no_vs_guard"] for d in rf_doms])), 4),
            "ujudge_full_4regime_plus_vs_guard": round(float(np.mean([per_dom[d]["full_plus_vs_guard"] for d in rf_doms])), 4),
            "ujudge_uniform_max16_plus_vs_guard": pareto_sum["16"]["mAP"],
        }
        out_all[label] = {"pareto_topk": pareto_sum, "regime_ablation": reg_sum}
        print(f"\n=== U-JUDGE PARETO & REGIME ABLATION ({label}) ===")
        for k in TOPK_SWEEP:
            r = pareto_sum[str(k)]
            print(f"  K={k:2d}: mAP={r['mAP']:6.2f} AP50={r['AP50']:6.2f} AP75={r['AP75']:6.2f} crops={r['total_active_crops']:6d}")
        print("  Regimes:", reg_sum)

    # Top-level backward-compatible keys point to 32B while also storing full 32B & 8B tables
    final_blob = {
        "pareto_topk": out_all["qwen3_vl_32b"]["pareto_topk"],
        "regime_ablation": out_all["qwen3_vl_32b"]["regime_ablation"],
        "by_vlm": out_all,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = Path("experiments/rf20vl/phase2_ujudge_pareto_and_ablation.json")
    atomic_write_json(final_blob, out_p)
    print(f"=== SAVED {out_p} ({final_blob['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()

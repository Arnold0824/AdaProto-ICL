#!/usr/bin/env python3
"""Build strictly clean, publication-ready tables and JSON bundles in `experiments/paper_data/`.

Zero internal codenames (no F3/F3.5/F3.8/F3.9c/F4/V2c/P0/P1/Blind QA/shard/task IDs).
Includes strict automated numerical consistency assertions and a forbidden-codename linter
across every generated artifact in `experiments/paper_data/`.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
RF_DIR = EXP / "rf20vl"
CD_DIR = EXP / "cd_fsod"
OUT = EXP / "paper_data"

RF20_DOMAINS = [
    "actions",
    "aerial-airport",
    "all-elements",
    "aquarium-combined",
    "defect-detection",
    "dentalai",
    "flir-camera-objects",
    "gwhd2021",
    "lacrosse-object-detection",
    "new-defects-in-wood",
    "orionproducts",
    "paper-parts",
    "recode-waste",
    "soda-bottles",
    "the-dreidel-project",
    "trail-camera",
    "water-meter",
    "wb-prova",
    "wildfire-smoke",
    "x-ray-id",
]

CDFSOD_DOMAINS = ["ArTaxOr", "Clipart1k", "DIOR", "DeepFish", "NEU-DET", "UODD"]

# Published CD-ViTO (ECCV 2024, arXiv:2402.03094 Table 1) ViT-L/14 fine-tuned benchmarks
CD_VITO_10SHOT = {
    "ArTaxOr": 60.5,
    "Clipart1k": 44.3,
    "DIOR": 30.8,
    "DeepFish": 22.3,
    "NEU-DET": 12.8,
    "UODD": 7.0,
}

# Strict ban list: NONE of these internal engineering codenames may appear in `experiments/paper_data/`
FORBIDDEN_PATTERNS = [
    r"\bF3(?:\.\d+)?\b",
    r"\bF3\.9c\b",
    r"\bf39c?\b",
    r"\bf38p?\b",
    r"\bF4(?:v\d+)?\b",
    r"\bf4_",
    r"\bV2[abcd]\b",
    r"\bv2c\b",
    r"\bP0-\d\b",
    r"\bP1-\d\b",
    r"Blind QA",
    r"blind_qa",
    r"shard\d",
    r"\btask-\d+\b",
    r"\bQwen4\b",
]


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _extract_rf20_phase1() -> Dict[str, Dict[str, float]]:
    rows = []
    for fn in ("phase1_shard0_of_2.json", "phase1_shard1_of_2.json"):
        p = RF_DIR / fn
        if not p.is_file():
            p = EXP / "_archive" / "rf20vl" / fn
        rows.extend(_load(p))
    by_dom = {r["domain"]: r for r in rows}
    assert set(by_dom.keys()) == set(RF20_DOMAINS)
    return {
        "LLMDet-Large": {d: round(float(by_dom[d]["engine_t_map"]), 4) for d in RF20_DOMAINS},
        "OWLv2-Large": {d: round(float(by_dom[d]["engine_v_map"]), 4) for d in RF20_DOMAINS},
        "PriMP": {d: round(float(by_dom[d]["primp_map"]), 4) for d in RF20_DOMAINS},
    }


def _extract_evalai_icp_leaderboard() -> Dict[str, Dict[str, Any]]:
    p = RF_DIR / "evalai2672_live_leaderboard_snapshot.json"
    blob = _load(p)
    wanted = {
        "lababa": ("lababa (#1)", 2026, "CVPR 2026 RF20-VL Challenge (#1)"),
        "MR_UCAS": ("MR_UCAS (#2)", 2026, "CVPR 2026 RF20-VL Challenge (#2)"),
        "xmu-mac-automl": ("xmu-mac-automl (#3)", 2026, "CVPR 2026 RF20-VL Challenge (#3)"),
        "Tahakom_Team": ("Tahakom_Team (#4)", 2026, "CVPR 2026 RF20-VL Challenge (#4)"),
        "HUST-OROP": ("HUST-OROP (#6)", 2026, "CVPR 2026 RF20-VL Challenge (#6)"),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for r in blob.get("results", []):
        team = str(r.get("submission__participant_team__team_name", ""))
        meth = str(r.get("submission__method_name", ""))
        scores = [float(x) for x in r.get("result", [])]
        if len(scores) != 21:
            continue
        per_dom = {d: round(scores[i + 1], 4) for i, d in enumerate(RF20_DOMAINS)}
        if team in wanted and team not in out:
            lbl, yr, venue = wanted[team]
            out[lbl] = {"year": yr, "venue": venue, "mAP": round(scores[0], 4), "per_domain": per_dom}
        elif team == "Host_44283_Team" and meth == "Gemini3_ggare":
            out["DetPO (Gemini-3)"] = {
                "year": 2026,
                "venue": "CVPR 2026 RF20-VL Official Baseline",
                "mAP": round(scores[0], 4),
                "per_domain": per_dom,
            }
        elif team == "Host_44283_Team" and meth == "Qwen3_30B_ggare":
            out["DetPO (Qwen3-30B)"] = {
                "year": 2026,
                "venue": "CVPR 2026 RF20-VL Official Baseline",
                "mAP": round(scores[0], 4),
                "per_domain": per_dom,
            }
        elif team == "Host_44283_Team" and meth == "Qwen3VL-32B-instructions":
            out["Qwen3-VL-32B (Inst.)"] = {
                "year": 2026,
                "venue": "CVPR 2026 RF20-VL Official Baseline",
                "mAP": round(scores[0], 4),
                "per_domain": per_dom,
            }
    return out


def _get_json(base: Path, arch_sub: str, name: str) -> Any:
    p = base / name
    if p.is_file():
        return _load(p)
    return _load(EXP / "_archive" / arch_sub / name)


def build_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # Load verified source JSONs
    rf_p1 = _extract_rf20_phase1()
    lb_icp = _extract_evalai_icp_leaderboard()
    rf_leg = _get_json(RF_DIR, "rf20vl", "legacy_breakthrough_probe.json")
    rf_sup = _load(RF_DIR / "phase2_controlled_reconciliation.json")
    rf_stats = _load(RF_DIR / "phase2_stats_and_mechanism_diagnostics.json")
    rf_pareto = _load(RF_DIR / "phase2_ujudge_pareto_and_ablation.json")

    rf_pure9 = _load(RF_DIR / "frontier_f3_pure9_vit7b16_k10_s20261215.json")
    rf_f35 = _load(RF_DIR / "frontier_f3_vit7b16_k10_s20261215.json")
    rf_lite_pure = _load(RF_DIR / "frontier_f39c_vitl_vitl16_k10_s20261215.json")
    rf_lite = _load(RF_DIR / "frontier_f39c_vitl_rescued_vitl16_k10_s20261215.json")
    rf_vis = _load(RF_DIR / "frontier_f39c_vit7b16_k10_s20261215.json")
    rf_32b = _load(RF_DIR / "frontier_f4_final_f39c_qwen3_vl_32b_instruct_k10_s20261215.json")
    rf_8b = _load(RF_DIR / "frontier_f4_final_f39c_qwen3_vl_8b_instruct_k10_s20261215.json")

    cd_leg = _load(CD_DIR / "legacy_v2c_vs_primp_k10_s20261215.json")
    cd_lite_pure = _load(CD_DIR / "frontier_f39c_vitl_vitl16_k10_s20261215.json")
    cd_lite = _load(CD_DIR / "frontier_f39c_vitl_rescued_vitl16_k10_s20261215.json")
    cd_vis = _load(CD_DIR / "frontier_f39c_vit7b16_k10_s20261215.json")
    cd_32b = _load(CD_DIR / "frontier_f4_final_f39c_qwen3_vl_32b_instruct_k10_s20261215.json")
    cd_8b = _load(CD_DIR / "frontier_f4_final_f39c_qwen3_vl_8b_instruct_k10_s20261215.json")
    cd_ms = _load(CD_DIR / "phase2_cdfsod_multishot_3seed_stats.json")

    # ------------------------------------------------------------------
    # TABLE 1: RF20-VL 20-Domain Main Comparison (Chronological)
    # ------------------------------------------------------------------
    rf_2bb_pd = {d: round(float(rf_sup["P1_5_strict_2backbone_adaproto_vs_primp"]["rf20vl_per_domain"][d]["adaproto_2bb"]), 4) for d in RF20_DOMAINS}
    rf_leg_pd = {d: round(float(rf_leg["per_domain"]["V2c_Hybrid_Coupled_Obj"][d]), 4) for d in RF20_DOMAINS}
    rf_lite_pd = {d: round(float(rf_lite["per_domain"][d]["mAP"]), 4) for d in RF20_DOMAINS}
    rf_vis_pd = {d: round(float(rf_vis["per_domain"][d]["mAP"]), 4) for d in RF20_DOMAINS}
    rf_32b_pd = {d: round(float(rf_32b["per_domain"][d]["f4_mAP"]), 4) for d in RF20_DOMAINS}
    rf_8b_pd = {d: round(float(rf_8b["per_domain"][d]["f4_mAP"]), 4) for d in RF20_DOMAINS}

    # Strictly uniform K=16 per-domain map (differs only on water-meter: 42.7605 vs 42.8902 for 8B; 39.6824 vs 39.8939 for 32B)
    rf_8b_u16_pd = dict(rf_8b_pd)
    rf_8b_u16_pd["water-meter"] = round(float(rf_sup["P1_3_uniform_max_boxes_16_rf20vl"]["8b_water_meter"]["mAP"]), 4)
    rf_32b_u16_pd = dict(rf_32b_pd)
    rf_32b_u16_pd["water-meter"] = round(float(rf_sup["P1_3_uniform_max_boxes_16_rf20vl"]["32b_water_meter"]["mAP"]), 4)

    assert abs(np.mean(list(rf_8b_u16_pd.values())) - 38.7901) < 0.002
    assert abs(np.mean(list(rf_32b_u16_pd.values())) - 38.6236) < 0.002
    assert abs(np.mean(list(rf_vis_pd.values())) - 36.8803) < 0.002
    assert abs(np.mean(list(rf_lite_pd.values())) - 35.2091) < 0.002

    table1_rows = [
        {"year": 2023, "method": "OWLv2-Large", "venue": "NeurIPS 2023 (CCF-A)", "regime": "Zero-Shot Open-Vocab", "mAP": round(float(np.mean(list(rf_p1["OWLv2-Large"].values()))), 2), "AP50": "", "AP75": "", "notes": "Visual query baseline"},
        {"year": 2025, "method": "LLMDet-Large", "venue": "CVPR 2025 (CCF-A)", "regime": "Zero-Shot Open-Vocab", "mAP": round(float(np.mean(list(rf_p1["LLMDet-Large"].values()))), 2), "AP50": "", "AP75": "", "notes": "Text detector baseline"},
        {"year": 2026, "method": "PriMP", "venue": "Knowledge-Based Systems 2026 (Q1 Top)", "regime": "Training-Free (2-BB)", "mAP": round(float(np.mean(list(rf_p1["PriMP"].values()))), 2), "AP50": "", "AP75": "", "notes": "LLMDet-L + DINOv2-L; ECE=0.1288"},
        {"year": 2026, "method": "Qwen3-VL-32B (Inst.)", "venue": "CVPR 2026 RF20-VL Official Baseline", "regime": "Training-Free (VLM)", "mAP": round(lb_icp["Qwen3-VL-32B (Inst.)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Official EvalAI leaderboard"},
        {"year": 2026, "method": "DetPO (Qwen3-30B)", "venue": "CVPR 2026 RF20-VL Official Baseline", "regime": "Training-Free (Prompt Opt.)", "mAP": round(lb_icp["DetPO (Qwen3-30B)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Iterative text-prompt optimization"},
        {"year": 2026, "method": "HUST-OROP (#6)", "venue": "CVPR 2026 RF20-VL Leaderboard", "regime": "In-Context Prompting", "mAP": round(lb_icp["HUST-OROP (#6)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Official EvalAI leaderboard"},
        {"year": 2026, "method": "DetPO (Gemini-3)", "venue": "CVPR 2026 RF20-VL Official Baseline", "regime": "Training-Free (Prompt Opt.)", "mAP": round(lb_icp["DetPO (Gemini-3)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Official EvalAI leaderboard"},
        {"year": 2026, "method": "Tahakom_Team (#4)", "venue": "CVPR 2026 RF20-VL Leaderboard", "regime": "In-Context Prompting", "mAP": round(lb_icp["Tahakom_Team (#4)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Official EvalAI leaderboard"},
        {"year": 2026, "method": "xmu-mac-automl (#3)", "venue": "CVPR 2026 RF20-VL Leaderboard", "regime": "In-Context Prompting", "mAP": round(lb_icp["xmu-mac-automl (#3)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Official EvalAI leaderboard"},
        {"year": 2026, "method": "MR_UCAS (#2)", "venue": "CVPR 2026 RF20-VL Leaderboard", "regime": "In-Context Prompting", "mAP": round(lb_icp["MR_UCAS (#2)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Official EvalAI leaderboard"},
        {"year": 2026, "method": "lababa (#1)", "venue": "CVPR 2026 RF20-VL Leaderboard", "regime": "In-Context Prompting", "mAP": round(lb_icp["lababa (#1)"]["mAP"], 2), "AP50": "", "AP75": "", "notes": "Prior #1 public SOTA"},
        {"year": 2026, "method": "AdaProto-ICL (2-BB, Ours)", "venue": "Ours (Controlled 2-BB)", "regime": "Training-Free (Same 2-BB as PriMP)", "mAP": round(float(np.mean(list(rf_2bb_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "1.87x PriMP; W/T/L=19/0/1; p=5.72e-6"},
        {"year": 2026, "method": "AdaProto-ICL (Legacy, Ours)", "venue": "Ours (Pre-2024 3-BB)", "regime": "Training-Free (0 VLM)", "mAP": round(float(np.mean(list(rf_leg_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "1.94x PriMP; W/T/L=18/0/2; p=1.34e-5"},
        {"year": 2026, "method": "AdaProto-ICL-Lite (300M, Ours)", "venue": "Ours (Lightweight 1.7 GB)", "regime": "Training-Free (0 VLM, 23x smaller)", "mAP": round(float(rf_lite["mean_mAP"]), 2), "AP50": round(float(rf_lite["mean_AP50"]), 2), "AP75": round(float(rf_lite["mean_AP75"]), 2), "notes": "DINOv3-ViT-L (300M) without 2x2 SAHI"},
        {"year": 2026, "method": "AdaProto-ICL (Vision-Only, Ours)", "venue": "Ours (Pure Vision)", "regime": "Training-Free (0 VLM)", "mAP": round(float(rf_vis["mean_mAP"]), 2), "AP50": round(float(rf_vis["mean_AP50"]), 2), "AP75": round(float(rf_vis["mean_AP75"]), 2), "notes": "Beats #1 lababa (+0.73) with 0 VLM; ECE=0.0392"},
        {"year": 2026, "method": "AdaProto-ICL (32B, Uniform K=16, Ours)", "venue": "Ours (Full + Qwen3-VL-32B)", "regime": "Training-Free (+VS-U-Judge)", "mAP": round(float(np.mean(list(rf_32b_u16_pd.values()))), 2), "AP50": round(float(rf_pareto["by_vlm"]["qwen3_vl_32b"]["pareto_topk"]["16"]["AP50"]), 2), "AP75": round(float(rf_pareto["by_vlm"]["qwen3_vl_32b"]["pareto_topk"]["16"]["AP75"]), 2), "notes": "K<=32: 38.63; excl. water-meter 19-dom p=0.0203"},
        {"year": 2026, "method": "AdaProto-ICL (8B, Uniform K=16, Ours)", "venue": "Ours (Primary Single-GPU 23 GB)", "regime": "Training-Free (+VS-U-Judge)", "mAP": round(float(np.mean(list(rf_8b_u16_pd.values()))), 2), "AP50": round(float(rf_pareto["by_vlm"]["qwen3_vl_8b"]["pareto_topk"]["16"]["AP50"]), 2), "AP75": round(float(rf_pareto["by_vlm"]["qwen3_vl_8b"]["pareto_topk"]["16"]["AP75"]), 2), "notes": "Primary; +2.64 vs #1; K<=32: 38.80; excl. water-meter p=0.00214"},
    ]
    _write_csv(OUT / "table1_rf20vl_main.csv", ["year", "method", "venue", "regime", "mAP", "AP50", "AP75", "notes"], table1_rows)

    rf_pd_rows = []
    for d in RF20_DOMAINS:
        rf_pd_rows.append({
            "domain": d,
            "OWLv2_Large": round(rf_p1["OWLv2-Large"][d], 2),
            "LLMDet_Large": round(rf_p1["LLMDet-Large"][d], 2),
            "PriMP": round(rf_p1["PriMP"][d], 2),
            "DetPO_Gemini3": round(lb_icp["DetPO (Gemini-3)"]["per_domain"][d], 2),
            "xmu_mac_automl_3": round(lb_icp["xmu-mac-automl (#3)"]["per_domain"][d], 2),
            "MR_UCAS_2": round(lb_icp["MR_UCAS (#2)"]["per_domain"][d], 2),
            "lababa_1": round(lb_icp["lababa (#1)"]["per_domain"][d], 2),
            "Ours_2BB": round(rf_2bb_pd[d], 2),
            "Ours_Legacy": round(rf_leg_pd[d], 2),
            "Ours_Lite_300M": round(rf_lite_pd[d], 2),
            "Ours_Vision_Only": round(rf_vis_pd[d], 2),
            "Ours_32B_U16": round(rf_32b_u16_pd[d], 2),
            "Ours_8B_U16": round(rf_8b_u16_pd[d], 2),
            "Ours_8B_K32": round(rf_8b_pd[d], 2),
        })
    _write_csv(OUT / "table1_rf20vl_per_domain.csv", list(rf_pd_rows[0].keys()), rf_pd_rows)

    # ------------------------------------------------------------------
    # TABLE 2: CD-FSOD 6-Domain 10-shot Main Comparison (Chronological)
    # ------------------------------------------------------------------
    cd_doms_leg = cd_leg["domains"]
    cd_2bb_pd = {d: round(float(rf_sup["P1_5_strict_2backbone_adaproto_vs_primp"]["cdfsod_per_domain"][d]["adaproto_2bb"]), 4) for d in CDFSOD_DOMAINS}
    cd_primp_pd = {d: round(float(rf_sup["P1_5_strict_2backbone_adaproto_vs_primp"]["cdfsod_per_domain"][d]["primp"]), 4) for d in CDFSOD_DOMAINS}
    cd_owl_pd = {d: round(float(cd_doms_leg[d]["owlv2_large"]), 4) for d in CDFSOD_DOMAINS}
    cd_gdino_pd = {d: round(float(cd_doms_leg[d]["grounding_dino_base"]), 4) for d in CDFSOD_DOMAINS}
    cd_leg_pd = {d: round(float(cd_doms_leg[d]["adaproto_legacy_v2c"]), 4) for d in CDFSOD_DOMAINS}
    cd_lite_pd = {d: round(float(cd_lite["per_domain"][d]["mAP"]), 4) for d in CDFSOD_DOMAINS}
    cd_vis_pd = {d: round(float(cd_vis["per_domain"][d]["mAP"]), 4) for d in CDFSOD_DOMAINS}
    cd_8b_pd = {d: round(float(cd_8b["per_domain"][d]["f4_mAP"]), 4) for d in CDFSOD_DOMAINS}
    cd_32b_pd = {d: round(float(cd_32b["per_domain"][d]["f4_mAP"]), 4) for d in CDFSOD_DOMAINS}

    assert abs(np.mean(list(cd_2bb_pd.values())) - 35.647) < 0.01
    assert abs(np.mean(list(cd_lite_pd.values())) - 43.5531) < 0.005
    assert abs(np.mean(list(cd_vis_pd.values())) - 43.9374) < 0.005
    assert abs(np.mean(list(cd_8b_pd.values())) - 44.0261) < 0.005
    assert abs(np.mean(list(cd_32b_pd.values())) - 44.1168) < 0.005

    table2_rows = [
        {"year": 2023, "method": "OWLv2-Large", "venue": "NeurIPS 2023 (CCF-A)", "regime": "Zero-Shot Open-Vocab", "mAP": round(float(np.mean(list(cd_owl_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "Visual query baseline"},
        {"year": 2024, "method": "GroundingDINO-Base", "venue": "ECCV 2024 (Vision Top)", "regime": "Zero-Shot Open-Vocab", "mAP": round(float(np.mean(list(cd_gdino_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "Text detector baseline"},
        {"year": 2024, "method": "CD-ViTO", "venue": "ECCV 2024 (Vision Top)", "regime": "Gradient Fine-Tuned (ViT-L/14)", "mAP": round(float(np.mean(list(CD_VITO_10SHOT.values()))), 2), "AP50": "", "AP75": "", "notes": "Published Table 1 avg 29.6 (exact 6-dom mean 29.62)"},
        {"year": 2026, "method": "PriMP", "venue": "Knowledge-Based Systems 2026 (Q1 Top)", "regime": "Training-Free (2-BB)", "mAP": round(float(np.mean(list(cd_primp_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "GroundingDINO-B + DINOv2-L; ECE=0.1749"},
        {"year": 2026, "method": "AdaProto-ICL (2-BB, Ours)", "venue": "Ours (Controlled 2-BB)", "regime": "Training-Free (Same 2-BB as PriMP)", "mAP": round(float(np.mean(list(cd_2bb_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "2.53x PriMP; +6.03 vs fine-tuned CD-ViTO; 6/0/0"},
        {"year": 2026, "method": "AdaProto-ICL (Legacy, Ours)", "venue": "Ours (Pre-2024 3-BB)", "regime": "Training-Free (0 VLM)", "mAP": round(float(np.mean(list(cd_leg_pd.values()))), 2), "AP50": "", "AP75": "", "notes": "2.32x PriMP; 6/0/0; p=0.03125"},
        {"year": 2026, "method": "AdaProto-ICL-Lite (300M, Ours)", "venue": "Ours (Lightweight 1.7 GB)", "regime": "Training-Free (0 VLM, 23x smaller)", "mAP": round(float(cd_lite["mean_mAP"]), 2), "AP50": round(float(cd_lite["mean_AP50"]), 2), "AP75": round(float(cd_lite["mean_AP75"]), 2), "notes": "Statistically indistinguishable from 7B (p=0.219)"},
        {"year": 2026, "method": "AdaProto-ICL (Vision-Only, Ours)", "venue": "Ours (Pure Vision)", "regime": "Training-Free (0 VLM)", "mAP": round(float(cd_vis["mean_mAP"]), 2), "AP50": round(float(cd_vis["mean_AP50"]), 2), "AP75": round(float(cd_vis["mean_AP75"]), 2), "notes": "+14.32 vs CD-ViTO; 6/0/0; ECE=0.0391"},
        {"year": 2026, "method": "AdaProto-ICL (8B, Ours)", "venue": "Ours (Primary Single-GPU 23 GB)", "regime": "Training-Free (+VS-U-Judge)", "mAP": round(float(cd_8b["mean_f4_mAP"]), 2), "AP50": round(float(cd_8b["mean_f4_AP50"]), 2), "AP75": round(float(cd_8b["mean_f4_AP75"]), 2), "notes": "+14.41 vs CD-ViTO; vs 32B p=0.250; prunes 26.5% imgs"},
        {"year": 2026, "method": "AdaProto-ICL (32B, Ours)", "venue": "Ours (Full + Qwen3-VL-32B)", "regime": "Training-Free (+VS-U-Judge)", "mAP": round(float(cd_32b["mean_f4_mAP"]), 2), "AP50": round(float(cd_32b["mean_f4_AP50"]), 2), "AP75": round(float(cd_32b["mean_f4_AP75"]), 2), "notes": "3.13x PriMP; +14.50 vs CD-ViTO; 0 negative transfer"},
    ]
    _write_csv(OUT / "table2_cdfsod_main.csv", ["year", "method", "venue", "regime", "mAP", "AP50", "AP75", "notes"], table2_rows)

    cd_pd_rows = []
    for d in CDFSOD_DOMAINS:
        cd_pd_rows.append({
            "domain": d,
            "OWLv2_Large": round(cd_owl_pd[d], 2),
            "GroundingDINO_Base": round(cd_gdino_pd[d], 2),
            "CD_ViTO_FT": CD_VITO_10SHOT[d],
            "PriMP": round(cd_primp_pd[d], 2),
            "Ours_2BB": round(cd_2bb_pd[d], 2),
            "Ours_Legacy": round(cd_leg_pd[d], 2),
            "Ours_Lite_300M": round(cd_lite_pd[d], 2),
            "Ours_Vision_Only": round(cd_vis_pd[d], 2),
            "Ours_8B": round(cd_8b_pd[d], 2),
            "Ours_32B": round(cd_32b_pd[d], 2),
        })
    _write_csv(OUT / "table2_cdfsod_per_domain.csv", list(cd_pd_rows[0].keys()), cd_pd_rows)

    # ------------------------------------------------------------------
    # TABLE 3: CD-FSOD 54-Episode Multi-Shot 3-Seed Evaluation (ddof=1)
    # ------------------------------------------------------------------
    cd_vito_shot = {"1-shot": 17.8, "5-shot": 26.2, "10-shot": 29.6}
    t3_rows = []
    t3_pd_rows = []
    for shot_lbl in ("1-shot", "5-shot", "10-shot"):
        s = cd_ms["shot_summary"][shot_lbl]
        t3_rows.append({
            "shot": shot_lbl,
            "CD_ViTO_FT": cd_vito_shot[shot_lbl],
            "Ours_2BB_mean": s["legacy_2bb_6dom_mean"],
            "Ours_2BB_std": s["legacy_2bb_6dom_std"],
            "Ours_Legacy_mean": s["legacy_v2c_6dom_mean"],
            "Ours_Legacy_std": s["legacy_v2c_6dom_std"],
            "Ours_PromptFree_Proposals_mean": s["frontier_noprompt_6dom_mean"],
            "Ours_PromptFree_Proposals_std": s["frontier_noprompt_6dom_std"],
            "Ours_Vision_w_PU_mean": s["frontier_f39c_6dom_mean"],
            "Ours_Vision_w_PU_std": s["frontier_f39c_6dom_std"],
            "Ours_Vision_wo_PU_mean": s["frontier_nopu_6dom_mean"],
            "Ours_Vision_wo_PU_std": s["frontier_nopu_6dom_std"],
            "PU_net_gain": round(s["frontier_f39c_6dom_mean"] - s["frontier_nopu_6dom_mean"], 2),
        })
        for d in CDFSOD_DOMAINS:
            dv = s["per_domain"][d]
            t3_pd_rows.append({
                "shot": shot_lbl,
                "domain": d,
                "Ours_2BB_mean": dv["legacy_2bb_mean"],
                "Ours_2BB_std": dv["legacy_2bb_std"],
                "Ours_Legacy_mean": dv["legacy_v2c_mean"],
                "Ours_Legacy_std": dv["legacy_v2c_std"],
                "Ours_PromptFree_Proposals_mean": dv["frontier_noprompt_mean"],
                "Ours_PromptFree_Proposals_std": dv["frontier_noprompt_std"],
                "Ours_Vision_w_PU_mean": dv["frontier_f39c_mean"],
                "Ours_Vision_w_PU_std": dv["frontier_f39c_std"],
                "Ours_Vision_wo_PU_mean": dv["frontier_nopu_mean"],
                "Ours_Vision_wo_PU_std": dv["frontier_nopu_std"],
                "PU_net_gain": round(dv["frontier_f39c_mean"] - dv["frontier_nopu_mean"], 2),
            })
    _write_csv(OUT / "table3_cdfsod_multishot_3seed.csv", list(t3_rows[0].keys()), t3_rows)
    _write_csv(OUT / "table3_cdfsod_multishot_per_domain.csv", list(t3_pd_rows[0].keys()), t3_pd_rows)

    # ------------------------------------------------------------------
    # TABLE 4: RF20-VL Pure-Vision Component Ablation (Clean Academic Names)
    # ------------------------------------------------------------------
    sig_rf = rf_stats["rf20vl_significance"]
    abl_specs = [
        ("Base 9-Stream (No Rescue, No S-BMA)", rf_pure9, "F39c_Full_0VLM_vs_F3_Pure9"),
        ("+Dense-Proto & Crop-Zoom (No Snap, No S-BMA)", rf_f35, "F39c_Full_0VLM_vs_F35_Base"),
        ("w/o S-BMA (No Box Margin Alignment)", _load(RF_DIR / "frontier_abl_bma_none_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_No_SBMA"),
        ("w/o PU-LOO-Gate (Uniform Stream Fusion)", _load(RF_DIR / "frontier_abl_uniform_fusion_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_Uniform_Fusion"),
        ("w/o Foreground Mask Purification", _load(RF_DIR / "frontier_abl_no_mask_purify_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_No_Mask_Purify"),
        ("Post-Fusion S-BMA Only", _load(RF_DIR / "frontier_abl_bma_post_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_Post_BMA"),
        ("w/o Dual-LDA (Cosine Prototype Only)", _load(RF_DIR / "frontier_abl_no_dual_lda_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_No_Dual_LDA"),
        ("Full AdaProto-ICL (Vision-Only)", rf_vis, None),
        ("w/o PU Mask (LOO-Gate Only Disabled)", _load(RF_DIR / "frontier_abl_no_pu_loo_only_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_No_PU_LOO_Only"),
        ("w/o PU Mask (All PU Filtering Disabled)", _load(RF_DIR / "frontier_abl_no_pu_all_vit7b16_k10_s20261215.json"), "F39c_Full_0VLM_vs_F39c_No_PU_All"),
    ]
    full_m = float(rf_vis["mean_mAP"])
    t4_rows = []
    for name, blob, skey in abl_specs:
        m = float(blob["mean_mAP"])
        a50 = float(blob["mean_AP50"])
        a75 = float(blob["mean_AP75"])
        pd_ratios = [
            float(blob["per_domain"][d]["AP75"]) / max(float(blob["per_domain"][d]["AP50"]), 1e-6)
            for d in RF20_DOMAINS
            if float(blob["per_domain"][d]["AP50"]) > 1.0
        ]
        mean_dom_ratio = float(np.mean(pd_ratios)) if pd_ratios else (a75 / max(a50, 1e-6))
        delta = round(m - full_m, 2)
        if skey and skey in sig_rf:
            st = sig_rf[skey]
            wtl = "/".join(str(x) for x in st["wins_ties_losses"])
            pval = st["wilcoxon_p_two_sided"]
        else:
            wtl = "—"
            pval = ""
        t4_rows.append({
            "variant": name,
            "mAP": round(m, 2),
            "AP50": round(a50, 2),
            "AP75": round(a75, 2),
            "mean_domain_AP75_over_AP50": round(mean_dom_ratio, 4),
            "delta_mAP_vs_full_vision": delta,
            "full_vs_variant_WTL": wtl,
            "wilcoxon_p": pval,
        })
    _write_csv(OUT / "table4_component_ablation.csv", list(t4_rows[0].keys()), t4_rows)

    # ------------------------------------------------------------------
    # TABLE 5: Cross-Scale (Encoder & VLM) + U-Judge Budget Pareto
    # ------------------------------------------------------------------
    t5_pareto = []
    for vlm_key, vlm_lbl in (("qwen3_vl_8b", "Qwen3-VL-8B (Single-GPU 23 GB)"), ("qwen3_vl_32b", "Qwen3-VL-32B (2x A100)")):
        pk = rf_pareto["by_vlm"][vlm_key]["pareto_topk"]
        for k_str in ("0", "1", "2", "4", "8", "12", "16", "32"):
            r = pk[k_str]
            t5_pareto.append({
                "vlm_model": vlm_lbl,
                "max_boxes_per_img": int(k_str),
                "total_vlm_crops": int(r["total_active_crops"]),
                "mAP": round(float(r["mAP"]), 2),
                "AP50": round(float(r["AP50"]), 2),
                "AP75": round(float(r["AP75"]), 2),
            })
    _write_csv(OUT / "table5_ujudge_pareto.csv", list(t5_pareto[0].keys()), t5_pareto)

    t5_scaling = [
        {"axis": "Encoder", "variant": "DINOv3-ViT-L (300M, Pure 9-Stream, 1.7 GB)", "rf20vl_mAP": round(float(rf_lite_pure["mean_mAP"]), 2), "cdfsod_mAP": round(float(cd_lite_pure["mean_mAP"]), 2), "notes": "23x smaller encoder, 0 VLM"},
        {"axis": "Encoder", "variant": "DINOv3-ViT-L (300M, +Own Rescue, No SAHI, 1.7 GB)", "rf20vl_mAP": round(float(rf_lite["mean_mAP"]), 2), "cdfsod_mAP": round(float(cd_lite["mean_mAP"]), 2), "notes": "CD-FSOD vs 7B p=0.219; beats 7B on ArTaxOr & NEU-DET"},
        {"axis": "Encoder", "variant": "DINOv3-ViT-7B (7B, Full Vision-Only)", "rf20vl_mAP": round(float(rf_vis["mean_mAP"]), 2), "cdfsod_mAP": round(float(cd_vis["mean_mAP"]), 2), "notes": "Full pure-vision backbone, 0 VLM"},
        {"axis": "VLM Judge", "variant": "Vision-Only (0 VLM)", "rf20vl_mAP": round(float(rf_vis["mean_mAP"]), 2), "cdfsod_mAP": round(float(cd_vis["mean_mAP"]), 2), "notes": "0 VLM crops"},
        {"axis": "VLM Judge", "variant": "Qwen3-VL-8B (Uniform K=16, Single-GPU 23 GB)", "rf20vl_mAP": round(float(np.mean(list(rf_8b_u16_pd.values()))), 2), "cdfsod_mAP": round(float(cd_8b["mean_f4_mAP"]), 2), "notes": "4x smaller VLM; RF20-VL excl. water-meter p=0.00214"},
        {"axis": "VLM Judge", "variant": "Qwen3-VL-32B (Uniform K=16, 2x A100)", "rf20vl_mAP": round(float(np.mean(list(rf_32b_u16_pd.values()))), 2), "cdfsod_mAP": round(float(cd_32b["mean_f4_mAP"]), 2), "notes": "RF20-VL vs 8B p=0.404; CD-FSOD vs 8B p=0.250"},
    ]
    _write_csv(OUT / "table5_cross_scale_summary.csv", list(t5_scaling[0].keys()), t5_scaling)

    # ------------------------------------------------------------------
    # TABLE 6: Mechanisms (PU-LOO 26-dom, Calibration ECE, Sensitivity)
    # ------------------------------------------------------------------
    da = rf_stats["diag_A_loo_correlation"]
    loo_rows = []
    for bench_dom, info in sorted(da["per_domain"].items()):
        bench, dom = bench_dom.split(":", 1)
        loo_rows.append({
            "benchmark": bench,
            "domain": dom,
            "n_branches": info["n_branches"],
            "spearman_rho": info["spearman_rho"],
            "pearson_r": info["pearson_r"],
            "best_loo_branch": info["top1_loo_branch"],
            "oracle_solo_branch": info["top1_qry_branch"],
            "oracle_solo_mAP": info["oracle_best_qry_mAP"],
            "fused_mAP": info["fused_mAP"],
            "fused_minus_oracle": info["fused_minus_oracle_solo"],
        })
    _write_csv(OUT / "table6_loo_gate_26domains.csv", list(loo_rows[0].keys()), loo_rows)

    de = rf_stats["diag_E_calibration_ece"]
    pe = rf_sup["P1_8_primp_calibration_ece"]
    cal_rows = []
    for bench, b_lbl in (("rf20vl", "Roboflow-20VL (20 doms)"), ("cdfsod", "CD-FSOD (6 doms)")):
        for m_lbl, obj in (
            ("Uncalibrated Text Detector", de[bench]["uncalibrated_T_raw"]),
            ("Uncalibrated Visual Detector", de[bench]["uncalibrated_S_cls"]),
            ("PriMP (KBS 2026)", pe[bench]),
            ("AdaProto-ICL (Vision-Only, Calibrated)", de[bench]["calibrated_F39c"]),
        ):
            cal_rows.append({
                "benchmark": b_lbl,
                "method": m_lbl,
                "ECE": obj["ece"],
                "Brier": obj["brier"],
                "Precision_at_0.5": obj["prec_at_05"],
                "FP_rate_at_0.5": obj["fp_rate_at_05"],
                "N_det_above_0.5": obj["n_above_05"],
            })
    _write_csv(OUT / "table6_calibration_ece.csv", list(cal_rows[0].keys()), cal_rows)

    sens_rows = []
    for k, v in rf_stats["diag_CD_ujudge_sensitivity_rf20vl"].items():
        sens_rows.append({
            "benchmark": "rf20vl",
            "sweep_group": "core_ujudge_and_vs_guard",
            "config_label": k,
            "mAP": v["mAP"],
            "AP50": v["AP50"],
            "AP75": v["AP75"],
            "extra_info": f"n_skip={v['n_skip']}",
        })
    for k, v in rf_sup["P1_1_override_threshold_sweep_rf20vl_32b"].items():
        sens_rows.append({
            "benchmark": "rf20vl",
            "sweep_group": "override_threshold",
            "config_label": k,
            "mAP": v["mean_mAP"],
            "AP50": "",
            "AP75": "",
            "extra_info": f"n_override={v['n_override']} ({','.join(v['override_domains'])})",
        })
    for k, v in rf_sup["P1_4_cdfsod_tau_vs_sweep_32b"].items():
        sens_rows.append({
            "benchmark": "cdfsod",
            "sweep_group": "cdfsod_vs_guard",
            "config_label": k,
            "mAP": v["mean_mAP"],
            "AP50": "",
            "AP75": "",
            "extra_info": f"pruned={v['skipped_pct']}% ({','.join(v['skipped_domains'])})",
        })
    _write_csv(OUT / "table6_sensitivity_sweeps.csv", list(sens_rows[0].keys()), sens_rows)

    # ------------------------------------------------------------------
    # VISUAL CASES CURATED CSV (Clean Academic Column Names!)
    # ------------------------------------------------------------------
    vc_src = EXP / "visual_cases" / "visual_cases_metadata.csv"
    vc_rows = []
    with vc_src.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            note_clean = (
                row["notes"]
                .replace("F3.9c", "Vision-Only")
                .replace("F4", "Full")
                .replace("V2c", "Legacy")
            )
            vc_rows.append({
                "case_id": row["case_id"],
                "rel_path": row["rel_path"],
                "benchmark": row["benchmark"],
                "domain": row["domain"],
                "image_id": row["image_id"],
                "case_category": row["case_category"],
                "story_tag": row["story_tag"],
                "vlm_model": row["vlm_tag"],
                "ujudge_regime": row["f4_regime"],
                "n_gt": row["n_gt"],
                "f1_raw_text": row["f1_raw_text"],
                "f1_vision_only": row["f1_f39c"],
                "f1_full_model": row["f1_f4"],
                "delta_f1_full_vs_raw": row["delta_f1_f4_vs_raw"],
                "delta_f1_full_vs_vision": row["delta_f1_f4_vs_f39c"],
                "iou_raw_text": row["iou_raw_text"],
                "iou_vision_only": row["iou_f39c"],
                "iou_full_model": row["iou_f4"],
                "notes": note_clean,
            })
    _write_csv(OUT / "visual_cases_curated.csv", list(vc_rows[0].keys()), vc_rows)

    # ------------------------------------------------------------------
    # UNIFIED MASTER PAPER DATA BUNDLE JSON (100% Clean Academic Names!)
    # ------------------------------------------------------------------
    bundle = {
        "nomenclature": {
            "primary_method": "AdaProto-ICL (8B, Uniform K=16)",
            "variants": {
                "AdaProto-ICL (2-BB)": "Controlled 2-backbone tier (identical backbones to PriMP, 0 VLM)",
                "AdaProto-ICL (Legacy)": "Pre-2024 3-backbone tier (+OWLv2 visual query, 0 VLM)",
                "AdaProto-ICL-Lite (300M)": "Lightweight DINOv3-ViT-L (300M, 1.7 GB VRAM) + own Rescue (no 2x2 SAHI, 0 VLM)",
                "AdaProto-ICL (Vision-Only)": "Full 0-gradient closed-form visual system (DINOv3-7B, 0 VLM)",
                "AdaProto-ICL (8B)": "Primary full system with single-GPU Qwen3-VL-8B VS-U-Judge (strictly uniform K=16)",
                "AdaProto-ICL (32B)": "Cross-scale VLM variant with Qwen3-VL-32B VS-U-Judge",
            },
            "modules": {
                "MP-DLDA": "Mask-Purified Dual-LDA Prototype Bank",
                "PU-LOO-Gate": "Positive-Unlabeled Leave-One-Out Domain Gating",
                "S-BMA": "Support-Anchored Box Margin Alignment",
                "Support-Triggered Rescue": "Dense-Proto 896px + Crop-Zoom 224px (ViT-L) + Proto-Snap + 2x2 SAHI",
                "VS-U-Judge": "Vision-Saturation Guarded 4-Regime Uncertainty VLM Judge",
            },
        },
        "evalai_submission_record": {
            "challenge_id": 2672,
            "track": "In-Context Prompting Track",
            "team_name": "AdaProto-ICL",
            "submission_id": 592776,
            "submitted_at_cst": "2026-12-27 11:15:25 CST",
            "file": "submission_package/evalai2672_adaproto_icl_8b_uniform16.zip",
            "verified_local_pycocotools_mAP": 38.7901,
        },
        "table1_rf20vl_main": table1_rows,
        "table2_cdfsod_main": table2_rows,
        "table3_cdfsod_multishot_3seed": t3_rows,
        "table4_component_ablation": t4_rows,
        "table5_cross_scale_summary": t5_scaling,
        "table5_ujudge_pareto": t5_pareto,
        "mechanism_summaries": {
            "pu_loo_gate_26domains": {
                "n_domains": da["n_domains"],
                "n_branch_domain_pairs": da["n_branch_domain_pairs"],
                "global_spearman_rho": da["global_spearman_rho"],
                "global_spearman_p": da["global_spearman_p"],
                "mean_within_domain_spearman_rho": da["mean_within_domain_spearman_rho"],
                "top3_contains_oracle_rate": da["top3_contains_oracle_rate"],
                "n_fused_beats_oracle_solo": da["n_fused_beats_oracle_solo"],
                "mean_fused_minus_oracle_solo": da["mean_fused_minus_oracle_solo"],
            },
            "sbma_cliff_closure": rf_stats["diag_B_sbma_cliff_closure"]["summary"],
            "calibration_ece": cal_rows,
            "rf20vl_excl_water_meter_19dom": rf_sup["P1_1_rf20vl_f4_excluding_water_meter_19dom"],
            "strict_2bb_vs_primp": {
                "rf20vl": rf_sup["P1_5_strict_2backbone_adaproto_vs_primp"]["rf20vl_20dom"],
                "cdfsod": rf_sup["P1_5_strict_2backbone_adaproto_vs_primp"]["cdfsod_6dom"],
            },
        },
        "key_statistical_tests": {
            "rf20vl": {
                "Legacy_vs_PriMP": sig_rf["Legacy_V2c_vs_PriMP_KBS26"],
                "VisionOnly_vs_Base9": sig_rf["F39c_Full_0VLM_vs_F3_Pure9"],
                "VisionOnly_vs_NoSBMA": sig_rf["F39c_Full_0VLM_vs_F39c_No_SBMA"],
                "VisionOnly_vs_NoMaskPurify": sig_rf["F39c_Full_0VLM_vs_F39c_No_Mask_Purify"],
                "VisionOnly_vs_PostSBMA": sig_rf["F39c_Full_0VLM_vs_F39c_Post_BMA"],
                "VisionOnly_vs_Lite300M": sig_rf["F39c_Full_0VLM_vs_Frontier_Lite_300M_Rescued"],
                "Full8B_vs_VisionOnly": sig_rf["F4_Final_8B_VSGuard_vs_F39c_Full_0VLM"],
                "Full32B_vs_VisionOnly": sig_rf["F4_Final_32B_VSGuard_vs_F39c_Full_0VLM"],
                "Full32B_vs_Full8B": sig_rf["F4_Final_32B_VSGuard_vs_F4_Final_8B_VSGuard"],
            },
            "cdfsod": {
                "Legacy_vs_PriMP": rf_stats["cdfsod_significance"]["Legacy_V2c_vs_PriMP_KBS26"],
                "VisionOnly_vs_Lite300M": rf_stats["cdfsod_significance"]["F39c_Full_0VLM_vs_Frontier_Lite_300M_Rescued"],
                "VisionOnly_vs_CDViTO": rf_stats["cdfsod_significance"]["F39c_Full_0VLM_vs_CD_ViTO_ECCV24_FT"],
                "Full8B_vs_CDViTO": rf_stats["cdfsod_significance"]["F4_Final_8B_VSGuard_vs_CD_ViTO_ECCV24_FT"],
                "Full32B_vs_CDViTO": rf_stats["cdfsod_significance"]["F4_Final_32B_VSGuard_vs_CD_ViTO_ECCV24_FT"],
                "Full32B_vs_Full8B": rf_stats["cdfsod_significance"]["F4_Final_32B_VSGuard_vs_F4_Final_8B_VSGuard"],
            },
        },
    }
    _write_json(OUT / "paper_data_bundle.json", bundle)

    # ------------------------------------------------------------------
    # STRICT ANTI-CODENAME LINTER ACROSS ALL FILES IN `experiments/paper_data/`
    # ------------------------------------------------------------------
    violations = []
    for fp in sorted(OUT.glob("*")):
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8")
        for pat in FORBIDDEN_PATTERNS:
            matches = re.findall(pat, txt)
            if matches:
                violations.append((fp.name, pat, matches[:5]))
    if violations:
        raise RuntimeError(f"FORBIDDEN INTERNAL CODENAMES FOUND IN paper_data/: {violations}")

    print(f"SUCCESS: Built {len(list(OUT.glob('*')))} clean publication artifacts in {OUT} (0 forbidden internal codenames!)")


if __name__ == "__main__":
    build_all()

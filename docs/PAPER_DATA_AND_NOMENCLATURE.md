# AdaProto-ICL: Publication Data Catalog & Academic Nomenclature

> **Single Source of Truth**: All tables, numerical results, statistical tests, and quantitative figure plots in the AdaProto-ICL manuscript are reproduced exclusively from [`experiments/paper_data/`](../experiments/paper_data/) via:
> ```bash
> python3 scripts/build_paper_data.py
> ```

---

## 1. Canonical Method & Module Nomenclature

### 1.1 Method Variants

| Official Paper Name | Exact Technical Definition | Benchmark Role |
| :--- | :--- | :--- |
| **`AdaProto-ICL (2-BB)`** | Controlled 2-backbone model (`LLMDet-L + DINOv2-L` on RF20-VL; `GroundingDINO-B + DINOv2-L` on CD-FSOD), strictly 0-gradient, 0 VLM | 100% backbone-matched fair comparison vs. `PriMP` |
| **`AdaProto-ICL (Legacy)`** | Pre-2024 3-backbone tier (`Text Detector + OWLv2-L + DINOv2-L`), strictly 0-gradient, 0 VLM | Same-generation multi-engine comparison |
| **`AdaProto-ICL-Lite (300M)`** | Lightweight pure-vision encoder (`DINOv3-ViT-L`, 300M params, 1.7 GB VRAM) + support-triggered Dense-Proto / Crop-Zoom / Proto-Snap (without `2×2` SAHI), 0 VLM | Cross-scale encoder ablation (`23×` smaller encoder) |
| **`AdaProto-ICL (Vision-Only)`** | Full 0-gradient closed-form visual system (`DINOv3-ViT-7B`, `MP-DLDA + PU-LOO-Gate + S-BMA + Support-Triggered Rescue`), 0 VLM | Pure-vision benchmark (exceeds prior `#1` with 0 VLM) |
| **`AdaProto-ICL (8B)`** *(Primary)* | Full system with single-GPU `Qwen3-VL-8B` (23 GB VRAM) `VS-U-Judge`, strictly uniform budget `K = 16` boxes/image across all 20 RF20-VL domains | Primary full system (`38.79` RF20-VL / `44.03` CD-FSOD) |
| **`AdaProto-ICL (32B)`** | Cross-scale VLM variant with `Qwen3-VL-32B` `VS-U-Judge` (`K = 16` uniform: `38.62` RF20-VL / `44.12` CD-FSOD) | Cross-scale VLM invariance study (`4×` larger VLM) |

### 1.2 Core Modules

| Module Name | Acronym | Concise Description |
| :--- | :---: | :--- |
| Mask-Purified Dual-LDA Prototype Bank | **`MP-DLDA`** | Foreground-mask purified class prototypes + Ledoit–Wolf shrunk discriminative background whitening |
| Positive-Unlabeled Leave-One-Out Gating | **`PU-LOO-Gate`** | Support-only LOO reliability scoring with PU masking & 0-gradient monotonic PAV probability calibration |
| Support-Anchored Box Margin Alignment | **`S-BMA`** | Out-of-fold support-calibrated per-branch box margin refinement closing the `AP50 -> AP75` cliff |
| Support-Triggered Multi-Scale & Geometric Rescue | **`Rescue`** | Dense-Proto `896px` + Crop-Zoom `224px` + Proto-Snap + `2×2` SAHI triggered strictly from support statistics |
| Vision-Saturation Guarded Uncertainty Judge | **`VS-U-Judge`** | Support-audited 4-regime (`OVERRIDE` / `CALIB_CLS` / `CALIB_EX` / `SKIP`) VLM log-odds calibrator gated by `max_loo_ap >= tau_vs` |

---

## 2. Publication Data Artifacts (`experiments/paper_data/`)

| Artifact File | Target | Contents |
| :--- | :--- | :--- |
| `paper_data_bundle.json` | Unified programmatic source | All tables, paired Wilcoxon tests, calibration metrics, EvalAI record |
| `table1_rf20vl_main.csv` | Table 1 (RF20-VL Main) | 17 chronological rows (external baselines, EvalAI Top-6, our 6 tiers) |
| `table1_rf20vl_per_domain.csv` | Per-Domain RF20-VL Matrix | Exact 20-domain matrix across baselines, leaderboard, and our 6 tiers |
| `table2_cdfsod_main.csv` | Table 2 (CD-FSOD Main) | 10 chronological rows (`OWLv2`, `GroundingDINO`, `CD-ViTO`, `PriMP`, our 6 tiers) |
| `table2_cdfsod_per_domain.csv` | Per-Domain CD-FSOD Matrix | Exact 6-domain matrix (`ArTaxOr`, `Clipart1k`, `DIOR`, `DeepFish`, `NEU-DET`, `UODD`) |
| `table3_cdfsod_multishot_3seed.csv` | Table 3 (54-Episode 3-Seed) | `1/5/10-shot × 3-seed` Mean ± Std (`ddof=1`) across 5 zero-leakage tracks |
| `table3_cdfsod_multishot_per_domain.csv` | Per-Domain 3-Seed Breakdown | Per-domain `1/5/10-shot` Mean ± Std + PU net gain (`UODD +1.58`, `DIOR +0.71`) |
| `table4_component_ablation.csv` | Table 4 (Ablations) | 10 controlled pure-vision ablations on RF20-VL (`AP50`, `AP75`, `AP75/AP50`, `W/T/L`, Wilcoxon `p`) |
| `table5_cross_scale_summary.csv` | Table 5 (Cross-Scale) | Encoder (`300M` vs `7B`) & VLM (`0` vs `8B` vs `32B`) scaling across both benchmarks |
| `table5_ujudge_pareto.csv` | Pareto Frontier | `8B` & `32B` query-budget Pareto (`K in {0,1,2,4,8,12,16,32}` crops/image) |
| `table6_loo_gate_26domains.csv` | PU-LOO-Gate Law | 26-domain support LOO vs. unseen query solo mAP & fused-minus-oracle gain (`22/26` wins) |
| `table6_calibration_ece.csv` | Calibration Diagnostics | `ECE`, `Brier`, `Prec@0.5`, `FP@0.5` (`Raw Text`, `Uncalibrated Visual`, `PriMP`, `AdaProto-ICL`) |
| `table6_sensitivity_sweeps.csv` | Sensitivity Sweeps | 26 RF20-VL hyperparameter configs + CD-FSOD `tau_vs` pruning curve (`26.5%` pruned) |
| `visual_cases_curated.csv` | Qualitative Case Index | 78 curated qualitative case records across 13 domains |

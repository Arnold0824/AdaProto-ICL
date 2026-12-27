# AdaProto-ICL

**AdaProto-ICL: Zero-Gradient Support-Audited Calibration and Vision-Saturation Gating for Cross-Domain Few-Shot Object Detection**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](requirements.txt)
[![Training-Free](https://img.shields.io/badge/Gradients-Strictly%200--Grad-005446.svg)](#method-architecture)
[![Weights & Caches](https://img.shields.io/badge/Weights%20%26%20Caches-Release%20Upon%20Acceptance-lightgrey.svg)](#pretrained-weights--release-artifacts)

*Runlin Li\*, Mingxu Yin, Rui Liu, Qin Peng, Qiang Wen, Xiaofang Wang*  
School of Intelligent Technology, Geely University of China, Chengdu, China  
(\* Corresponding author: `lirunlin@guc.edu.cn`)

<p align="center">
  <img src="assets/fig1_teaser.png" alt="AdaProto-ICL Overview and Headline Results" width="100%" />
</p>

> **Overview:** Open-vocabulary and multimodal detectors degrade sharply under extreme domain shifts (medical radiography, satellite imagery, industrial defect inspection, underwater scenes, and fine-grained OCR), where uncalibrated text proposals trigger severe overconfident false positives (`FP@0.5` up to `52.5%–75.9%`). **AdaProto-ICL** is a **strictly training-free (`@torch.no_grad()`, zero gradient updates)** visual–textual in-context object detection framework that calibrates, aligns, and fuses complementary proposal streams exclusively from the $K$-shot support set—surpassing prior public SOTA on **Roboflow-20VL** (`38.79` vs. `#1 36.15` mAP) and beating gradient fine-tuned **CD-ViTO** on **CD-FSOD** (`44.03` / `44.12` vs. `29.62` mAP) on a single `23 GB` GPU.

> **Pretrained Weights & Release Artifacts Policy**
> This repository releases the full source code, YAML configurations, dataset integrity validators, 0-GPU unit tests, sealed evaluation summaries (`experiments/paper_data/`), and figure reproduction scripts. **AdaProto-ICL trains zero custom model weights** (all foundation backbones remain strictly frozen). **Model checkpoints, precomputed feature caches, and packaged submission bundles are intentionally withheld from this repository during peer review and will be publicly released upon paper acceptance.**

---

## Method Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" alt="AdaProto-ICL Architecture" width="100%" />
</p>

All adaptation parameters are fitted **once in closed form strictly on the $K$-shot support set** behind a zero-leakage firewall (zero test-image statistics, zero gradient updates):

1. **`MP-DLDA` — Mask-Purified Dual-LDA Prototype Bank (`src/prototypes/db_proto.py`)**  
   Builds foreground-mask-purified multi-sub-prototypes per class (`DINOv2-L` / `DINOv3-ViT-L` / `DINOv3-ViT-7B`) paired with mined hard-negative background crops and Ledoit–Wolf shrunk within-class discriminative whitening.
2. **`PU-LOO-Gate` — Positive-Unlabeled Leave-One-Out Domain Gating (`src/routing/loo_gate.py`)**  
   Evaluates every visual/textual proposal branch via internal support leave-one-out (`LOO`) reliability with positive-unlabeled (`PU`) masking and 0-gradient monotonic PAV probability calibration, replacing failure-prone OOD entropy gates with calibrated reliability-weighted box fusion (`R-WBF`).
3. **`S-BMA` — Support-Anchored Box Margin Alignment (`scripts/run_frontier_breakthrough.py`)**  
   Fits out-of-fold per-branch box margin refinements strictly on support detections to close the `AP50 → AP75` localization cliff (`AP75 +2.14`, $p = 6.10 \times 10^{-4}$).
4. **Support-Triggered Multi-Scale & Geometric `Rescue` (`scripts/run_stage_f35_rescue.py`, `run_stage_sahi_multiscale.py`, `run_stage_f39_proto_snap.py`)**  
   Activates Dense-Proto `896px`, Crop-Zoom `224px`, Proto-Snap geometric boundary snapping, and `2×2` tiled SAHI strictly from support area and LOO recall triggers.
5. **`VS-U-Judge` — Vision-Saturation Guarded 4-Regime Uncertainty VLM Judge (`src/judge/u_judge.py`, `scripts/eval_frontier_f4_final.py`)**  
   Audits the frozen VLM (`Qwen3-VL-8B` or `32B`) on support crops first, bypasses visually saturated domains automatically (`max_loo_ap >= tau_vs`, pruning `26.5%` of CD-FSOD query images at zero accuracy loss), and applies closed-set first-token log-odds calibration (`OVERRIDE` / `CALIB_CLS` / `CALIB_EX` / `SKIP`) under a strictly uniform query budget (`K = 16` boxes/image).

---

## Key Benchmark Highlights

All tables below are reproduced directly from [`experiments/paper_data/`](experiments/paper_data/) via `python3 scripts/build_paper_data.py` (see [`docs/PAPER_DATA_AND_NOMENCLATURE.md`](docs/PAPER_DATA_AND_NOMENCLATURE.md) for the complete catalog).

### 1. Roboflow-20VL (20 Domains, 10-Shot, EvalAI `#2672` In-Context Prompting Protocol)

| Year | Method | Venue / Source | Regime | mAP | AP50 | AP75 | Notes |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 2023 | OWLv2-Large | NeurIPS 2023 | Zero-Shot Open-Vocab | 10.87 | — | — | Visual query baseline |
| 2025 | LLMDet-Large | CVPR 2025 | Zero-Shot Open-Vocab | 12.70 | — | — | Text detector baseline |
| 2026 | PriMP | *Knowledge-Based Systems* 2026 | Training-Free (2-BB) | 12.78 | — | — | `LLMDet-L + DINOv2-L`; `ECE=0.1288` |
| 2026 | Qwen3-VL-32B (Inst.) | CVPR 2026 RF20-VL Baseline | Training-Free (VLM) | 13.88 | — | — | Official EvalAI leaderboard |
| 2026 | DetPO (Qwen3-30B) | CVPR 2026 RF20-VL Baseline | Training-Free (Prompt Opt.) | 21.64 | — | — | Iterative prompt optimization |
| 2026 | HUST-OROP (`#6`) | CVPR 2026 RF20-VL Leaderboard | In-Context Prompting | 23.11 | — | — | Official EvalAI leaderboard |
| 2026 | DetPO (Gemini-3) | CVPR 2026 RF20-VL Baseline | Training-Free (Prompt Opt.) | 26.25 | — | — | Iterative prompt optimization |
| 2026 | Tahakom_Team (`#4`) | CVPR 2026 RF20-VL Leaderboard | In-Context Prompting | 29.79 | — | — | Official EvalAI leaderboard |
| 2026 | xmu-mac-automl (`#3`) | CVPR 2026 RF20-VL Leaderboard | In-Context Prompting | 30.51 | — | — | Official EvalAI leaderboard |
| 2026 | MR_UCAS (`#2`) | CVPR 2026 RF20-VL Leaderboard | In-Context Prompting | 35.67 | — | — | Official EvalAI leaderboard |
| 2026 | lababa (`#1`) | CVPR 2026 RF20-VL Leaderboard | In-Context Prompting | 36.15 | — | — | Prior `#1` public SOTA |
| 2026 | **AdaProto-ICL (2-BB, Ours)** | Controlled 2-Backbone | Training-Free (Same 2-BB as PriMP) | 23.88 | — | — | `1.87× PriMP`; `19/0/1`, $p=5.72\times10^{-6}$ |
| 2026 | **AdaProto-ICL (Legacy, Ours)** | Pre-2024 3-Backbone | Training-Free (0 VLM) | 24.81 | — | — | `1.94× PriMP`; `18/0/2`, $p=1.34\times10^{-5}$ |
| 2026 | **AdaProto-ICL-Lite (300M, Ours)** | Lightweight (`1.7 GB` VRAM) | Training-Free (0 VLM, `23×` smaller) | 35.21 | 57.99 | 35.48 | `DINOv3-ViT-L` (no `2×2` SAHI) |
| 2026 | **AdaProto-ICL (Vision-Only, Ours)** | Pure Vision (`DINOv3-7B`) | Training-Free (0 VLM) | 36.88 | 60.65 | 37.26 | Beats `#1` (`+0.73`) with 0 VLM; `ECE=0.0392` |
| 2026 | **AdaProto-ICL (32B, Ours)** | Cross-Scale (`Qwen3-VL-32B`) | Training-Free (`+VS-U-Judge`, `K=16`) | 38.62 | 63.89 | 39.10 | `K≤32: 38.63`; vs. 8B $p=0.404$ |
| 2026 | **★ AdaProto-ICL (8B, Ours)** | **Primary (Single-GPU `23 GB`)** | **Training-Free (`+VS-U-Judge`, `K=16`)** | **38.79** | **64.14** | **39.25** | **`+2.64` vs. `#1`** (`K≤32: 38.80`) |

### 2. CD-FSOD (6 Cross-Domain Benchmarks, 10-Shot)

| Year | Method | Venue | Regime | mAP | AP50 | AP75 | Notes |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 2023 | OWLv2-Large | NeurIPS 2023 | Zero-Shot Open-Vocab | 13.23 | — | — | Visual query baseline |
| 2024 | GroundingDINO-Base | ECCV 2024 | Zero-Shot Open-Vocab | 13.89 | — | — | Text detector baseline |
| 2024 | CD-ViTO | ECCV 2024 | Gradient Fine-Tuned (`ViT-L/14`) | 29.62 | — | — | Published 6-domain mean (`29.6`) |
| 2026 | PriMP | *Knowledge-Based Systems* 2026 | Training-Free (2-BB) | 14.09 | — | — | `GDINO-B + DINOv2-L`; `ECE=0.1749` |
| 2026 | **AdaProto-ICL (2-BB, Ours)** | Controlled 2-Backbone | Training-Free (Same 2-BB as PriMP) | 35.65 | — | — | `2.53× PriMP (6/0/0)`; `+6.03` vs. CD-ViTO (`4/0/2`, $p=0.3125$) |
| 2026 | **AdaProto-ICL (Legacy, Ours)** | Pre-2024 3-Backbone | Training-Free (0 VLM) | 32.71 | — | — | `2.32× PriMP`; `6/0/0` |
| 2026 | **AdaProto-ICL-Lite (300M, Ours)** | Lightweight (`1.7 GB` VRAM) | Training-Free (0 VLM, `23×` smaller) | 43.55 | 67.33 | 44.47 | Indistinguishable from 7B ($p=0.219$) |
| 2026 | **AdaProto-ICL (Vision-Only, Ours)** | Pure Vision (`DINOv3-7B`) | Training-Free (0 VLM) | 43.94 | 67.80 | 45.05 | `+14.32` vs. CD-ViTO; `ECE=0.0391` |
| 2026 | **★ AdaProto-ICL (8B, Ours)** | **Primary (Single-GPU `23 GB`)** | **Training-Free (`+VS-U-Judge`)** | **44.03** | **67.94** | **45.17** | **`+14.41` vs. CD-ViTO**; prunes `26.5%` imgs |
| 2026 | **AdaProto-ICL (32B, Ours)** | Cross-Scale (`Qwen3-VL-32B`) | Training-Free (`+VS-U-Judge`) | **44.12** | **68.09** | **45.25** | `3.13× PriMP`; `+14.50` vs. CD-ViTO |

### 3. CD-FSOD 54-Episode 3-Seed Scaling (`1 / 5 / 10-Shot × 3 Seeds`, Mean ± Std)

| Shot | CD-ViTO (Fine-Tuned) | AdaProto-ICL (2-BB) | AdaProto-ICL (Legacy-Clean, 3-BB) | AdaProto-ICL (Vision-Only, w/ PU) | AdaProto-ICL (Vision-Only, w/o PU) | PU Net Gain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-shot** | 17.8 | 24.32 ± 2.58 | 24.34 ± 3.03 | **28.86 ± 3.43** | 29.31 ± 3.54 | −0.45 |
| **5-shot** | 26.2 | 34.59 ± 1.24 | 35.16 ± 1.38 | **41.52 ± 0.91** | 41.21 ± 1.05 | +0.31 |
| **10-shot** | 29.6 | 36.16 ± 0.98 | 36.77 ± 1.12 | **43.50 ± 0.27** | 43.07 ± 0.23 | **+0.43** |

*(Core closed-form visual pipeline without GPU rescue; sparse/partially-annotated dense domains gain up to `UODD +1.58` and `DIOR +0.71` mAP with PU masking.)*

### 4. Component Ablations (RF20-VL, Pure Vision, 0 VLM)

| Variant | mAP | AP50 | AP75 | Mean `AP75/AP50` | $\Delta$ mAP vs. Full | W / T / L | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base 9-Stream (No Rescue, No S-BMA) | 34.07 | 56.28 | 34.53 | 0.5730 | −2.81 | 16/2/2 | $7.63 \times 10^{-5}$ |
| + Dense-Proto & Crop-Zoom (No Snap, No S-BMA) | 34.95 | 58.57 | 35.05 | 0.5632 | −1.93 | 16/2/2 | $1.07 \times 10^{-4}$ |
| w/o S-BMA (No Box Margin Alignment) | 35.43 | 60.01 | 35.12 | 0.5641 | −1.45 | 14/5/1 | $6.10 \times 10^{-4}$ |
| w/o PU-LOO-Gate (Uniform Stream Fusion) | 35.63 | 58.12 | 36.77 | 0.5966 | −1.25 | 13/0/7 | 0.0759 |
| w/o Foreground Mask Purification | 36.11 | 59.50 | 36.69 | 0.5927 | −0.77 | 15/0/5 | 0.0153 |
| Post-Fusion S-BMA Only | 36.29 | 60.24 | 36.68 | 0.5851 | −0.59 | 13/5/2 | 0.0084 |
| w/o Dual-LDA (Cosine Prototype Only) | 36.42 | 59.58 | 36.62 | 0.5964 | −0.46 | 10/3/7 | 0.2633 |
| **Full AdaProto-ICL (Vision-Only)** | **36.88** | **60.65** | **37.26** | **0.5920** | **0.00** | — | — |
| w/o PU Mask (LOO-Gate Only Disabled) | 37.09 | 60.74 | 37.85 | 0.5979 | +0.21 | 7/3/10 | 0.1202 |
| w/o PU Mask (All PU Filtering Disabled) | 37.13 | 60.64 | 37.89 | 0.6016 | +0.25 | 11/0/9 | 0.4304 |

---

## Mechanistic Verification & Scaling Analysis

<p align="center">
  <img src="assets/fig3_mechanisms.png" alt="PU-LOO-Gate 26-Domain Law, S-BMA Localization Cliff, and Calibration Diagnostics" width="100%" />
</p>

- **PU-LOO-Gate 26-Domain Law**: Global Spearman $\rho = 0.8677$ ($p = 6.21 \times 10^{-91}$), Top-3 support LOO covers the unseen oracle solo branch on `26/26 (100%)` domains, and fused output surpasses the hindsight oracle solo branch on `22/26 (84.6%)` domains by `+2.08 mAP`.
- **Calibration Collapse Elimination**: `ECE` drops `3.3×–4.5×` relative to `PriMP` (`0.1288 → 0.0392` on RF20-VL; `0.1749 → 0.0391` on CD-FSOD), cutting high-confidence false-positive rates `FP@0.5` from `52.5% / 75.9%` down to `40.4% / 58.2%`.

<p align="center">
  <img src="assets/fig4_generalization_shots.png" alt="Cross-Domain Generalization and Multi-Shot 3-Seed Scaling" width="100%" />
</p>

<p align="center">
  <img src="assets/fig5_pareto_sensitivity.png" alt="VLM Query Budget Pareto Frontier and Hyperparameter Stability" width="100%" />
</p>

### Head-to-Head Qualitative Comparison vs. SOTA Baselines

<p align="center">
  <img src="assets/fig6_qualitative_gallery.jpg" alt="Five-Domain Qualitative Comparison Against PriMP and DetPO (Gemini-3)" width="100%" />
</p>

---

## Installation & 0-GPU Verification

```bash
git clone https://github.com/Arnold0824/AdaProto-ICL.git
cd AdaProto-ICL

conda create -n adaproto python=3.11 -y
conda activate adaproto
pip install -r requirements.txt
pip install -e .
```

Verify core algorithmic modules (`MP-DLDA`, `PU-LOO-Gate`, `VS-U-Judge`, 0-based EvalAI packager guard, and zero-leakage dataset splits) and rebuild all publication tables on CPU with **zero GPU / zero dataset downloads**:

```bash
# 1. Run 0-GPU unit tests (23 tests)
pytest -q tests/

# 2. Rebuild and lint all publication tables in experiments/paper_data/
python3 scripts/build_paper_data.py
```

---

## End-to-End Reproduction Guide

### Step 1: Prepare Datasets & Frozen Public Backbones

See [`docs/DATASETS.md`](docs/DATASETS.md) for complete dataset layouts and Meta gated-model instructions.

```bash
# Download & convert RF20-VL to strictly 0-based COCO
python3 scripts/download_rf20vl.py --output_root data/rf20vl_fsod

# Run pre-flight integrity & zero-leakage validation (RF20-VL + CD-FSOD)
python3 scripts/validate_datasets.py --rf20vl_root data/rf20vl_fsod --cdfsod_root data/cd_fsod

# Download & verify frozen public backbones (CPU only)
python3 scripts/download_models.py --models_root cache/models --tiers legacy frontier
python3 scripts/verify_models_cpu.py --models_root cache/models
```

### Step 2: Controlled `2-BB` / `Legacy` & `PriMP` Baseline

```bash
# Extract Legacy proposals & DINOv2-L features + PriMP baseline
python3 scripts/run_phase1_cache.py --benchmark rf20vl
python3 scripts/run_phase1_cache.py --benchmark cd_fsod

# Run 0-GPU controlled 2-BB, Legacy, sensitivity, and PriMP calibration diagnostics
python3 scripts/run_p0_p1_reconciliation.py
```

### Step 3: Frontier Visual Core (`Vision-Only` & `Lite 300M`) + Support-Triggered Rescue

```bash
# 1. Support-only visual concept induction
python3 scripts/run_vlm_concepts.py --benchmark rf20vl

# 2. Dual-GPU proposal, SAM 3 mask, and DINOv3 feature caching (7B or ViT-L 300M)
python3 scripts/run_frontier_cache.py --benchmark rf20vl --dinov3_variant vit7b16

# 3. Support-triggered Rescue modules (Dense-Proto 896px, Crop-Zoom 224px, 2x2 SAHI, Proto-Snap)
python3 scripts/run_stage_f35_rescue.py --benchmark rf20vl --dinov3_variant vit7b16
python3 scripts/run_stage_sahi_multiscale.py --benchmark rf20vl --dinov3_variant vit7b16
python3 scripts/run_stage_f39_proto_snap.py --benchmark rf20vl --dinov3_variant vit7b16

# 4. Closed-form MP-DLDA + PU-LOO-Gate + S-BMA fusion (0-GPU / multi-core CPU)
python3 scripts/run_frontier_breakthrough.py --benchmark rf20vl --dinov3_variant vit7b16
```

### Step 4: Selective `VS-U-Judge` (`8B` / `32B`) & Statistical / Pareto Suites

```bash
# 1. Cache support-audited closed-set VLM log-odds (single 23 GB GPU for 8B)
python3 scripts/run_stage_f4_v3_self_audited.py \
  --benchmark rf20vl \
  --vlm_model Qwen/Qwen3-VL-8B-Instruct

# 2. Evaluate unified 4-regime VS-U-Judge (Uniform K=16) & optionally export EvalAI #2672 zip
python3 scripts/eval_frontier_f4_final.py \
  --benchmark rf20vl \
  --vlm_model Qwen/Qwen3-VL-8B-Instruct \
  --max_boxes_cap 16

# 3. Multi-shot 3-seed CD-FSOD (54 episodes), paired Wilcoxon diagnostics & VLM budget Pareto
python3 scripts/run_cdfsod_multishot_3seed.py
python3 scripts/run_phase2_stats_and_diagnostics.py
python3 scripts/run_ujudge_pareto.py
```

### Step 5: Reproduce Quantitative Publication Figures

```bash
python3 scripts/plot_figures/fig3_mechanisms.py
python3 scripts/plot_figures/fig4_generalization_shots.py
python3 scripts/plot_figures/fig5_pareto_sensitivity.py
```

---

## Repository Structure

```text
AdaProto-ICL/
├── assets/                                  # Web-optimized figures for README
├── configs/
│   ├── rf20vl_adaproto_icl.yaml             # Roboflow-20VL (20 domains) configuration
│   └── cdfsod_adaproto_icl.yaml             # CD-FSOD (6 domains, 1/5/10-shot x 3 seeds) configuration
├── data/
│   └── README.md                            # Local data directory instructions
├── docs/
│   ├── DATASETS.md                          # Benchmark datasets, frozen backbones & PriMP guide
│   └── PAPER_DATA_AND_NOMENCLATURE.md       # Publication data catalog & canonical nomenclature
├── experiments/
│   ├── paper_data/                          # Single-source-of-truth publication CSVs & JSON bundle
│   ├── rf20vl/                              # Sealed RF20-VL JSON summaries (no weights/caches)
│   └── cd_fsod/                             # Sealed CD-FSOD JSON summaries (no weights/caches)
├── scripts/                                 # Dataset, caching, rescue, judge, stats & plotting runners
│   └── plot_figures/                        # Publication figure scripts (relative paths, zero Type 3 fonts)
├── src/
│   ├── datasets/                            # RF20-VL (0-based) & CD-FSOD zero-leakage loaders
│   ├── engines/                             # Text detectors, SAM 3 / OWLv2, DINOv2/v3, Qwen3-VL, PriMP
│   ├── prototypes/                          # MP-DLDA (foreground mask purification + LW whitening)
│   ├── routing/                             # PU-LOO-Gate (support LOO + PAV calibration + R-WBF)
│   ├── judge/                               # VS-U-Judge (2x2 contrast grids + first-token log-odds)
│   ├── evaluation/                          # COCO mAP, Wilcoxon stats & EvalAI #2672 validator
│   ├── pipeline.py                          # Unified end-to-end training-free pipeline
│   └── utils.py                             # Atomic I/O, seeding, model lookup & box geometry
├── tests/                                   # 0-GPU zero-leakage, module & packager unit tests
├── CITATION.cff                             # Machine-readable citation metadata
├── LICENSE                                  # MIT License
├── pyproject.toml
└── requirements.txt
```

---

## Pretrained Weights & Release Artifacts

- **Zero Custom Trained Weights**: AdaProto-ICL is strictly training-free (`@torch.no_grad()`). All vision/language backbones are standard public models (see [`docs/DATASETS.md`](docs/DATASETS.md)).
- **Withheld During Peer Review**: Precomputed feature caches (`fp16` proposals, masks, DINOv2/v3 embeddings), frozen-backbone bundle mirrors, and verified EvalAI `#2672` `.zip` archives are **not uploaded** to this repository during peer review and will be publicly released with SHA-256 checksums upon paper acceptance.

---

## Citation

If you find AdaProto-ICL helpful in your research, please consider citing:

```bibtex
@article{li2026adaprotoicl,
  title   = {AdaProto-ICL: Zero-Gradient Support-Audited Calibration and Vision-Saturation Gating for Cross-Domain Few-Shot Object Detection},
  author  = {Li, Runlin and Yin, Mingxu and Liu, Rui and Peng, Qin and Wen, Qiang and Wang, Xiaofang},
  journal = {Knowledge-Based Systems (Manuscript under review)},
  year    = {2026}
}
```

---

## License & Acknowledgements

Released under the [MIT License](LICENSE). We thank the authors and maintainers of **Roboflow-20VL / RF100-VL**, **CD-FSOD**, **CD-ViTO**, **PriMP**, **LLMDet**, **GroundingDINO**, **OWLv2**, **SAM 3**, **DINOv2 / DINOv3**, and **Qwen3-VL** for making their benchmarks and open foundation models available to the research community.

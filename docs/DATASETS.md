# Datasets, Frozen Backbones & Zero-Leakage Protocol

## 1. Benchmark Datasets

### 1.1 Roboflow-20VL (RF20-VL, EvalAI `#2672` In-Context Prompting Track)

- **Source**: [`probicheaux/rf20-vl-fsod`](https://huggingface.co/datasets/probicheaux/rf20-vl-fsod) (also accessible via `rf100vl.download_rf20vl_fsod()`).
- **Domains (20)**: `actions`, `aerial-airport`, `all-elements`, `aquarium-combined`, `defect-detection`, `dentalai`, `flir-camera-objects`, `gwhd2021`, `lacrosse-object-detection`, `new-defects-in-wood`, `orionproducts`, `paper-parts`, `recode-waste`, `soda-bottles`, `the-dreidel-project`, `trail-camera`, `water-meter`, `wb-prova`, `wildfire-smoke`, `x-ray-id`.
- **Category ID Convention**: Strictly **0-based contiguous** (`0 .. C-1`, dummy `"none"` class removed).

Download and convert automatically into `data/rf20vl_fsod/`:

```bash
python3 scripts/download_rf20vl.py --output_root data/rf20vl_fsod
```

### 1.2 CD-FSOD (6 Cross-Domain Few-Shot Object Detection Benchmarks)

- **Domains (6)**: `ArTaxOr`, `Clipart1k`, `DIOR`, `DeepFish`, `NEU-DET`, `UODD`.
- **Protocol**: Official `1-shot`, `5-shot`, and `10-shot` support splits × 3 deterministic seeds (`20261215`, `20261216`, `20261217`), evaluated on the full sealed test split per domain using standard COCO `mAP@[.50:.95]`.
- Place the six CD-FSOD domain folders under `data/cd_fsod/<Domain>/` following standard COCO annotation layout (`annotations/` + `train/` + `test/`).

### 1.3 Pre-Flight Integrity & Zero-Leakage Validation (0-GPU)

Before running any experiment, verify 0-based `category_id` integrity, image readability, and zero filename/MD5 overlap between support (`train`) and query (`test`) splits:

```bash
python3 scripts/validate_datasets.py \
  --rf20vl_root data/rf20vl_fsod \
  --cdfsod_root data/cd_fsod
```

---

## 2. Frozen Public Foundation Backbones (Zero Gradient Updates)

AdaProto-ICL trains **zero model weights** (`@torch.no_grad()` throughout). All backbones are standard public pretrained checkpoints loaded strictly frozen:

| Tier | Role | Public Model ID |
| :--- | :--- | :--- |
| Controlled `2-BB` / `Legacy` | Text Detector | `iSEE-Laboratory/llmdet_large` (RF20-VL) / `IDEA-Research/grounding-dino-base` (CD-FSOD) |
| `Legacy` | Visual Exemplar Detector | `google/owlv2-large-patch14-ensemble` |
| Controlled `2-BB` / `Legacy` | Dense Prototype Encoder | `facebook/dinov2-large` |
| `Lite (300M)` / `Vision-Only` | Text Detector | `iSEE-Laboratory/llmdet_large` |
| `Lite (300M)` / `Vision-Only` | Visual Concept / Mask Engine | `facebook/sam3` *(requires Meta HuggingFace access approval)* |
| `Lite (300M)` | Lightweight Dense Encoder | `facebook/dinov3-vitl16-pretrain-lvd1689m` *(requires Meta HF access)* |
| `Vision-Only` / Full | Large Dense Encoder | `facebook/dinov3-vit7b16-pretrain-lvd1689m` *(requires Meta HF access)* |
| `8B` *(Primary)* | Selective VLM Judge | `Qwen/Qwen3-VL-8B-Instruct` |
| `32B` *(Cross-Scale / Offline Concept Induction)* | Selective VLM Judge & Support-Only Concept Induction (`run_vlm_concepts.py`) | `Qwen/Qwen3-VL-32B-Instruct` |

Download and verify local shards on CPU (set `ADAPROTO_MODELS_DIR` or default `cache/models`):

```bash
python3 scripts/download_models.py --models_root cache/models --tiers legacy frontier
python3 scripts/verify_models_cpu.py --models_root cache/models
```

---

## 3. Reproducing the `PriMP` Baseline

Our self-contained `PriMP` calibration adapter is implemented in [`src/engines/primp_adapter.py`](../src/engines/primp_adapter.py) following the published methodology of `PriMP` (*Knowledge-Based Systems*, 2026, Vol. 351, 116599). If you wish to cross-reference the original upstream repository, clone it separately outside version control:

```bash
git clone https://github.com/liuwy509/PriMP.git external/PriMP
```

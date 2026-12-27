# Data Directory

Raw benchmark datasets, downloaded foundation model checkpoints, and precomputed feature caches are excluded from version control.

Expected directory layout (or symlinks to high-speed local storage):

```text
data/
├── rf20vl_fsod/        # Roboflow-20VL (20 domains, strictly 0-based COCO annotations)
├── cd_fsod/            # CD-FSOD (6 cross-domain benchmarks: ArTaxOr, Clipart1k, DIOR, DeepFish, NEU-DET, UODD)
└── feature_cache/      # Optional offline proposal, mask, and DINOv2/DINOv3 fp16 feature caches
```

See [`docs/DATASETS.md`](../docs/DATASETS.md) for dataset download commands, directory conventions, and pre-flight zero-leakage validation.

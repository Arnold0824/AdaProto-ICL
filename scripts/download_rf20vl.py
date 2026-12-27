#!/usr/bin/env python3
"""Download Roboflow-20VL-FSOD (`probicheaux/rf20-vl-fsod`) and convert to 0-based COCO."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from src.datasets.rf20vl import convert_hf_parquet_to_coco, validate_rf20vl_root
from src.utils import atomic_write_json


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & convert RF20-VL-FSOD to 0-based COCO layout.")
    ap.add_argument("--hf_cache_dir", default="cache/hf_datasets/rf20-vl-fsod")
    ap.add_argument("--output_root", default="data/rf20vl_fsod")
    ap.add_argument("--audit_out", default="experiments/rf20vl_dataset_audit.json")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    snap_dir = Path(args.hf_cache_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[1/3] Downloading probicheaux/rf20-vl-fsod -> {snap_dir} (endpoint={endpoint})...")
    snapshot_download(
        repo_id="probicheaux/rf20-vl-fsod",
        repo_type="dataset",
        local_dir=str(snap_dir),
        max_workers=6,
    )

    print(f"[2/3] Converting parquet shards to 0-based COCO layout -> {args.output_root}...")
    summary = convert_hf_parquet_to_coco(snap_dir, args.output_root, overwrite=args.overwrite)
    print(
        f"Converted {len(summary['domains'])} domains, {summary['total_extracted_images']} total images."
    )

    print("[3/3] Running pre-flight 0-based & zero-leakage validation...")
    report = validate_rf20vl_root(args.output_root, check_image_bytes=True)
    atomic_write_json(report, args.audit_out)
    print(
        f"Validation passed={report['passed']} | errors={len(report['errors'])} | warnings={len(report['warnings'])}"
    )
    if report["errors"]:
        for err in report["errors"][:20]:
            print("  [ERROR]", err)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

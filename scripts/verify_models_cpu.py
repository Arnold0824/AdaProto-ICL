#!/usr/bin/env python3
"""0-GPU CPU Pre-Flight Verification of Downloaded Model Configs, Processors & Tokenizers.

Verifies on CPU (`CUDA_VISIBLE_DEVICES=""`) without allocating a single byte of GPU VRAM:
  1. Every downloaded model directory passes shard-completeness verification.
  2. `AutoConfig` + `AutoProcessor` / `AutoImageProcessor` load cleanly from local disk (offline!).
  3. Exact `transformers` class names & `Sam3Processor` / `Qwen3-VL` Yes/No token IDs resolve cleanly.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict

from scripts.download_models import MODEL_REGISTRY, verify_model_dir
from src.utils import atomic_write_json, repo_to_dirname


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="0-GPU CPU pre-flight check of downloaded weights & processors.")
    ap.add_argument("--models_root", default="cache/models")
    ap.add_argument("--out_json", default="experiments/model_cpu_preflight.json")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoImageProcessor, AutoProcessor

    root = Path(args.models_root)
    report: Dict[str, Any] = {"models": {}, "all_complete": True, "all_processors_ok": True}

    for spec in MODEL_REGISTRY:
        repo_id = spec["repo_id"]
        mdir = root / repo_to_dirname(repo_id)
        ok, vinfo = verify_model_dir(mdir)
        entry: Dict[str, Any] = {"tier": spec["tier"], **vinfo, "config_ok": False, "processor_ok": False}

        if not ok:
            report["all_complete"] = False
            report["all_processors_ok"] = False
            report["models"][repo_id] = entry
            print(f"[INCOMPLETE] {repo_id}: {vinfo.get('errors')}")
            continue

        try:
            cfg = AutoConfig.from_pretrained(str(mdir), local_files_only=True)
            entry["config_ok"] = True
            entry["model_type"] = getattr(cfg, "model_type", None)
            entry["architectures"] = getattr(cfg, "architectures", None)
            if hasattr(cfg, "num_register_tokens"):
                entry["num_register_tokens"] = getattr(cfg, "num_register_tokens")
            if hasattr(cfg, "patch_size"):
                entry["patch_size"] = getattr(cfg, "patch_size")
        except Exception as e:
            entry["config_error"] = f"{type(e).__name__}: {e}"
            report["all_processors_ok"] = False

        try:
            if "dinov2" in repo_id.lower() or "dinov3" in repo_id.lower():
                proc = AutoImageProcessor.from_pretrained(str(mdir), local_files_only=True)
            else:
                proc = AutoProcessor.from_pretrained(str(mdir), local_files_only=True)
            entry["processor_ok"] = True
            entry["processor_class"] = type(proc).__name__
            if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
                tok = proc.tokenizer
                entry["yes_token_ids"] = [tok.encode(s, add_special_tokens=False) for s in ("Yes", "No")]
        except Exception as e:
            entry["processor_error"] = f"{type(e).__name__}: {e}"
            report["all_processors_ok"] = False

        status = "OK" if (entry["config_ok"] and entry["processor_ok"]) else "WARN"
        print(
            f"[{status:4s}] {repo_id:42s} | {entry.get('total_gb', 0):6.2f} GB | "
            f"type={entry.get('model_type')} | proc={entry.get('processor_class')}"
        )
        report["models"][repo_id] = entry

    atomic_write_json(report, args.out_json)
    print(f"[SAVED] CPU model pre-flight report -> {args.out_json}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download and verify AdaProto-ICL frozen foundation model backbones on CPU.

Features:
  - Supports HuggingFace Hub by default (honors `HF_ENDPOINT` if set) and optional ModelScope mirror (`--source ms`).
  - Skips redundant legacy `.bin`/`.h5`/`.msgpack` files when `.safetensors` weights are present.
  - Verifies `config.json` + every shard listed in `model.safetensors.index.json` + non-zero size.
  - Writes `cache/models/MODEL_MANIFEST.json` atomically after each model completes (resumable).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.utils import atomic_write_json, repo_to_dirname

# Ordered by tier: Legacy backbones -> Frontier vision encoders/detectors -> Frozen VLMs
MODEL_REGISTRY: List[Dict[str, Any]] = [
    # --- Tier-Legacy ---
    {
        "repo_id": "facebook/dinov2-large",
        "tier": "legacy",
        "source": "hf",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    {
        "repo_id": "IDEA-Research/grounding-dino-base",
        "tier": "legacy",
        "source": "hf",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    {
        "repo_id": "iSEE-Laboratory/llmdet_large",
        "tier": "legacy",
        "source": "hf",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    {
        "repo_id": "google/owlv2-large-patch14-ensemble",
        "tier": "legacy",
        "source": "hf",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    # --- Tier-Frontier Vision ---
    {
        "repo_id": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "tier": "frontier",
        "source": "hf",
        "fallback_source": "ms",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    {
        "repo_id": "facebook/sam3",
        "tier": "frontier",
        "source": "hf",
        "fallback_source": "ms",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot", "sam3.pt"],
    },
    {
        "repo_id": "facebook/dinov3-vit7b16-pretrain-lvd1689m",
        "tier": "frontier",
        "source": "hf",
        "fallback_source": "ms",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    # --- Frozen VLM Judges (VS-U-Judge: 8B Primary & 32B Cross-Scale) ---
    {
        "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "tier": "frontier",
        "source": "hf",
        "fallback_source": "ms",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
    {
        "repo_id": "Qwen/Qwen3-VL-32B-Instruct",
        "tier": "frontier",
        "source": "hf",
        "fallback_source": "ms",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot"],
    },
]


def verify_model_dir(model_dir: Path) -> Tuple[bool, Dict[str, Any]]:
    """Verify downloaded model directory completeness (config + all safetensors shards)."""
    info: Dict[str, Any] = {"dir": str(model_dir), "complete": False, "errors": []}
    if not model_dir.is_dir():
        info["errors"].append("Directory missing")
        return False, info

    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        info["errors"].append("Missing or empty config.json")
        return False, info

    index_path = model_dir / "model.safetensors.index.json"
    single_st = model_dir / "model.safetensors"
    single_bin = model_dir / "pytorch_model.bin"

    shard_files: List[Path] = []
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        expected_shards = sorted(set(idx.get("weight_map", {}).values()))
        missing = [s for s in expected_shards if not (model_dir / s).is_file() or (model_dir / s).stat().st_size == 0]
        if missing:
            info["errors"].append(f"Missing {len(missing)}/{len(expected_shards)} shards: {missing[:5]}")
            return False, info
        shard_files = [model_dir / s for s in expected_shards]
    elif single_st.is_file() and single_st.stat().st_size > 0:
        shard_files = [single_st]
    elif single_bin.is_file() and single_bin.stat().st_size > 0:
        shard_files = [single_bin]
    else:
        # Check any safetensors/pt file
        any_st = sorted(model_dir.glob("*.safetensors"))
        if any_st and all(p.stat().st_size > 0 for p in any_st):
            shard_files = any_st
        else:
            info["errors"].append("No valid safetensors or bin weight files found")
            return False, info

    total_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file() and not p.is_symlink())
    # If symlinked directory, measure real target
    if model_dir.is_symlink():
        real_dir = model_dir.resolve()
        total_bytes = sum(p.stat().st_size for p in real_dir.rglob("*") if p.is_file())

    info.update(
        {
            "complete": True,
            "num_weight_files": len(shard_files),
            "total_gb": round(total_bytes / 1e9, 3),
        }
    )
    return True, info


def download_one_model(spec: Dict[str, Any], models_root: Path, max_workers: int = 4) -> Dict[str, Any]:
    repo_id = spec["repo_id"]
    target_dir = models_root / repo_to_dirname(repo_id)

    # Check if already complete
    ok, vinfo = verify_model_dir(target_dir)
    if ok:
        print(f"[SKIP] Already verified: {repo_id} ({vinfo['total_gb']} GB, {vinfo['num_weight_files']} weights)")
        return {"repo_id": repo_id, "status": "verified", **vinfo}

    # Check shared local model reuse (e.g. dinov2-large from sibling project)
    shared = spec.get("shared_reuse")
    if shared and Path(shared).is_dir():
        ok_s, vinfo_s = verify_model_dir(Path(shared))
        if ok_s:
            if target_dir.exists() or target_dir.is_symlink():
                if target_dir.is_symlink():
                    target_dir.unlink()
                else:
                    shutil.rmtree(target_dir)
            target_dir.symlink_to(Path(shared))
            print(f"[LINK] Reused shared model: {repo_id} -> {shared} ({vinfo_s['total_gb']} GB)")
            return {"repo_id": repo_id, "status": "linked_shared", **vinfo_s}

    target_dir.mkdir(parents=True, exist_ok=True)
    ignore = spec.get("ignore_patterns") or []
    sources = [spec["source"]]
    if spec.get("fallback_source"):
        sources.append(spec["fallback_source"])

    t0 = time.time()
    last_err = ""
    for src in sources:
        try:
            print(f"[DOWN] {repo_id} via {src.upper()} -> {target_dir} ...")
            if src == "ms":
                from modelscope.hub.snapshot_download import snapshot_download as ms_download

                ms_download(
                    model_id=repo_id,
                    local_dir=str(target_dir),
                    ignore_file_pattern=ignore,
                    max_workers=max_workers,
                )
            else:
                from huggingface_hub import snapshot_download as hf_download

                hf_download(
                    repo_id=repo_id,
                    local_dir=str(target_dir),
                    ignore_patterns=ignore,
                    max_workers=max_workers,
                )

            ok, vinfo = verify_model_dir(target_dir)
            if ok:
                dt = round(time.time() - t0, 1)
                print(
                    f"[OK]   {repo_id} verified ({vinfo['total_gb']} GB, {vinfo['num_weight_files']} shards) in {dt}s"
                )
                return {"repo_id": repo_id, "status": f"downloaded_{src}", "elapsed_s": dt, **vinfo}
            last_err = f"Post-download verify failed: {vinfo['errors']}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"[WARN] {repo_id} via {src} failed: {last_err}")

    return {"repo_id": repo_id, "status": "failed", "error": last_err, "dir": str(target_dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & verify AdaProto-ICL pretrained models.")
    ap.add_argument("--models_root", default="cache/models")
    ap.add_argument("--tiers", nargs="+", default=["legacy", "frontier"], choices=["legacy", "frontier"])
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of repo_ids to download.")
    ap.add_argument("--max_workers", type=int, default=4, help="Polite download concurrency.")
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    models_root = Path(args.models_root)
    models_root.mkdir(parents=True, exist_ok=True)
    manifest_path = models_root / "MODEL_MANIFEST.json"

    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    selected = [
        m for m in MODEL_REGISTRY
        if m["tier"] in args.tiers and (not args.only or m["repo_id"] in args.only)
    ]

    for spec in selected:
        repo_id = spec["repo_id"]
        if args.verify_only:
            ok, vinfo = verify_model_dir(models_root / repo_to_dirname(repo_id))
            res = {"repo_id": repo_id, "tier": spec["tier"], "status": "verified" if ok else "incomplete", **vinfo}
        else:
            res = download_one_model(spec, models_root, max_workers=args.max_workers)
            res["tier"] = spec["tier"]
        manifest[repo_id] = res
        atomic_write_json(manifest, manifest_path)

    total_gb = sum(float(v.get("total_gb", 0.0)) for v in manifest.values() if v.get("complete"))
    n_ok = sum(1 for v in manifest.values() if v.get("complete"))
    print(f"=== MODEL MANIFEST SUMMARY: {n_ok}/{len(manifest)} complete | Total {total_gb:.2f} GB ===")


if __name__ == "__main__":
    main()

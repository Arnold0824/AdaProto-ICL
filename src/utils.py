"""Shared utilities: config loading, atomic I/O, model resolution, and box geometry."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def seed_everything(seed: int = 20261215) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def atomic_write_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    os.replace(tmp_path, path)
    return path


def atomic_write_pickle(data: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, path)
    return path


def atomic_save_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)
    return path


def repo_to_dirname(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def resolve_local_model_path(
    repo_id: str,
    search_roots: Optional[Iterable[str | Path]] = None,
) -> str:
    """Resolve a HuggingFace/ModelScope repo_id to a verified local directory if cached."""
    if os.path.isdir(repo_id):
        return repo_id

    dirname = repo_to_dirname(repo_id)
    roots: List[Path] = []
    if search_roots:
        roots.extend(Path(r) for r in search_roots)

    env_root = os.environ.get("ADAPROTO_MODELS_DIR")
    if env_root:
        roots.append(Path(env_root))

    roots.extend(
        [
            Path("cache/models"),
            Path("data/models"),
        ]
    )
    ms_cache = os.environ.get("MODELSCOPE_CACHE")
    if ms_cache:
        roots.append(Path(ms_cache) / "models" / repo_id)

    for root in roots:
        cand = root if root.name == repo_id.split("/")[-1] else root / dirname
        if cand.is_dir() and (cand / "config.json").is_file():
            return str(cand)
        # Also allow nested org/repo layout
        nested = root / repo_id
        if nested.is_dir() and (nested / "config.json").is_file():
            return str(nested)

    return repo_id


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Box Geometry Helpers (strictly float64/float32 numpy, 0-GPU)
# ---------------------------------------------------------------------------


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert [N, 4] COCO [x, y, w, h] to [x1, y1, x2, y2]."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    out = boxes.copy()
    out[:, 2] = out[:, 0] + np.maximum(0.0, out[:, 2])
    out[:, 3] = out[:, 1] + np.maximum(0.0, out[:, 3])
    return out


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert [N, 4] [x1, y1, x2, y2] to COCO [x, y, w, h]."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    out = boxes.copy()
    out[:, 2] = np.maximum(0.0, out[:, 2] - out[:, 0])
    out[:, 3] = np.maximum(0.0, out[:, 3] - out[:, 1])
    return out


def clip_boxes_xyxy(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    """Clip [N, 4] xyxy boxes into [0, width] x [0, height]."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    out = boxes.copy()
    out[:, 0] = np.clip(out[:, 0], 0.0, max(0.0, float(width)))
    out[:, 2] = np.clip(out[:, 2], 0.0, max(0.0, float(width)))
    out[:, 1] = np.clip(out[:, 1], 0.0, max(0.0, float(height)))
    out[:, 3] = np.clip(out[:, 3], 0.0, max(0.0, float(height)))
    x1 = np.minimum(out[:, 0], out[:, 2])
    x2 = np.maximum(out[:, 0], out[:, 2])
    y1 = np.minimum(out[:, 1], out[:, 3])
    y2 = np.maximum(out[:, 1], out[:, 3])
    return np.stack([x1, y1, x2, y2], axis=-1)


def expand_boxes_xyxy(
    boxes: np.ndarray,
    ratio: float,
    width: float,
    height: float,
) -> np.ndarray:
    """Expand [N, 4] xyxy boxes symmetrically about center by `ratio` and clip."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0 or abs(ratio - 1.0) < 1e-6:
        return clip_boxes_xyxy(boxes, width, height)
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    w = np.maximum(1.0, boxes[:, 2] - boxes[:, 0]) * float(ratio)
    h = np.maximum(1.0, boxes[:, 3] - boxes[:, 1]) * float(ratio)
    out = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1)
    return clip_boxes_xyxy(out, width, height)


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix [N, M] for xyxy boxes."""
    b1 = np.asarray(boxes1, dtype=np.float32).reshape(-1, 4)
    b2 = np.asarray(boxes2, dtype=np.float32).reshape(-1, 4)
    if b1.shape[0] == 0 or b2.shape[0] == 0:
        return np.zeros((b1.shape[0], b2.shape[0]), dtype=np.float32)

    ix1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    iy1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    ix2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    iy2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    a1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    a2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = a1[:, None] + a2[None, :] - inter
    return np.where(union > 1e-8, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)


def sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = np.clip(arr, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-arr))


def logit_np(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))

"""Base dataclasses, cache I/O, mask-based geometric box tightening, and GPU auto-config."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.datasets.schema import ImageId, preserve_id
from src.utils import atomic_save_npz, atomic_write_json, clip_boxes_xyxy


@dataclass
class ProposalSet:
    """Unified per-image proposal container across Engine-T, Engine-V, and VLM grounding."""

    image_id: ImageId
    boxes_xyxy: np.ndarray  # [N, 4] float32
    scores: np.ndarray  # [N] float32
    category_ids: np.ndarray  # [N] int64
    source_engine: str
    masks_rle: Optional[List[Dict[str, Any]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes_xyxy = np.asarray(self.boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.category_ids = np.asarray(self.category_ids, dtype=np.int64).reshape(-1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": preserve_id(self.image_id),
            "source_engine": self.source_engine,
            "boxes_xyxy": self.boxes_xyxy.tolist(),
            "scores": self.scores.tolist(),
            "category_ids": self.category_ids.tolist(),
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ProposalSet":
        return cls(
            image_id=preserve_id(d["image_id"]),
            boxes_xyxy=np.asarray(d.get("boxes_xyxy", []), dtype=np.float32).reshape(-1, 4),
            scores=np.asarray(d.get("scores", []), dtype=np.float32).reshape(-1),
            category_ids=np.asarray(d.get("category_ids", []), dtype=np.int64).reshape(-1),
            source_engine=str(d.get("source_engine", "unknown")),
            extra=dict(d.get("extra", {})),
        )


def save_proposal_cache(
    proposals_by_img: Dict[ImageId, ProposalSet],
    cache_path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    payload = {
        "metadata": metadata or {},
        "proposals": {str(img_id): prop.to_dict() for img_id, prop in proposals_by_img.items()},
    }
    return atomic_write_json(payload, cache_path, indent=None)


def load_proposal_cache(cache_path: str | Path) -> Tuple[Dict[ImageId, ProposalSet], Dict[str, Any]]:
    with open(cache_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    props: Dict[ImageId, ProposalSet] = {}
    for _, v in payload.get("proposals", {}).items():
        p = ProposalSet.from_dict(v)
        props[p.image_id] = p
    return props, payload.get("metadata", {})


def tighten_box_with_mask(
    coarse_box_xyxy: Sequence[float],
    binary_mask: np.ndarray,
    image_size_wh: Tuple[int, int],
    min_mask_area: int = 16,
    min_iou_with_coarse: float = 0.25,
) -> Tuple[np.ndarray, bool]:
    """Tighten a coarse MLLM / text detector bounding box using a pixel-level foreground mask.

    Guards against empty or leaked masks: only replaces `coarse_box` if the tight mask box
    has area >= `min_mask_area` and IoU >= `min_iou_with_coarse` with the original coarse box.
    """
    coarse = clip_boxes_xyxy(np.asarray([coarse_box_xyxy], dtype=np.float32), *image_size_wh)[0]
    mask = np.asarray(binary_mask) > 0
    if mask.ndim != 2 or int(mask.sum()) < int(min_mask_area):
        return coarse, False

    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return coarse, False

    mh, mw = mask.shape
    w, h = float(image_size_wh[0]), float(image_size_wh[1])
    sx = w / max(1.0, float(mw))
    sy = h / max(1.0, float(mh))
    tight = np.array(
        [
            float(xs.min()) * sx,
            float(ys.min()) * sy,
            float(xs.max() + 1) * sx,
            float(ys.max() + 1) * sy,
        ],
        dtype=np.float32,
    )
    tight = clip_boxes_xyxy(tight[None, :], w, h)[0]

    # Compute IoU with original coarse box
    ix1 = max(float(coarse[0]), float(tight[0]))
    iy1 = max(float(coarse[1]), float(tight[1]))
    ix2 = min(float(coarse[2]), float(tight[2]))
    iy2 = min(float(coarse[3]), float(tight[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a_c = max(0.0, float(coarse[2] - coarse[0])) * max(0.0, float(coarse[3] - coarse[1]))
    a_t = max(0.0, float(tight[2] - tight[0])) * max(0.0, float(tight[3] - tight[1]))
    iou = inter / max(a_c + a_t - inter, 1e-8)
    if iou < float(min_iou_with_coarse):
        return coarse, False
    return tight, True


def auto_select_gpu_config(device_index: int = 0) -> Dict[str, Any]:
    """Probe active GPU properties to configure bf16, TF32, and safe optimal batch sizes."""
    import torch

    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "amp_dtype": torch.float32,
            "detector_batch_size": 1,
            "feature_batch_size": 4,
            "vlm_batch_size": 1,
        }

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    props = torch.cuda.get_device_properties(device_index)
    vram_gb = props.total_memory / (1024.0 ** 3)
    supports_bf16 = bool(torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if supports_bf16 else torch.float16

    if vram_gb >= 75.0:  # A100 80GB / G4 96GB
        det_bs, feat_bs, vlm_bs = 4, 32, 8
    elif vram_gb >= 36.0:  # A100 40GB
        det_bs, feat_bs, vlm_bs = 2, 24, 4
    else:  # 24GB (4090 / L4)
        det_bs, feat_bs, vlm_bs = 1, 16, 2

    return {
        "device": f"cuda:{device_index}",
        "gpu_name": props.name,
        "vram_gb": round(vram_gb, 2),
        "amp_dtype": amp_dtype,
        "detector_batch_size": det_bs,
        "feature_batch_size": feat_bs,
        "vlm_batch_size": vlm_bs,
    }

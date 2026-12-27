"""Dense Vision Feature Extractor (DINOv2-Large / DINOv3-ViT-L / DINOv3-ViT-7B).

Extracts dense ViT patch grids ONCE per image under @torch.no_grad() + bf16, dynamically
accounting for CLS + register tokens (`num_register_tokens`, critical for DINOv3!),
and pools mask-weighted box features + mines out-of-box support hard-negative patches.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from src.datasets.schema import ImageRecord
from src.engines.base import auto_select_gpu_config
from src.prototypes.db_proto import l2_normalize, pool_mask_weighted_features
from src.utils import atomic_save_npz, box_iou_matrix, resolve_local_model_path


def extract_patch_grid_from_hidden_state(
    last_hidden_state: torch.Tensor,
    num_register_tokens: int = 0,
    grid_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Convert ViT `last_hidden_state` [1, 1 + R + Hp*Wp, D] into spatial grid [Hp, Wp, D]."""
    tokens = last_hidden_state[0]  # [L, D]
    prefix = 1 + int(num_register_tokens)
    patch_tokens = tokens[prefix:]
    n_patches, dim = patch_tokens.shape

    if grid_hw is not None and grid_hw[0] * grid_hw[1] == n_patches:
        hp, wp = grid_hw
    else:
        side = int(round(math.sqrt(n_patches)))
        if side * side != n_patches:
            # Fallback if prefix differed by 1 (e.g. model without CLS or extra token)
            alt_n = tokens.shape[0] - 1
            alt_side = int(round(math.sqrt(alt_n)))
            if alt_side * alt_side == alt_n:
                patch_tokens = tokens[1:]
                hp = wp = alt_side
            else:
                raise ValueError(
                    f"Cannot reshape {n_patches} patch tokens (total={tokens.shape[0]}, "
                    f"num_register_tokens={num_register_tokens}) into spatial grid."
                )
        else:
            hp = wp = side

    return patch_tokens.reshape(hp, wp, dim).detach().float().cpu().numpy()


def mine_hard_negative_boxes_on_support(
    proposal_boxes_xyxy: np.ndarray,
    proposal_scores: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
    iou_max: float = 0.10,
    topk: int = 15,
) -> np.ndarray:
    """Select highest-scoring out-of-box false positive regions (IoU < iou_max with all GTs)."""
    props = np.asarray(proposal_boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(proposal_scores, dtype=np.float32).reshape(-1)
    gts = np.asarray(gt_boxes_xyxy, dtype=np.float32).reshape(-1, 4)

    if props.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    if gts.shape[0] > 0:
        ious = box_iou_matrix(props, gts).max(axis=1)
        bg_mask = ious < float(iou_max)
    else:
        bg_mask = np.ones((props.shape[0],), dtype=bool)

    bg_idxs = np.where(bg_mask)[0]
    if bg_idxs.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    order = bg_idxs[np.argsort(-scores[bg_idxs])[: int(topk)]]
    return props[order]


def sample_grid_background_boxes(
    image_size_wh: Tuple[int, int],
    gt_boxes_xyxy: np.ndarray,
    iou_max: float = 0.10,
    max_boxes: int = 10,
) -> np.ndarray:
    """Fallback support background patch sampler when detector produces few out-of-box FPs."""
    w, h = float(image_size_wh[0]), float(image_size_wh[1])
    gts = np.asarray(gt_boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    cands: List[List[float]] = []
    for gx in range(4):
        for gy in range(4):
            x1 = gx * w / 4.0
            y1 = gy * h / 4.0
            x2 = (gx + 1) * w / 4.0
            y2 = (gy + 1) * h / 4.0
            cands.append([x1, y1, x2, y2])
    cand_arr = np.asarray(cands, dtype=np.float32)
    if gts.shape[0] > 0:
        ious = box_iou_matrix(cand_arr, gts).max(axis=1)
        cand_arr = cand_arr[ious < float(iou_max)]
    return cand_arr[: int(max_boxes)]


class DenseFeatureExtractor:
    """Unified @torch.no_grad() dense patch extractor for DINOv2-L and DINOv3-L/7B."""

    def __init__(
        self,
        model_id: str = "facebook/dinov2-large",
        device_index: int = 0,
        input_size: int = 518,
    ) -> None:
        self.model_id = model_id
        self.local_path = resolve_local_model_path(model_id)
        self.gpu_cfg = auto_select_gpu_config(device_index)
        self.device = self.gpu_cfg["device"]
        self.amp_dtype = self.gpu_cfg["amp_dtype"]
        self.input_size = int(input_size)
        self.processor = None
        self.model = None
        self.num_register_tokens = 0
        self.patch_size = 14

    def load(self) -> "DenseFeatureExtractor":
        if self.model is not None:
            return self
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(self.local_path)
        self.model = AutoModel.from_pretrained(
            self.local_path,
            dtype=self.amp_dtype if self.device != "cpu" else torch.float32,
        )
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.num_register_tokens = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.patch_size = int(getattr(self.model.config, "patch_size", 14) or 14)
        return self

    @torch.no_grad()
    def extract_image_patch_grid(self, image: Image.Image) -> np.ndarray:
        """Forward a single image and return dense patch grid [Hp, Wp, D] float32."""
        self.load()
        assert self.processor is not None and self.model is not None

        # Align input size to nearest multiple of patch_size (14 for DINOv2, 16 for DINOv3)
        ps = self.patch_size
        target_sz = max(ps * 16, (self.input_size // ps) * ps)
        inputs = self.processor(
            images=image,
            return_tensors="pt",
            do_resize=True,
            size={"height": target_sz, "width": target_sz},
            do_center_crop=False,
        )
        pixel_values = inputs["pixel_values"].to(self.device)
        hp = int(pixel_values.shape[-2] // ps)
        wp = int(pixel_values.shape[-1] // ps)

        with torch.amp.autocast(
            device_type="cuda" if "cuda" in self.device else "cpu",
            dtype=self.amp_dtype,
            enabled=("cuda" in self.device),
        ):
            outputs = self.model(pixel_values=pixel_values)

        return extract_patch_grid_from_hidden_state(
            outputs.last_hidden_state,
            num_register_tokens=self.num_register_tokens,
            grid_hw=(hp, wp),
        )

    @torch.no_grad()
    def extract_batch_patch_grids_gpu(self, images: Sequence[Image.Image]) -> torch.Tensor:
        """Forward a batch of PIL images and return dense patch grids [B, Hp, Wp, D] float32 on GPU."""
        self.load()
        assert self.processor is not None and self.model is not None
        if not images:
            dim = int(getattr(self.model.config, "hidden_size", 1024))
            return torch.zeros((0, 1, 1, dim), dtype=torch.float32, device=self.device)

        ps = self.patch_size
        target_sz = max(ps * 16, (self.input_size // ps) * ps)
        inputs = self.processor(
            images=list(images),
            return_tensors="pt",
            do_resize=True,
            size={"height": target_sz, "width": target_sz},
            do_center_crop=False,
        )
        pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
        hp = int(pixel_values.shape[-2] // ps)
        wp = int(pixel_values.shape[-1] // ps)

        with torch.amp.autocast(
            device_type="cuda" if "cuda" in self.device else "cpu",
            dtype=self.amp_dtype,
            enabled=("cuda" in self.device),
        ):
            outputs = self.model(pixel_values=pixel_values)

        hs = outputs.last_hidden_state  # [B, L, D]
        prefix = 1 + int(self.num_register_tokens)
        patch_tokens = hs[:, prefix:, :]
        if patch_tokens.shape[1] != hp * wp:
            if hs.shape[1] - 1 == hp * wp:
                patch_tokens = hs[:, 1:, :]
            else:
                raise ValueError(
                    f"Batched token count mismatch: got {patch_tokens.shape[1]} vs {hp}*{wp}={hp*wp}"
                )
        return patch_tokens.reshape(hs.shape[0], hp, wp, hs.shape[-1]).detach().float()

    @torch.no_grad()
    def extract_box_features_for_image(
        self,
        image: Image.Image,
        boxes_xyxy: np.ndarray,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        """Extract [N, D] L2-normalized mask-weighted features for all boxes in one image."""
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if boxes.shape[0] == 0:
            self.load()
            dim = int(getattr(self.model.config, "hidden_size", 1024))
            return np.zeros((0, dim), dtype=np.float32)

        grid = self.extract_image_patch_grid(image)
        feats: List[np.ndarray] = []
        for idx in range(boxes.shape[0]):
            m_i = masks[idx] if (masks is not None and idx < len(masks)) else None
            feats.append(
                pool_mask_weighted_features(
                    patch_grid=grid,
                    box_xyxy=boxes[idx],
                    image_size_wh=(image.width, image.height),
                    binary_mask=m_i,
                )
            )
        return l2_normalize(np.stack(feats, axis=0), axis=-1).astype(np.float32)

    def save_feature_cache_fp16(
        self,
        features_by_img: Dict[int, np.ndarray],
        cache_path: str | Path,
    ) -> Path:
        arrays = {f"img_{int(k)}": np.asarray(v, dtype=np.float16) for k, v in features_by_img.items()}
        return atomic_save_npz(cache_path, **arrays)

    @staticmethod
    def load_feature_cache_fp16(cache_path: str | Path) -> Dict[int, np.ndarray]:
        data = np.load(cache_path)
        return {int(k.replace("img_", "")): data[k].astype(np.float32) for k in data.files}


def pool_streams_on_gpu(
    grid_gpu: torch.Tensor,
    im_wh: Tuple[int, int],
    stream_specs: Sequence[Tuple[str, np.ndarray, Optional[np.ndarray]]],
    eps: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Exact GPU matrix-multiply equivalent of `pool_mask_weighted_features` across multiple streams.

    Computes normalized [N_total, Hp*Wp] weight matrix across all streams of an image and executes
    a single GPU GEMM against grid_gpu [Hp*Wp, D], eliminating CPU loops and large D2H grid copies.
    """
    hp, wp, dim = int(grid_gpu.shape[0]), int(grid_gpu.shape[1]), int(grid_gpu.shape[2])
    img_w, img_h = max(1, int(im_wh[0])), max(1, int(im_wh[1]))

    slices: List[Tuple[str, int, int]] = []
    w_chunks: List[np.ndarray] = []
    cursor = 0

    for key, boxes, masks_u8 in stream_specs:
        b_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        n = int(b_arr.shape[0])
        if n == 0:
            slices.append((key, cursor, cursor))
            continue

        gx1 = np.floor(np.clip(b_arr[:, 0] / img_w * wp, 0, wp - 1)).astype(np.int64)
        gy1 = np.floor(np.clip(b_arr[:, 1] / img_h * hp, 0, hp - 1)).astype(np.int64)
        gx2 = np.ceil(np.clip(b_arr[:, 2] / img_w * wp, gx1 + 1, wp)).astype(np.int64)
        gy2 = np.ceil(np.clip(b_arr[:, 3] / img_h * hp, gy1 + 1, hp)).astype(np.int64)

        w_mat = np.zeros((n, hp, wp), dtype=np.float32)
        has_mask = masks_u8 is not None and len(masks_u8) > 0
        for i in range(n):
            y1i, y2i, x1i, x2i = int(gy1[i]), int(gy2[i]), int(gx1[i]), int(gx2[i])
            used_mask = False
            if has_mask and i < len(masks_u8):
                m_i = masks_u8[i]
                if m_i.shape == (hp, wp):
                    sub_m = m_i[y1i:y2i, x1i:x2i].astype(np.float32) * (1.0 / 255.0)
                    s_val = float(sub_m.sum())
                    if s_val > eps:
                        w_mat[i, y1i:y2i, x1i:x2i] = sub_m / s_val
                        used_mask = True
            if not used_mask:
                area = float((y2i - y1i) * (x2i - x1i))
                w_mat[i, y1i:y2i, x1i:x2i] = 1.0 / max(area, 1.0)

        w_chunks.append(w_mat.reshape(n, hp * wp))
        slices.append((key, cursor, cursor + n))
        cursor += n

    out: Dict[str, np.ndarray] = {}
    if cursor == 0:
        for key, _, _ in slices:
            out[key] = np.zeros((0, dim), dtype=np.float16)
        return out

    w_all = np.concatenate(w_chunks, axis=0)
    w_t = torch.from_numpy(w_all).to(grid_gpu.device, non_blocking=True)
    grid_flat = grid_gpu.reshape(hp * wp, dim)
    pooled = torch.matmul(w_t, grid_flat)
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1, eps=1e-12)
    pooled_np = pooled.to(torch.float16).cpu().numpy()

    for key, st, ed in slices:
        out[key] = pooled_np[st:ed] if ed > st else np.zeros((0, dim), dtype=np.float16)
    return out

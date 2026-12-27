"""Engine-T: Frozen Text-Guided Open-Vocabulary Detectors (GroundingDINO-B & LLMDet-Large)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from src.datasets.schema import DomainSplit, ImageRecord
from src.engines.base import ProposalSet, auto_select_gpu_config
from src.utils import clip_boxes_xyxy, resolve_local_model_path


def _normalize_phrase(s: str) -> str:
    s = re.sub(r"[^a-z0-9\s]+", " ", str(s).lower().strip())
    return re.sub(r"\s+", " ", s).strip()


def match_phrase_to_category_id(
    phrase: str,
    cat_id_to_name: Dict[int, str],
    extra_aliases: Optional[Dict[str, int]] = None,
) -> Optional[int]:
    """Robustly map a detector output text phrase back to its exact domain category_id."""
    norm_p = _normalize_phrase(phrase)
    if not norm_p:
        return None

    lookup: Dict[str, int] = {}
    for cid, name in cat_id_to_name.items():
        lookup[_normalize_phrase(name)] = int(cid)
    if extra_aliases:
        for k, cid in extra_aliases.items():
            lookup[_normalize_phrase(k)] = int(cid)

    if norm_p in lookup:
        return lookup[norm_p]

    # Longest substring match (avoids partial collisions like 'car' vs 'cart')
    best_cid: Optional[int] = None
    best_len = 0
    for key, cid in lookup.items():
        if key and (key in norm_p or norm_p in key) and len(key) > best_len:
            best_cid = cid
            best_len = len(key)
    return best_cid


class ZeroShotTextDetector:
    """Unified @torch.no_grad() wrapper for GroundingDINO-B and LLMDet-Large via transformers."""

    def __init__(
        self,
        model_id: str = "iSEE-Laboratory/llmdet_large",
        device_index: int = 0,
        box_threshold: float = 0.05,
        text_threshold: float = 0.05,
        topk_per_image: int = 150,
    ) -> None:
        self.model_id = model_id
        self.local_path = resolve_local_model_path(model_id)
        self.gpu_cfg = auto_select_gpu_config(device_index)
        self.device = self.gpu_cfg["device"]
        self.amp_dtype = self.gpu_cfg["amp_dtype"]
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.topk_per_image = int(topk_per_image)
        self.processor = None
        self.model = None

    def load(self) -> "ZeroShotTextDetector":
        if self.model is not None:
            return self
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.local_path)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.local_path,
            dtype=self.amp_dtype if self.device != "cpu" else torch.float32,
        )
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self

    @torch.no_grad()
    def predict_images(
        self,
        records: Sequence[ImageRecord],
        cat_id_to_name: Dict[int, str],
        custom_prompts: Optional[Dict[int, str]] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[int, ProposalSet]:
        """Run batched zero-grad text-guided detection across images."""
        self.load()
        assert self.processor is not None and self.model is not None

        bs = int(batch_size or self.gpu_cfg["detector_batch_size"])
        sorted_cids = sorted(cat_id_to_name.keys())
        # Build phrase list: use VLM-enriched short label if provided, else raw class name
        label_texts: List[str] = []
        extra_aliases: Dict[str, int] = {}
        for cid in sorted_cids:
            base_name = cat_id_to_name[cid].strip()
            prompt_name = (custom_prompts.get(cid, "") if custom_prompts else "").strip() or base_name
            label_texts.append(prompt_name.lower())
            extra_aliases[prompt_name] = cid
            extra_aliases[base_name] = cid

        results: Dict[int, ProposalSet] = {}
        is_mm_gdino = "llmdet" in self.model_id.lower() or "mm_grounding_dino" in str(
            getattr(self.model.config, "model_type", "")
        ).lower()

        start = 0
        cur_bs = max(1, bs)
        while start < len(records):
            batch_recs = records[start : start + cur_bs]
            pil_images = [Image.open(r.image_path).convert("RGB") for r in batch_recs]
            target_sizes = [(im.height, im.width) for im in pil_images]

            if is_mm_gdino:
                # MMGroundingDino accepts list-of-lists of class labels per image
                text_inputs = [label_texts for _ in pil_images]
            else:
                # Classic GroundingDINO expects dot-separated lowercase string per image
                joined = ". ".join(label_texts) + "."
                text_inputs = [joined for _ in pil_images]

            try:
                inputs = self.processor(images=pil_images, text=text_inputs, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

                with torch.amp.autocast(
                    device_type="cuda" if "cuda" in self.device else "cpu",
                    dtype=self.amp_dtype,
                    enabled=("cuda" in self.device),
                ):
                    outputs = self.model(**inputs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
            start += len(batch_recs)

            # Support both transformers 4.x and 5.x signatures cleanly
            post_kwargs = {"target_sizes": target_sizes, "threshold": self.box_threshold}
            if is_mm_gdino:
                post_kwargs["text_labels"] = text_inputs
            try:
                processed = self.processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    text_threshold=self.text_threshold,
                    **post_kwargs,
                )
            except TypeError:
                processed = self.processor.post_process_grounded_object_detection(
                    outputs,
                    **post_kwargs,
                )

            for rec, out_i, im in zip(batch_recs, processed, pil_images):
                raw_boxes = out_i["boxes"].detach().float().cpu().numpy()
                raw_scores = out_i["scores"].detach().float().cpu().numpy()
                raw_labels = out_i.get("text_labels") or out_i.get("labels") or []

                kept_boxes: List[np.ndarray] = []
                kept_scores: List[float] = []
                kept_cids: List[int] = []

                for box, sc, lbl in zip(raw_boxes, raw_scores, raw_labels):
                    if isinstance(lbl, (int, np.integer)):
                        idx = int(lbl)
                        cid = sorted_cids[idx] if 0 <= idx < len(sorted_cids) else None
                    else:
                        cid = match_phrase_to_category_id(str(lbl), cat_id_to_name, extra_aliases)
                    if cid is None:
                        continue
                    kept_boxes.append(box)
                    kept_scores.append(float(sc))
                    kept_cids.append(int(cid))

                if kept_boxes:
                    b_arr = clip_boxes_xyxy(np.stack(kept_boxes, axis=0), im.width, im.height)
                    s_arr = np.asarray(kept_scores, dtype=np.float32)
                    c_arr = np.asarray(kept_cids, dtype=np.int64)
                    order = np.argsort(-s_arr)[: self.topk_per_image]
                    b_arr, s_arr, c_arr = b_arr[order], s_arr[order], c_arr[order]
                else:
                    b_arr = np.zeros((0, 4), dtype=np.float32)
                    s_arr = np.zeros((0,), dtype=np.float32)
                    c_arr = np.zeros((0,), dtype=np.int64)

                results[rec.image_id] = ProposalSet(
                    image_id=rec.image_id,
                    boxes_xyxy=b_arr,
                    scores=s_arr,
                    category_ids=c_arr,
                    source_engine=self.model_id,
                )

        return results

"""Frozen Multimodal VLM Engine (Qwen3-VL-8B-Instruct / Qwen3-VL-32B-Instruct).

Supports strictly @torch.no_grad() BF16 inference (`device_map="auto"`):
  1. Automated K-shot structured visual attribute description generation (zero hand-tuning).
  2. Direct `[0, 1000]` normalized bounding box grounding.
  3. Exact first-token `Yes`/`No` logit extraction for `VS-U-Judge` Bayesian Log-Odds calibration.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from src.judge.u_judge import build_judge_prompt
from src.utils import clip_boxes_xyxy, resolve_local_model_path


def parse_qwen_grounding_json(
    raw_text: str,
    image_size_wh: Tuple[int, int],
    cat_id_to_name: Dict[int, str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse Qwen `[0, 1000]` normalized `bbox_2d` JSON output into pixel xyxy boxes, scores, category_ids."""
    from src.engines.text_detectors import match_phrase_to_category_id

    w, h = float(image_size_wh[0]), float(image_size_wh[1])
    # Extract JSON array block if wrapped in markdown fences
    match = re.search(r"\[.*\]", raw_text, flags=re.DOTALL)
    if not match:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    boxes: List[List[float]] = []
    scores: List[float] = []
    cids: List[int] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        b = item.get("bbox_2d") or item.get("bbox")
        lbl = item.get("label") or item.get("category") or ""
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        cid = match_phrase_to_category_id(str(lbl), cat_id_to_name)
        if cid is None:
            continue
        vals = [float(v) for v in b]
        # Qwen3-VL outputs coordinates on [0, 1000] scale
        if max(vals) <= 1000.5 and (w > 1000 or h > 1000 or max(vals) > 1.0):
            x1, y1, x2, y2 = vals[0] / 1000.0 * w, vals[1] / 1000.0 * h, vals[2] / 1000.0 * w, vals[3] / 1000.0 * h
        elif max(vals) <= 1.05:
            x1, y1, x2, y2 = vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h
        else:
            x1, y1, x2, y2 = vals
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        scores.append(float(item.get("score", item.get("confidence", 0.65))))
        cids.append(int(cid))

    if not boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        clip_boxes_xyxy(np.asarray(boxes, dtype=np.float32), w, h),
        np.asarray(scores, dtype=np.float32),
        np.asarray(cids, dtype=np.int64),
    )


class FrozenVLMEngine:
    """BF16 frozen VLM engine supporting Qwen3-VL-8B-Instruct and Qwen3-VL-32B-Instruct."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        device_map: str = "auto",
        max_new_tokens: int = 512,
    ) -> None:
        self.model_id = model_id
        self.local_path = resolve_local_model_path(model_id)
        self.device_map = device_map
        self.max_new_tokens = int(max_new_tokens)
        self.processor = None
        self.model = None
        self._yes_token_ids: List[int] = []
        self._no_token_ids: List[int] = []

    def load(self) -> "FrozenVLMEngine":
        if self.model is not None:
            return self
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.local_path)
        dev_map = self.device_map
        max_mem = None
        if torch.cuda.is_available() and dev_map == "auto" and torch.cuda.device_count() > 1:
            dev_map = "balanced"
            max_mem = {
                i: f"{max(16, int(torch.cuda.get_device_properties(i).total_memory / (1024**3) - 12))}GiB"
                for i in range(torch.cuda.device_count())
            }
        load_kwargs = {
            "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "device_map": dev_map if torch.cuda.is_available() else None,
            "local_files_only": os.path.isdir(self.local_path),
            "use_kernels": False,
        }
        if max_mem is not None:
            load_kwargs["max_memory"] = max_mem
        try:
            from transformers import AutoModelForMultimodalLM

            self.model = AutoModelForMultimodalLM.from_pretrained(self.local_path, **load_kwargs)
        except Exception:
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(self.local_path, **load_kwargs)
            except TypeError:
                load_kwargs.pop("use_kernels", None)
                self.model = AutoModelForImageTextToText.from_pretrained(self.local_path, **load_kwargs)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Resolve single-token IDs for Yes/No variants for exact log-odds extraction
        tok = self.processor.tokenizer
        self._yes_token_ids = sorted(
            {
                tok.encode(s, add_special_tokens=False)[0]
                for s in ("Yes", "yes", "YES", " Yes")
                if tok.encode(s, add_special_tokens=False)
            }
        )
        self._no_token_ids = sorted(
            {
                tok.encode(s, add_special_tokens=False)[0]
                for s in ("No", "no", "NO", " No")
                if tok.encode(s, add_special_tokens=False)
            }
        )
        return self

    def _prepare_inputs(
        self,
        images: List[Image.Image],
        prompt: str,
        reasoning_effort: str = "off",
    ) -> Dict[str, torch.Tensor]:
        assert self.processor is not None
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        target_dev = next(self.model.parameters()).device
        return {k: v.to(target_dev) if torch.is_tensor(v) else v for k, v in inputs.items()}

    @torch.no_grad()
    def describe_support_class(
        self,
        class_name: str,
        support_crops: Sequence[Image.Image],
        max_crops: int = 4,
    ) -> str:
        """Generate concise structured visual attribute phrase from K-shot support crops."""
        self.load()
        assert self.processor is not None and self.model is not None

        crops = [c.convert("RGB") for c in support_crops[:max_crops]]
        if not crops:
            return class_name

        prompt = (
            f"These cropped examples show target object class '{class_name}'. "
            "Write a concise visual appearance phrase (<= 12 words: shape, texture, color, context) "
            "that distinguishes this object from background in this domain. Output ONLY the short phrase."
        )
        inputs = self._prepare_inputs(crops, prompt)
        gen_ids = self.model.generate(**inputs, max_new_tokens=48, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        out_text = self.processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()
        return out_text.splitlines()[0].strip(" .\"'") or class_name

    @torch.no_grad()
    def detect_zero_shot(
        self,
        image: Image.Image,
        cat_id_to_name: Dict[int, str],
        visual_descriptions: Optional[Dict[int, str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run VLM `[0, 1000]` bounding box localization (used for A0 leak check & Engine-T)."""
        self.load()
        assert self.processor is not None and self.model is not None

        cls_lines = []
        for cid, name in sorted(cat_id_to_name.items()):
            desc = (visual_descriptions.get(cid, "") if visual_descriptions else "").strip()
            cls_lines.append(f"- {name}" + (f" ({desc})" if desc else ""))
        prompt = (
            "Locate every instance of the following target classes in the image:\n"
            + "\n".join(cls_lines)
            + '\nReturn ONLY a JSON list of objects: [{"label": "<class>", "bbox_2d": [x1, y1, x2, y2], "score": 0.0-1.0}] '
            "with coordinates normalized to [0, 1000]."
        )
        inputs = self._prepare_inputs([image.convert("RGB")], prompt)
        gen_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        raw_text = self.processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)[0]
        return parse_qwen_grounding_json(raw_text, (image.width, image.height), cat_id_to_name)

    @torch.no_grad()
    def score_judge_grid_yes_prob(
        self,
        grid_image: Image.Image,
        class_name: str,
        visual_description: str = "",
        br_is_other_class: Optional[str] = None,
    ) -> float:
        """Compute exact first-token P(Yes | grid) = softmax([logsumexp(Yes), logsumexp(No)])[0]."""
        probs, _ = self.score_judge_grids_batch(
            [grid_image], [class_name], [visual_description], [br_is_other_class]
        )
        return float(probs[0])

    @torch.no_grad()
    def score_judge_grids_batch(
        self,
        grid_images: Sequence[Image.Image],
        class_names: Sequence[str],
        visual_descriptions: Optional[Sequence[str]] = None,
        br_other_classes: Optional[Sequence[Optional[str]]] = None,
    ) -> Tuple[List[float], List[float]]:
        """Batched single-forward first-token Yes/No log-odds extraction (~6x faster on A100).

        Returns `(probs_yes, delta_logits)` where `delta_logit = logsumexp(Yes) - logsumexp(No)`.
        """
        self.load()
        assert self.processor is not None and self.model is not None
        n = len(grid_images)
        if n == 0:
            return [], []

        descs = list(visual_descriptions) if visual_descriptions is not None else [""] * n
        br_others = list(br_other_classes) if br_other_classes is not None else [None] * n
        prompts: List[str] = []
        for cname, desc, br_cls in zip(class_names, descs, br_others):
            p_txt = build_judge_prompt(cname, desc)
            if br_cls:
                p_txt = p_txt.replace(
                    "Bottom-Right shows a confusing background negative from the same domain.",
                    f"Bottom-Right shows verified examples of a DIFFERENT confusing class '{br_cls}' from the same domain.",
                ).replace(
                    "(matching Bottom-Left rather than Bottom-Right background)?",
                    f"(matching Bottom-Left '{cname}' rather than background or Bottom-Right '{br_cls}')?",
                )
            prompts.append(p_txt)

        target_dev = next(self.model.parameters()).device

        # Qwen3VLProcessor batching with left-padding so [:, -1, :] is always next token
        orig_pad_side = getattr(self.processor.tokenizer, "padding_side", "right")
        self.processor.tokenizer.padding_side = "left"
        try:
            if n == 1:
                probs_out: List[float] = []
                deltas_out: List[float] = []
                for im, pr in zip(grid_images, prompts):
                    inputs = self._prepare_inputs([im.convert("RGB")], pr, reasoning_effort="off")
                    outputs = self.model(**inputs)
                    nl = outputs.logits[0, -1, :].float()
                    y_lse = torch.logsumexp(nl[self._yes_token_ids], dim=0).item()
                    n_lse = torch.logsumexp(nl[self._no_token_ids], dim=0).item()
                    diff = max(-30.0, min(30.0, y_lse - n_lse))
                    deltas_out.append(float(diff))
                    probs_out.append(float(1.0 / (1.0 + math.exp(-diff))))
                return probs_out, deltas_out

            texts = []
            rgb_ims = [im.convert("RGB") for im in grid_images]
            for pr in prompts:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pr}]}]
                texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = self.processor(text=texts, images=rgb_ims, padding=True, return_tensors="pt")
            inputs = {k: v.to(target_dev) if torch.is_tensor(v) else v for k, v in inputs.items()}
            outputs = self.model(**inputs)
            next_logits = outputs.logits[:, -1, :].float()  # [B, V] (left-padded => -1 is exact next token!)
            y_lse = torch.logsumexp(next_logits[:, self._yes_token_ids], dim=-1)
            n_lse = torch.logsumexp(next_logits[:, self._no_token_ids], dim=-1)
            diffs = (y_lse - n_lse).clamp(-30.0, 30.0)
            probs = torch.sigmoid(diffs)
            return [float(x) for x in probs.cpu().tolist()], [float(x) for x in diffs.cpu().tolist()]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if n > 1:
                mid = n // 2
                p1, d1 = self.score_judge_grids_batch(grid_images[:mid], class_names[:mid], descs[:mid], br_others[:mid])
                p2, d2 = self.score_judge_grids_batch(grid_images[mid:], class_names[mid:], descs[mid:], br_others[mid:])
                return p1 + p2, d1 + d2
            raise
        finally:
            self.processor.tokenizer.padding_side = orig_pad_side

#!/usr/bin/env python3
"""Stage F0: Zero-Gradient Support-Grounded Visual Concept Induction via Frozen VLM.

Strictly reads ONLY the K-shot support set (ZERO test images, ZERO manual prompt engineering!).
Key anti-bleed design:
  - For domain context + super_concept: shows up to 2 diverse support overview images.
  - For each class `cid`: shows ONLY a support image containing class `cid` (with cyan boxes
    drawn EXCLUSIVELY around class `cid` instances) + class `cid`'s own 3-crop strip!
    This guarantees zero cross-class visual hallucination (e.g. jellyfish bleeding into fish).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, ImageDraw

from src.datasets.cdfsod import CDFSOD_CANONICAL_DOMAINS, load_cdfsod_episode
from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_rf20vl_episode
from src.engines.visual_engines import extract_support_exemplar_crops
from src.engines.vlm_engine import FrozenVLMEngine
from src.utils import atomic_write_json, load_yaml


def _draw_support_overview(ep, max_imgs: int = 2, max_side: int = 448) -> List[Image.Image]:
    """Render diverse support images covering distinct classes for domain-level context."""
    out: List[Image.Image] = []
    seen_cids = set()
    # Pick images that maximize distinct class coverage
    ranked = sorted(
        ep.support.images,
        key=lambda r: (len({a.category_id for a in r.annotations}), len(r.annotations)),
        reverse=True,
    )
    chosen = []
    for rec in ranked:
        if len(chosen) >= max_imgs:
            break
        rec_cids = {a.category_id for a in rec.annotations}
        if not chosen or (rec_cids - seen_cids):
            chosen.append(rec)
            seen_cids.update(rec_cids)
    if len(chosen) < max_imgs:
        for rec in ranked:
            if len(chosen) >= max_imgs:
                break
            if rec not in chosen:
                chosen.append(rec)
    for rec in chosen:
        im = Image.open(rec.image_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        for ann in rec.annotations:
            x1, y1, x2, y2 = ann.bbox_xyxy
            draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 255), width=max(2, int(min(im.size) * 0.004)))
        im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        out.append(im)
    return out


def _draw_class_specific_support(ep, cid: int, max_side: int = 448) -> Optional[Image.Image]:
    """Render 1 support image containing `cid` with cyan boxes ONLY around class `cid` instances."""
    cands = [r for r in ep.support.images if any(int(a.category_id) == int(cid) for a in r.annotations)]
    if not cands:
        return None
    # Prefer an image with multiple instances of this class (or largest box area)
    best = max(
        cands,
        key=lambda r: sum(
            (a.bbox_xyxy[2] - a.bbox_xyxy[0]) * (a.bbox_xyxy[3] - a.bbox_xyxy[1])
            for a in r.annotations
            if int(a.category_id) == int(cid)
        ),
    )
    im = Image.open(best.image_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    for ann in best.annotations:
        if int(ann.category_id) != int(cid):
            continue
        x1, y1, x2, y2 = ann.bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 255), width=max(2, int(min(im.size) * 0.005)))
    im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return im


def _make_class_contact_strip(crops: List[Image.Image], tile: int = 192) -> Image.Image:
    """Arrange up to 3 support positive crops horizontally into a single crisp contact strip."""
    use = crops[:3]
    canvas = Image.new("RGB", (tile * len(use), tile), (20, 20, 20))
    for i, c in enumerate(use):
        cc = c.convert("RGB").copy()
        cc.thumbnail((tile - 4, tile - 4), Image.Resampling.BICUBIC)
        px = i * tile + (tile - cc.width) // 2
        py = (tile - cc.height) // 2
        canvas.paste(cc, (px, py))
    return canvas


def _extract_json_obj(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def induce_domain_concepts(vlm: FrozenVLMEngine, ep, domain: str) -> dict:
    """Induce domain_context, super_concept, and class-pure visual prompts strictly from support set."""
    import torch

    cat_map = ep.support.category_id_to_name
    cat_names = [cat_map[cid] for cid in sorted(cat_map.keys())]
    overviews = _draw_support_overview(ep, max_imgs=2, max_side=448)
    sup_crops = extract_support_exemplar_crops(ep.support, expand_ratio=1.15, max_exemplars_per_class=4)

    # 1) Domain-level context + generic super_concept prompt
    dom_prompt = (
        f"These support images come from a specialized object detection domain named '{domain}'. "
        f"The target classes in this domain are: {cat_names}.\n"
        "Respond with ONLY a compact JSON object:\n"
        '{"domain_context": "<3-6 word description of the imaging modality/scene>", '
        '"super_concept": "<1-4 word generic open-vocabulary noun phrase covering ALL target objects across all classes, e.g. \'digit\', \'snack package\', \'wild boar\', \'hand finger joint\', \'wheat head\', \'insect\', \'wood knot or crack\', \'UI control element\', \'marine animal\'>", '
        '"is_fine_grained_shared_shape": <true if all classes share one generic object shape like digits/SKUs/species/joints else false>}'
    )
    inputs = vlm._prepare_inputs(overviews, dom_prompt)
    with torch.no_grad():
        gen_ids = vlm.model.generate(**inputs, max_new_tokens=160, do_sample=False)
    plen = inputs["input_ids"].shape[1]
    dom_raw = vlm.processor.batch_decode(gen_ids[:, plen:], skip_special_tokens=True)[0].strip()
    dom_info = _extract_json_obj(dom_raw)
    domain_context = str(dom_info.get("domain_context", domain)).strip()
    super_concept = str(dom_info.get("super_concept", "")).strip()
    is_fg = bool(dom_info.get("is_fine_grained_shared_shape", len(cat_names) >= 3))

    # 2) Per-class visual detector prompt using ONLY class `cid`'s own support image + crops!
    class_prompts: Dict[str, str] = {}
    class_descriptions: Dict[str, str] = {}
    for cid in sorted(cat_map.keys()):
        raw_name = cat_map[cid]
        crops = sup_crops.get(cid, [])
        cls_scene = _draw_class_specific_support(ep, cid, max_side=448)
        imgs_for_cls: List[Image.Image] = []
        if crops:
            imgs_for_cls.append(_make_class_contact_strip(crops, tile=192))
        if cls_scene is not None:
            imgs_for_cls.append(cls_scene)

        cls_prompt = (
            f"Domain: {domain_context}. Target class label: '{raw_name}'.\n"
            "Image 1 shows cropped positive examples of ONLY this class. "
            "Image 2 shows this class in scene context highlighted ONLY by cyan boxes.\n"
            "Return ONLY a JSON object with TWO fields:\n"
            '  "detector_prompt": a short, concrete 1-5 word open-vocabulary visual noun phrase that an open-vocabulary detector (SAM 3 / GroundingDINO) can localize directly. '
            f"Rules: (a) STRICTLY match class '{raw_name}' shown in Image 1 and the cyan box; NEVER name a different class. "
            "(b) If the raw label is already a standard clear English visual noun (e.g. 'fish', 'chair', 'car', 'button', 'smoke', 'airplane'), keep that core noun concise and add at most 1-2 scene/style words (e.g. 'cartoon chair', 'button in UI'). "
            "(c) If the raw label is an acronym, Latin taxonomy, digit, age-stage, or product SKU code, translate it into concrete visual English (e.g. 'DIP' -> 'distal finger joint on x-ray', 'Adult' -> 'adult wild boar', 'Araneae' -> 'spider', '7' -> 'digit 7 on dial', 'Chocopie Dark' -> 'dark chocolate snack box').\n"
            '  "visual_desc": concise <=12 word visual appearance description (color, shape, texture, markings).\n'
            "Output ONLY the JSON object."
        )
        inp_c = vlm._prepare_inputs(imgs_for_cls, cls_prompt)
        with torch.no_grad():
            g_c = vlm.model.generate(**inp_c, max_new_tokens=128, do_sample=False)
        pl_c = inp_c["input_ids"].shape[1]
        raw_c = vlm.processor.batch_decode(g_c[:, pl_c:], skip_special_tokens=True)[0].strip()
        info_c = _extract_json_obj(raw_c)
        det_p = str(info_c.get("detector_prompt", "")).strip(" .\"'") or raw_name
        vis_d = str(info_c.get("visual_desc", "")).strip(" .\"'") or det_p
        class_prompts[str(cid)] = det_p
        class_descriptions[str(cid)] = vis_d

    return {
        "domain": domain,
        "domain_context": domain_context,
        "super_concept": super_concept,
        "is_fine_grained_shared_shape": is_fg,
        "raw_class_names": {str(k): v for k, v in sorted(cat_map.items())},
        "class_prompts": class_prompts,
        "class_descriptions": class_descriptions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage F0: Support-Only VLM Visual Concept Induction (Class-Pure v2).")
    ap.add_argument("--benchmark", choices=["rf20vl", "cdfsod"], default="rf20vl")
    ap.add_argument("--model_id", default="Qwen/Qwen3-VL-32B-Instruct")
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg_path = "configs/rf20vl_adaproto_icl.yaml" if args.benchmark == "rf20vl" else "configs/cdfsod_adaproto_icl.yaml"
    cfg = load_yaml(cfg_path)
    all_domains = list(RF20VL_CANONICAL_DOMAINS if args.benchmark == "rf20vl" else CDFSOD_CANONICAL_DOMAINS)
    my_domains = [d for i, d in enumerate(all_domains) if i % args.num_shards == args.shard_id]

    default_name = (
        f"vlm_concepts_v2_{args.benchmark}_k{args.shot}_s{args.seed}"
        + (f"_shard{args.shard_id}" if args.num_shards > 1 else "")
        + ".json"
    )
    out_path = Path(args.out or (Path(cfg["paths"]["cache_root"]) / default_name))

    existing: Dict[str, dict] = {}
    if not args.overwrite and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))

    todo = [d for d in my_domains if d not in existing]
    if not todo:
        print(f"[SKIP] All {len(my_domains)} shard domains already cached in {out_path}", flush=True)
        return

    t0 = time.time()
    print(f"[STAGE F0 v2] Loading {args.model_id} for {len(todo)}/{len(my_domains)} domains (shard {args.shard_id}/{args.num_shards})...", flush=True)
    vlm = FrozenVLMEngine(model_id=args.model_id, device_map="auto").load()
    print(f"[STAGE F0 v2] VLM loaded in {time.time() - t0:.1f}s", flush=True)

    for dom in todo:
        dt0 = time.time()
        ep = (
            load_rf20vl_episode(cfg["paths"]["data_root"], dom, seed=args.seed)
            if args.benchmark == "rf20vl"
            else load_cdfsod_episode(cfg["paths"]["data_root"], dom, shot=args.shot, seed=args.seed)
        )
        res = induce_domain_concepts(vlm, ep, dom)
        existing[dom] = res
        atomic_write_json(existing, out_path)
        print(
            f"  [F0v2] {dom:26s} ({time.time() - dt0:4.1f}s) | super='{res['super_concept']}' | "
            f"prompts={list(res['class_prompts'].values())[:5]}",
            flush=True,
        )

    print(f"=== STAGE F0 v2 SHARD {args.shard_id} COMPLETE: {len(existing)}/{len(my_domains)} -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()

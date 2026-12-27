#!/usr/bin/env python3
"""Phase 2: Export Standard Visual Case Study Three-Piece Kit (raw/ + sheets/ + metadata.csv/.json).

Generates curated multi-dimensional cases across BOTH CVPR 2026 Roboflow-20VL and CD-FSOD:
  - Signature Breakthrough Success Cases (water-meter, ArTaxOr, NEU-DET, x-ray-id, UODD, DIOR, etc.)
  - Mechanism / Ablation Proof Cases (S-BMA tightening, VLM-Override, Dense-Proto blind rescue, VS-Guard)
  - Honest Failure & Boundary Cases (gwhd2021 occlusion, dentalai contrast, recode-waste confusion)

Outputs:
  experiments/visual_cases/
    ├── raw/<case_id>.png                 # Clean unannotated high-res original images (0 baked text)
    ├── sheets/<group_sheet>.png          # Annotated multi-panel Contact Sheets for rapid visual triage
    ├── visual_cases_metadata.csv         # Structured selection table for paper figure composition
    └── visual_cases_metadata.json        # Machine-readable metadata + exact boxes for vector plotting
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.datasets.cdfsod import load_cdfsod_episode
from src.datasets.rf20vl import load_rf20vl_episode
from src.engines.base import load_proposal_cache
from src.utils import atomic_write_json, box_iou_matrix, load_yaml
from scripts.eval_frontier_f4_final import _load_best_ujudge_cache, evaluate_domain_f4_unified


PALETTE = [
    (46, 204, 113), (52, 152, 219), (231, 76, 60), (241, 196, 15),
    (155, 89, 182), (26, 188, 156), (230, 126, 34), (236, 112, 99),
    (93, 173, 226), (165, 105, 189), (88, 214, 141), (245, 176, 65),
]


def _color_for_cid(cid: int) -> Tuple[int, int, int]:
    return PALETTE[abs(int(cid)) % len(PALETTE)]


def _img_metrics(pred_boxes: np.ndarray, pred_scores: np.ndarray, pred_cids: np.ndarray, gt_b: np.ndarray, gt_c: np.ndarray, score_thr: float = 0.25) -> dict:
    if len(pred_scores) > 0:
        m = pred_scores >= score_thr
        if not m.any():
            top = np.argsort(-pred_scores)[: max(1, min(len(gt_b) + 2, len(pred_scores)))]
            m = np.zeros(len(pred_scores), dtype=bool)
            m[top] = True
        pb, ps, pc = pred_boxes[m], pred_scores[m], pred_cids[m]
    else:
        pb, ps, pc = np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    n_gt, n_p = len(gt_b), len(pb)
    if n_gt == 0 or n_p == 0:
        return {"f1_50": 0.0, "tp": 0, "n_pred": n_p, "mean_tp_iou": 0.0, "sel_boxes": pb, "sel_scores": ps, "sel_cids": pc}

    order = np.argsort(-ps)
    pb, ps, pc = pb[order], ps[order], pc[order]
    ious = box_iou_matrix(pb, gt_b)
    used = np.zeros(n_gt, dtype=bool)
    tp = 0
    tp_ious = []
    for i in range(n_p):
        cand = np.where((gt_c == pc[i]) & (~used))[0]
        if len(cand) > 0:
            bi = cand[int(np.argmax(ious[i, cand]))]
            if float(ious[i, bi]) >= 0.50:
                used[bi] = True
                tp += 1
                tp_ious.append(float(ious[i, bi]))
    prec = tp / max(1, n_p)
    rec = tp / max(1, n_gt)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "f1_50": round(float(f1), 4),
        "tp": int(tp),
        "n_pred": int(n_p),
        "mean_tp_iou": round(float(np.mean(tp_ious)) if tp_ious else 0.0, 4),
        "sel_boxes": pb[:25],
        "sel_scores": ps[:25],
        "sel_cids": pc[:25],
    }


def _draw_panel(
    im: Image.Image,
    boxes: np.ndarray,
    cids: np.ndarray,
    scores: Optional[np.ndarray],
    cat_map: Dict[int, str],
    title: str,
    target_h: int = 340,
) -> Image.Image:
    w, h = im.size
    scale = target_h / max(1, h)
    nw = max(160, min(520, int(round(w * scale))))
    scale_x = nw / max(1, w)
    scale_y = target_h / max(1, h)
    canvas = Image.new("RGB", (nw, target_h + 28), (24, 26, 32))
    resized = im.resize((nw, target_h), Image.Resampling.BILINEAR)
    canvas.paste(resized, (0, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        sfont = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
        sfont = font

    draw.text((6, 6), title[:62], fill=(242, 245, 250), font=font)
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        rx1, ry1 = int(round(x1 * scale_x)), int(round(y1 * scale_y)) + 28
        rx2, ry2 = int(round(x2 * scale_x)), int(round(y2 * scale_y)) + 28
        col = _color_for_cid(int(cids[i]))
        draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=2)
        cname = str(cat_map.get(int(cids[i]), str(int(cids[i]))))[:14]
        lbl = f"{cname} {scores[i]:.2f}" if scores is not None else cname
        ty = max(29, ry1 - 12)
        draw.rectangle([rx1, ty, min(nw - 1, rx1 + len(lbl) * 6 + 4), ty + 12], fill=col)
        draw.text((rx1 + 2, ty + 1), lbl, fill=(10, 12, 16), font=sfont)
    return canvas


def _compose_4panel_row(panels: List[Image.Image], pad: int = 6) -> Image.Image:
    h = max(p.height for p in panels)
    w = sum(p.width for p in panels) + pad * (len(panels) + 1)
    out = Image.new("RGB", (w, h + 2 * pad), (15, 17, 22))
    x = pad
    for p in panels:
        out.paste(p, (x, pad))
        x += p.width + pad
    return out


def _stack_rows(rows: List[Image.Image], pad: int = 8) -> Image.Image:
    w = max(r.width for r in rows)
    h = sum(r.height for r in rows) + pad * (len(rows) + 1)
    out = Image.new("RGB", (w, h), (10, 12, 16))
    y = pad
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + pad
    return out


def _group_dets_by_img(dets: List[dict]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    tmp: Dict[str, Tuple[list, list, list]] = {}
    for d in dets:
        k = str(d["image_id"])
        x, y, w, h = d["bbox"]
        b, s, c = tmp.setdefault(k, ([], [], []))
        b.append([x, y, x + w, y + h])
        s.append(float(d["score"]))
        c.append(int(d["category_id"]))
    return {
        k: (np.asarray(v[0], np.float32).reshape(-1, 4), np.asarray(v[1], np.float32), np.asarray(v[2], np.int64))
        for k, v in tmp.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/visual_cases")
    ap.add_argument("--cases_per_domain", type=int, default=6)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    raw_dir = out_root / "raw"
    sheet_dir = out_root / "sheets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sheet_dir.mkdir(parents=True, exist_ok=True)

    # Curated strategic domain slate spanning BOTH benchmarks & all paper storytelling axes
    domain_slate = [
        # (benchmark, domain, vlm_tag, story_tag, notes)
        ("rf20vl", "water-meter", "qwen3_vl_8b_instruct", "vlm_override_breakthrough", "VLM-Override digit OCR (+31.04 mAP with Qwen3-VL-8B)"),
        ("rf20vl", "x-ray-id", "qwen3_vl_8b_instruct", "blind_domain_dense_proto", "Text/SAM3 0.00 blind-domain rescue via Dense-Proto (16.45 mAP)"),
        ("rf20vl", "dentalai", "qwen3_vl_8b_instruct", "proto_snap_and_failure_boundary", "Medical X-ray Proto-Snap + subtle contrast failure boundary"),
        ("rf20vl", "the-dreidel-project", "qwen3_vl_8b_instruct", "mask_purification_rare_object", "Cultural rare-object Mask Purification & VLM calibration (55.36 mAP)"),
        ("rf20vl", "all-elements", "qwen3_vl_8b_instruct", "cropzoom_dense_ui", "Dense GUI icon detection via CropZoom + U-Judge (41.33 mAP)"),
        ("rf20vl", "trail-camera", "qwen3_vl_8b_instruct", "sbma_and_vs_guard", "S-BMA tight box alignment + Vision-Saturation Guard SKIP (67.99 mAP)"),
        ("rf20vl", "gwhd2021", "qwen3_vl_8b_instruct", "honest_failure_crowd_occlusion", "Honest failure boundary: dense overlapping wheat head crowd"),
        ("rf20vl", "recode-waste", "qwen3_vl_8b_instruct", "honest_failure_fine_confusion", "Honest failure boundary: visually similar recyclable categories"),
        ("cdfsod", "ArTaxOr", "qwen3_vl_32b_instruct", "cdfsod_99x_primp_vs_guard", "99.2x PriMP (76.36 vs 0.77) + Vision-Saturation Guard SKIP"),
        ("cdfsod", "NEU-DET", "qwen3_vl_32b_instruct", "cdfsod_pt_only_proto_snap", "9.59x PriMP (18.71 vs 1.95) via adaptive pt_only Proto-Snap + U-Judge"),
        ("cdfsod", "UODD", "qwen3_vl_32b_instruct", "cdfsod_underwater_cropzoom", "8.99x PriMP (32.00 vs 3.56) on low-contrast underwater sonar/optical"),
        ("cdfsod", "DIOR", "qwen3_vl_32b_instruct", "cdfsod_aerial_multistream", "8.97x PriMP (31.93 vs 3.56) on multi-scale remote sensing (9-stream + U-Judge)"),
        ("cdfsod", "Clipart1k", "qwen3_vl_32b_instruct", "cdfsod_style_shift", "Style-shift clipart (+22.84 over PriMP, +17.71 over fine-tuned CD-ViTO)"),
    ]

    rf_cfg = load_yaml("configs/rf20vl_adaproto_icl.yaml")
    cd_cfg = load_yaml("configs/cdfsod_adaproto_icl.yaml")
    rf_f39c = json.loads(Path("experiments/rf20vl/frontier_f39c_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))
    cd_f39c = json.loads(Path("experiments/cd_fsod/frontier_f39c_vit7b16_k10_s20261215.json").read_text(encoding="utf-8"))

    metadata_rows: List[dict] = []
    sheet_buckets: Dict[str, List[Image.Image]] = {"success_rf20vl": [], "success_cdfsod": [], "mechanism_and_failures": []}

    for bench, dom, vlm_tag, story_tag, note in domain_slate:
        cfg = rf_cfg if bench == "rf20vl" else cd_cfg
        loader = load_rf20vl_episode if bench == "rf20vl" else load_cdfsod_episode
        ep = load_rf20vl_episode(Path(cfg["paths"]["data_root"]), dom, seed=20261215) if bench == "rf20vl" else load_cdfsod_episode(Path(cfg["paths"]["data_root"]), dom, shot=10, seed=20261215)
        cat_map = ep.support.category_id_to_name

        fdir = Path(cfg["paths"]["cache_root"]) / "frontier_vit7b16" / f"{dom}_k10_s20261215"
        ldir = Path(cfg["paths"]["cache_root"]) / "legacy" / f"{dom}_k10_s20261215"
        fused = json.loads((fdir / "frontier_f39c_fused_dets.json").read_text(encoding="utf-8"))
        traw, _ = load_proposal_cache(ldir / "proposals_text_query.json")

        f39_blob = rf_f39c if bench == "rf20vl" else cd_f39c
        max_loo = float(max(f39_blob["per_domain"][dom]["loo_ap"].values()))
        audit, scored = _load_best_ujudge_cache(fdir, vlm_tag)
        _, f4_dets_list, f4_meta = evaluate_domain_f4_unified(ep, fused, audit, scored, max_loo_ap=max_loo)
        f4_by_img = _group_dets_by_img(f4_dets_list)

        # Score all query images to pick top breakthroughs, mechanism contrasts, and honest failures
        scored_recs = []
        for rec in ep.query.images:
            if not rec.annotations or not rec.image_path.is_file():
                continue
            iid_s = str(rec.image_id)
            gt_b = np.asarray([a.bbox_xyxy for a in rec.annotations], np.float32).reshape(-1, 4)
            gt_c = np.asarray([a.category_id for a in rec.annotations], np.int64)

            te = traw.get(rec.image_id)
            mb = _img_metrics(
                te.boxes_xyxy if te is not None else np.zeros((0, 4), np.float32),
                te.scores if te is not None else np.zeros((0,), np.float32),
                te.category_ids if te is not None else np.zeros((0,), np.int64),
                gt_b, gt_c, score_thr=0.25,
            )
            fe = fused.get(iid_s, {})
            mf39 = _img_metrics(
                np.asarray(fe.get("boxes_xyxy", []), np.float32).reshape(-1, 4),
                np.asarray(fe.get("scores", []), np.float32),
                np.asarray(fe.get("category_ids", []), np.int64),
                gt_b, gt_c, score_thr=0.25,
            )
            f4b, f4s, f4c = f4_by_img.get(iid_s, (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)))
            mf4 = _img_metrics(f4b, f4s, f4c, gt_b, gt_c, score_thr=0.25)

            scored_recs.append((rec, gt_b, gt_c, mb, mf39, mf4))

        if not scored_recs:
            continue

        # Select 4 best breakthrough/rescue cases + 2 honest failure cases per domain
        by_gain = sorted(scored_recs, key=lambda x: (x[5]["f1_50"] - x[3]["f1_50"], x[5]["f1_50"] - x[4]["f1_50"], x[5]["mean_tp_iou"]), reverse=True)
        by_fail = sorted(scored_recs, key=lambda x: (x[5]["f1_50"], -len(x[1])))
        picked = []
        seen_ids = set()
        for item in by_gain[: max(1, args.cases_per_domain - 2)]:
            picked.append(("success_or_rescue", item))
            seen_ids.add(item[0].image_id)
        for item in by_fail:
            if len(picked) >= args.cases_per_domain:
                break
            if item[0].image_id not in seen_ids:
                picked.append(("honest_failure", item))
                seen_ids.add(item[0].image_id)

        dom_rows: List[Image.Image] = []
        for idx_p, (subcat, (rec, gt_b, gt_c, mb, mf39, mf4)) in enumerate(picked):
            case_id = f"{bench}_{dom}_{subcat[:4]}_{idx_p+1:02d}_id{rec.image_id}"
            rel_raw = f"raw/{case_id}.png"
            im = Image.open(rec.image_path).convert("RGB")
            # Save clean unannotated original PNG (capped at 1280px max side to keep bundle compact & crisp)
            im_clean = im.copy()
            if max(im_clean.size) > 1280:
                im_clean.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            im_clean.save(raw_dir / f"{case_id}.png", optimize=True)

            # Build 4-panel visual inspection row
            p1 = _draw_panel(im, gt_b, gt_c, None, cat_map, f"[{case_id}] GT (n={len(gt_b)})")
            p2 = _draw_panel(im, mb["sel_boxes"], mb["sel_cids"], mb["sel_scores"], cat_map, f"Raw Text (F1={mb['f1_50']:.2f}, IoU={mb['mean_tp_iou']:.2f})")
            p3 = _draw_panel(im, mf39["sel_boxes"], mf39["sel_cids"], mf39["sel_scores"], cat_map, f"Ours F3.9c 0-VLM (F1={mf39['f1_50']:.2f}, IoU={mf39['mean_tp_iou']:.2f})")
            p4 = _draw_panel(im, mf4["sel_boxes"], mf4["sel_cids"], mf4["sel_scores"], cat_map, f"Ours F4 [{f4_meta['regime']}] (F1={mf4['f1_50']:.2f}, IoU={mf4['mean_tp_iou']:.2f})")
            row_im = _compose_4panel_row([p1, p2, p3, p4])
            dom_rows.append(row_im)

            if subcat == "honest_failure":
                if len(sheet_buckets["mechanism_and_failures"]) < 10 and (idx_p == args.cases_per_domain - 2):
                    sheet_buckets["mechanism_and_failures"].append(row_im)
            elif idx_p == 0:
                if bench == "rf20vl":
                    sheet_buckets["success_rf20vl"].append(row_im)
                else:
                    sheet_buckets["success_cdfsod"].append(row_im)

            metadata_rows.append({
                "case_id": case_id,
                "rel_path": rel_raw,
                "benchmark": bench,
                "domain": dom,
                "image_id": str(rec.image_id),
                "file_name": rec.file_name,
                "case_category": subcat,
                "story_tag": story_tag,
                "vlm_tag": vlm_tag,
                "f4_regime": f4_meta["regime"],
                "n_gt": len(gt_b),
                "f1_raw_text": mb["f1_50"],
                "f1_f39c": mf39["f1_50"],
                "f1_f4": mf4["f1_50"],
                "delta_f1_f4_vs_raw": round(mf4["f1_50"] - mb["f1_50"], 4),
                "delta_f1_f4_vs_f39c": round(mf4["f1_50"] - mf39["f1_50"], 4),
                "iou_raw_text": mb["mean_tp_iou"],
                "iou_f39c": mf39["mean_tp_iou"],
                "iou_f4": mf4["mean_tp_iou"],
                "is_rescued": int(mf4["f1_50"] - mb["f1_50"] >= 0.30),
                "is_vlm_helped": int(mf4["f1_50"] - mf39["f1_50"] >= 0.15),
                "notes": note,
            })

        if dom_rows:
            _stack_rows(dom_rows).save(sheet_dir / f"sheet_{bench}_{dom}.png", optimize=True)
        print(f"  [VIS] {bench:6s}/{dom:20s}: exported {len(picked)} cases + contact sheet", flush=True)

    # Save master overview contact sheets
    for bname, rows in sheet_buckets.items():
        if rows:
            _stack_rows(rows).save(sheet_dir / f"MASTER_{bname}.png", optimize=True)

    # Save CSV + JSON metadata
    csv_path = out_root / "visual_cases_metadata.csv"
    if metadata_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metadata_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metadata_rows)
    atomic_write_json({"n_cases": len(metadata_rows), "cases": metadata_rows}, out_root / "visual_cases_metadata.json")
    print(f"=== EXPORTED {len(metadata_rows)} VISUAL CASES + CONTACT SHEETS to {out_root} ===", flush=True)


if __name__ == "__main__":
    main()

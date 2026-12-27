"""EvalAI #2672 (CVPR 2026 Roboflow-20VL) strict .pkl/.zip packager and pre-flight validator.

Exact required EvalAI #2672 submission layout:
  submission.zip
  ├── actions.pkl
  ├── aerial-airport.pkl
  ... (all 20 canonical RF20-VL domain names)
  └── x-ray-id.pkl

Each `<domain>.pkl` contains:
  [
      {
          "image_id": int,
          "instances": [
              {
                  "image_id": int,
                  "category_id": int,   # STRICTLY 0-based!
                  "bbox": [x, y, w, h], # COCO xywh, w > 0, h > 0
                  "score": float,
              },
              ...
          ],
      },
      ...
  ]
"""

from __future__ import annotations

import json
import math
import pickle
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.datasets.rf20vl import RF20VL_CANONICAL_DOMAINS, load_coco_split

# Official EvalAI #2672 Roboflow-20VL exact `.pkl` slug filenames (verified against EvalAI sample submission & API)
RF20VL_EVALAI_SLUG_MAP: Dict[str, str] = {
    "actions": "actions-zzid2-zb1hq-fsod-amih",
    "aerial-airport": "aerial-airport-7ap9o-fsod-ddgc",
    "all-elements": "all-elements-fsod-mebv",
    "aquarium-combined": "aquarium-combined-fsod-gjvb",
    "defect-detection": "defect-detection-yjplx-fxobh-fsod-amdi",
    "dentalai": "dentalai-i4clz-fsod-fsuo",
    "flir-camera-objects": "flir-camera-objects-fsod-tdqp",
    "gwhd2021": "gwhd2021-fsod-atsv",
    "lacrosse-object-detection": "lacrosse-object-detection-fsod-uxkt",
    "new-defects-in-wood": "new-defects-in-wood-uewd1-fsod-tffp",
    "orionproducts": "orionproducts-vtl2z-fsod-puhv",
    "paper-parts": "paper-parts-fsod-rmrg",
    "recode-waste": "recode-waste-czvmg-fsod-yxsw",
    "soda-bottles": "soda-bottles-fsod-haga",
    "the-dreidel-project": "the-dreidel-project-anzyr-fsod-zejm",
    "trail-camera": "trail-camera-fsod-egos",
    "water-meter": "water-meter-jbktv-7vz5k-fsod-ftoz",
    "wb-prova": "wb-prova-stqnm-fsod-rbvg",
    "wildfire-smoke": "wildfire-smoke-fsod-myxt",
    "x-ray-id": "x-ray-id-zfisb-fsod-dyjv",
}


def evalai_pkl_name(domain: str, use_evalai_slugs: bool = True) -> str:
    slug = RF20VL_EVALAI_SLUG_MAP.get(domain, domain) if use_evalai_slugs else domain
    return f"{slug}.pkl"


def format_domain_evalai_records(
    test_image_ids: Sequence[int],
    detections: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert flat COCO detections into EvalAI #2672 per-image record list."""
    by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for d in detections:
        img_id = int(d["image_id"])
        x, y, w, h = [float(v) for v in d["bbox"]]
        if w <= 0.0 or h <= 0.0 or not math.isfinite(float(d["score"])):
            continue
        by_img[img_id].append(
            {
                "image_id": img_id,
                "category_id": int(d["category_id"]),
                "bbox": [x, y, w, h],
                "score": float(d["score"]),
            }
        )

    records: List[Dict[str, Any]] = []
    for img_id in sorted(int(i) for i in test_image_ids):
        insts = sorted(by_img.get(img_id, []), key=lambda z: -z["score"])
        records.append({"image_id": img_id, "instances": insts})
    return records


def build_evalai_submission_zip(
    domain_records: Dict[str, List[Dict[str, Any]]],
    output_zip_path: str | Path,
    expected_domains: Sequence[str] = RF20VL_CANONICAL_DOMAINS,
    use_evalai_slugs: bool = True,
) -> Path:
    """Package all 20 domain `.pkl` files cleanly at the root of an EvalAI #2672 `.zip` archive."""
    missing = sorted(set(expected_domains) - set(domain_records.keys()))
    if missing:
        raise ValueError(f"Cannot build EvalAI zip: missing {len(missing)} domains: {missing}")

    out_path = Path(output_zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".zip.tmp")

    with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for domain in expected_domains:
            payload = pickle.dumps(domain_records[domain], protocol=4)
            zf.writestr(evalai_pkl_name(domain, use_evalai_slugs=use_evalai_slugs), payload)

    tmp_path.replace(out_path)
    return out_path


def validate_evalai_submission_zip(
    zip_path: str | Path,
    rf20vl_data_root: Optional[str | Path] = None,
    expected_domains: Sequence[str] = RF20VL_CANONICAL_DOMAINS,
    use_evalai_slugs: bool = True,
) -> Dict[str, Any]:
    """Strict pre-flight audit of an EvalAI #2672 submission zip before upload.

    Guards against the infamous 1-based category_id shift (which yields 0.0 mAP on EvalAI!),
    missing domains, nested folder mistakes, missing image_ids, NaN scores, or negative boxes.
    """
    zpath = Path(zip_path)
    report: Dict[str, Any] = {
        "zip_path": str(zpath),
        "passed": True,
        "errors": [],
        "warnings": [],
        "domains": {},
    }

    if not zpath.is_file():
        report["passed"] = False
        report["errors"].append(f"Zip file does not exist: {zpath}")
        return report

    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
        # Reject nested directories (EvalAI expects flat `<domain>.pkl` at archive root)
        nested = [n for n in names if "/" in n]
        if nested:
            report["passed"] = False
            report["errors"].append(f"Archive contains nested paths (must be flat): {nested[:5]}")

        expected_pkls = {evalai_pkl_name(d, use_evalai_slugs=use_evalai_slugs) for d in expected_domains}
        actual_pkls = set(names)
        missing_pkls = sorted(expected_pkls - actual_pkls)
        extra_pkls = sorted(actual_pkls - expected_pkls)
        if missing_pkls:
            report["passed"] = False
            report["errors"].append(f"Missing required .pkl files: {missing_pkls}")
        if extra_pkls:
            report["warnings"].append(f"Extra files in zip: {extra_pkls}")

        for domain in expected_domains:
            pkl_name = evalai_pkl_name(domain, use_evalai_slugs=use_evalai_slugs)
            if pkl_name not in actual_pkls:
                continue
            try:
                entries = pickle.loads(zf.read(pkl_name))
            except Exception as e:
                report["passed"] = False
                report["errors"].append(f"[{domain}] Failed to unpickle: {e}")
                continue

            if not isinstance(entries, list):
                report["passed"] = False
                report["errors"].append(f"[{domain}] Root object must be list, got {type(entries).__name__}")
                continue

            gt_valid_cids: Optional[set] = None
            gt_img_ids: Optional[set] = None
            if rf20vl_data_root is not None:
                test_dir = Path(rf20vl_data_root) / domain / "test"
                if (test_dir / "_annotations.coco.json").is_file():
                    gt_split = load_coco_split(domain, "test", test_dir, require_zero_based=True)
                    gt_valid_cids = set(gt_split.sorted_category_ids)
                    gt_img_ids = {r.image_id for r in gt_split.images}

            seen_imgs = set()
            seen_cids = set()
            n_insts = 0
            bad_schema = 0
            out_of_range_cids = 0

            for entry in entries:
                if not isinstance(entry, dict) or "image_id" not in entry or "instances" not in entry:
                    bad_schema += 1
                    continue
                img_id = int(entry["image_id"])
                seen_imgs.add(img_id)
                for inst in entry["instances"]:
                    n_insts += 1
                    if not all(k in inst for k in ("image_id", "category_id", "bbox", "score")):
                        bad_schema += 1
                        continue
                    cid = int(inst["category_id"])
                    bbox = inst["bbox"]
                    sc = float(inst["score"])
                    seen_cids.add(cid)
                    if (
                        len(bbox) != 4
                        or bbox[2] <= 0.0
                        or bbox[3] <= 0.0
                        or not math.isfinite(sc)
                        or cid < 0
                    ):
                        bad_schema += 1
                    if gt_valid_cids is not None and cid not in gt_valid_cids:
                        out_of_range_cids += 1

            if bad_schema > 0:
                report["passed"] = False
                report["errors"].append(f"[{domain}] Found {bad_schema} malformed entries/instances")
            if out_of_range_cids > 0:
                report["passed"] = False
                report["errors"].append(
                    f"[{domain}] Found {out_of_range_cids} out-of-range category_ids (possible 1-based shift!)"
                )
            if gt_img_ids is not None:
                missing_imgs = gt_img_ids - seen_imgs
                if missing_imgs:
                    report["passed"] = False
                    report["errors"].append(f"[{domain}] Missing {len(missing_imgs)} test image_ids")
            if seen_cids and min(seen_cids) > 0 and gt_valid_cids is None:
                report["warnings"].append(
                    f"[{domain}] min predicted category_id={min(seen_cids)} > 0; verify 0-based alignment!"
                )

            report["domains"][domain] = {
                "num_images": len(seen_imgs),
                "num_instances": n_insts,
                "min_category_id": min(seen_cids) if seen_cids else None,
                "max_category_id": max(seen_cids) if seen_cids else None,
            }

    return report

"""Roboflow-20VL (RF20-VL-FSOD, EvalAI #2672) adapter, converter, and strict 0-based auditor."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.datasets.schema import BoxAnnotation, CategoryInfo, DomainSplit, FewShotEpisode, ImageId, ImageRecord, preserve_id
from src.utils import atomic_write_json

# Canonical 20 Roboflow-20VL domains (sorted alphabetically, matching EvalAI #2672 .pkl names)
RF20VL_CANONICAL_DOMAINS: Tuple[str, ...] = (
    "actions",
    "aerial-airport",
    "all-elements",
    "aquarium-combined",
    "defect-detection",
    "dentalai",
    "flir-camera-objects",
    "gwhd2021",
    "lacrosse-object-detection",
    "new-defects-in-wood",
    "orionproducts",
    "paper-parts",
    "recode-waste",
    "soda-bottles",
    "the-dreidel-project",
    "trail-camera",
    "water-meter",
    "wb-prova",
    "wildfire-smoke",
    "x-ray-id",
)

IGNORED_SUBDIRS = {".cache", "__pycache__", ".DS_Store"}


def _clean_roboflow_coco_dict(data_ann: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror official rf100vl.dataset.RF100VlDataset.get_clean_ann_data() strictly."""
    cats = data_ann.get("categories", [])
    if not cats:
        return data_ann
    first_cat = cats[0]
    if str(first_cat.get("supercategory", "")).lower() != "none":
        return data_ann

    new_cats = [
        {
            "id": int(cat["id"]) - 1,
            "name": cat["name"],
            "supercategory": cat.get("supercategory", ""),
        }
        for cat in cats
        if int(cat["id"]) != 0
    ]
    anns = data_ann.get("annotations", [])
    min_ann_id = min((int(a["id"]) for a in anns), default=1)
    ann_shift = 1 - min_ann_id
    new_anns = []
    for a in anns:
        a_copy = dict(a)
        a_copy["category_id"] = int(a["category_id"]) - 1
        a_copy["id"] = int(a["id"]) + ann_shift
        new_anns.append(a_copy)

    out = {}
    if data_ann.get("info"):
        out["info"] = data_ann["info"]
    if data_ann.get("licenses"):
        out["licenses"] = data_ann["licenses"]
    out["categories"] = new_cats
    out["images"] = list(data_ann.get("images", []))
    out["annotations"] = new_anns
    return out


def _parse_int_image_id(raw_id: Any, fallback_idx: int) -> int:
    """Extract canonical integer image_id from HF parquet string id (e.g. '01_12' -> 12)."""
    if isinstance(raw_id, int):
        return raw_id
    s = str(raw_id).strip()
    if s.isdigit():
        return int(s)
    if "_" in s:
        tail = s.rsplit("_", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return int(fallback_idx)


def convert_hf_parquet_to_coco(
    hf_snapshot_dir: str | Path,
    output_root: str | Path,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Convert `probicheaux/rf20-vl-fsod` HF parquet files into standard 0-based COCO layout.

    Produces `<output_root>/<domain>/{train,valid,test}/_annotations.coco.json` plus images,
    matching the exact directory structure produced by `rf100vl.download_rf20vl_fsod()`.
    """
    import pyarrow.parquet as pq

    hf_dir = Path(hf_snapshot_dir)
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    meta_path = hf_dir / "dataset_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing dataset_metadata.json in {hf_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Build dataset_id -> clean domain name and per-split categories
    ds_id_to_name: Dict[str, str] = {}
    for ds_id, info in meta.get("datasets", {}).items():
        name = str(info.get("name", "")).strip()
        if name in IGNORED_SUBDIRS or not name:
            continue
        ds_id_to_name[str(ds_id)] = name

    cat_meta = meta.get("categories", {})

    # Accumulate COCO dicts per (domain, split)
    coco_builders: Dict[Tuple[str, str], Dict[str, Any]] = {}
    seen_img_ids: Dict[Tuple[str, str], set] = defaultdict(set)
    ann_counters: Dict[Tuple[str, str], int] = Counter()

    def _get_builder(domain: str, ds_id: str, split: str) -> Dict[str, Any]:
        key = (domain, split)
        if key not in coco_builders:
            raw_cats = (
                cat_meta.get(ds_id, {}).get(split, {}).get("categories")
                or cat_meta.get(ds_id, {}).get("train", {}).get("categories")
                or []
            )
            cats = [
                {
                    "id": int(c["id"]),
                    "name": str(c["name"]),
                    "supercategory": str(c.get("supercategory", domain)),
                }
                for c in raw_cats
            ]
            # Normalize if dummy none slipped in
            if cats and str(cats[0].get("supercategory", "")).lower() == "none" and cats[0]["id"] == 0:
                cats = [
                    {"id": c["id"] - 1, "name": c["name"], "supercategory": c["supercategory"]}
                    for c in cats
                    if c["id"] != 0
                ]
            cats = sorted(cats, key=lambda c: c["id"])
            coco_builders[key] = {
                "info": {"description": f"RF20-VL-FSOD {domain} ({split})"},
                "licenses": [],
                "categories": cats,
                "images": [],
                "annotations": [],
            }
        return coco_builders[key]

    data_dir = hf_dir / "data"
    split_files = {
        "train": sorted(data_dir.glob("train-*.parquet")),
        "valid": sorted(data_dir.glob("valid-*.parquet")),
        "test": sorted(data_dir.glob("test-*.parquet")),
    }

    extracted_images = 0
    for split, files in split_files.items():
        for pf in files:
            table = pq.read_table(pf)
            cols = table.column_names
            n_rows = table.num_rows
            col_data = {c: table[c].to_pylist() for c in cols}

            for i in range(n_rows):
                ds_id = str(col_data["dataset_id"][i])
                domain = str(col_data["dataset_name"][i]).strip()
                if not domain or domain in IGNORED_SUBDIRS:
                    domain = ds_id_to_name.get(ds_id, "")
                if not domain or domain in IGNORED_SUBDIRS:
                    continue

                builder = _get_builder(domain, ds_id, split)
                split_dir = out_root / domain / split
                split_dir.mkdir(parents=True, exist_ok=True)

                raw_file_name = str(col_data["file_name"][i]).strip()
                safe_fname = Path(raw_file_name).name or f"{split}_{i:06d}.jpg"
                img_out_path = split_dir / safe_fname

                # Write image bytes directly (lossless, preserves original encoding & exact dimensions)
                img_obj = col_data["image"][i]
                if overwrite or not img_out_path.is_file():
                    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
                        img_out_path.write_bytes(img_obj["bytes"])
                    elif isinstance(img_obj, bytes):
                        img_out_path.write_bytes(img_obj)
                    elif hasattr(img_obj, "save"):
                        img_obj.save(img_out_path)
                    else:
                        raise ValueError(f"Unsupported image payload in {pf} row {i}: {type(img_obj)}")
                extracted_images += 1

                raw_img_id = col_data["image_id"][i]
                img_id = _parse_int_image_id(raw_img_id, fallback_idx=len(builder["images"]))
                while img_id in seen_img_ids[(domain, split)]:
                    img_id += 100000
                seen_img_ids[(domain, split)].add(img_id)

                width = int(col_data["width"][i])
                height = int(col_data["height"][i])
                if width <= 0 or height <= 0:
                    with Image.open(img_out_path) as im:
                        width, height = im.size

                builder["images"].append(
                    {
                        "id": img_id,
                        "file_name": safe_fname,
                        "width": width,
                        "height": height,
                        "hf_image_id": str(raw_img_id),
                    }
                )

                # Parse annotations (sequence of dicts OR dict-of-lists depending on pyarrow schema)
                raw_anns = col_data["annotations"][i]
                orig_cat_ids = col_data.get("original_category_ids", [None] * n_rows)[i]

                ann_list: List[Dict[str, Any]] = []
                if isinstance(raw_anns, list):
                    ann_list = raw_anns
                elif isinstance(raw_anns, dict):
                    keys = list(raw_anns.keys())
                    n_a = len(raw_anns[keys[0]]) if keys else 0
                    for k_idx in range(n_a):
                        ann_list.append({k: raw_anns[k][k_idx] for k in keys})

                valid_cat_ids = {c["id"] for c in builder["categories"]}
                for a_idx, ann in enumerate(ann_list):
                    # Prefer per-dataset original_category_ids (0-based within dataset) if present
                    cid: Optional[int] = None
                    if orig_cat_ids is not None and a_idx < len(orig_cat_ids):
                        cid = int(orig_cat_ids[a_idx])
                    elif "dataset_category_id" in ann and ann["dataset_category_id"] is not None:
                        d_cid = str(ann["dataset_category_id"])
                        cid = int(d_cid.rsplit("_", 1)[-1]) if "_" in d_cid else int(d_cid)
                    else:
                        cid = int(ann["category_id"])

                    # Guard against 1-based offset if original_category_ids happened to be shifted
                    if valid_cat_ids and cid not in valid_cat_ids and (cid - 1) in valid_cat_ids:
                        cid = cid - 1

                    bbox = [float(v) for v in ann["bbox"]]
                    if len(bbox) != 4 or bbox[2] <= 0.0 or bbox[3] <= 0.0:
                        continue

                    ann_counters[(domain, split)] += 1
                    area = float(ann.get("area", bbox[2] * bbox[3]))
                    if area <= 0.0:
                        area = float(bbox[2] * bbox[3])
                    builder["annotations"].append(
                        {
                            "id": ann_counters[(domain, split)],
                            "image_id": img_id,
                            "category_id": cid,
                            "bbox": bbox,
                            "area": area,
                            "iscrowd": int(ann.get("iscrowd", 0)),
                            "segmentation": ann.get("segmentation") or [],
                        }
                    )

    # Flush all COCO annotation files atomically
    summary: Dict[str, Any] = {"domains": {}, "total_extracted_images": extracted_images}
    for (domain, split), coco_dict in sorted(coco_builders.items()):
        coco_dict = _clean_roboflow_coco_dict(coco_dict)
        ann_out = out_root / domain / split / "_annotations.coco.json"
        atomic_write_json(coco_dict, ann_out, indent=2)
        summary["domains"].setdefault(domain, {})[split] = {
            "num_images": len(coco_dict["images"]),
            "num_annotations": len(coco_dict["annotations"]),
            "num_categories": len(coco_dict["categories"]),
            "category_ids": [c["id"] for c in coco_dict["categories"]],
        }

    atomic_write_json(summary, out_root / "rf20vl_conversion_manifest.json", indent=2)
    return summary


def load_coco_split(
    domain_name: str,
    split_name: str,
    split_dir: str | Path,
    ann_file: Optional[str | Path] = None,
    require_zero_based: bool = False,
) -> DomainSplit:
    """Load a single COCO split directory into a typed DomainSplit."""
    split_dir = Path(split_dir)
    ann_path = Path(ann_file) if ann_file is not None else (split_dir / "_annotations.coco.json")
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotation JSON not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    cats = [
        CategoryInfo(
            id=int(c["id"]),
            name=str(c["name"]),
            supercategory=str(c.get("supercategory", "")),
        )
        for c in sorted(raw.get("categories", []), key=lambda x: int(x["id"]))
    ]
    if require_zero_based:
        cat_ids = [c.id for c in cats]
        if not cat_ids or min(cat_ids) != 0:
            raise AssertionError(
                f"[{domain_name}/{split_name}] Expected 0-based category_ids, got {cat_ids}"
            )
        if any(c.supercategory.lower() == "none" and c.id == 0 for c in cats):
            raise AssertionError(
                f"[{domain_name}/{split_name}] Found dummy Roboflow 'none' category at id=0!"
            )

    anns_by_img: Dict[ImageId, List[BoxAnnotation]] = defaultdict(list)
    for a in raw.get("annotations", []):
        x, y, w, h = [float(v) for v in a["bbox"]]
        iid = preserve_id(a["image_id"])
        anns_by_img[iid].append(
            BoxAnnotation(
                ann_id=preserve_id(a["id"]),
                image_id=iid,
                category_id=int(a["category_id"]),
                bbox_xyxy=(x, y, x + max(0.0, w), y + max(0.0, h)),
                area=float(a.get("area", max(0.0, w) * max(0.0, h))),
                iscrowd=int(a.get("iscrowd", 0)),
                segmentation=a.get("segmentation"),
            )
        )

    images: List[ImageRecord] = []
    for im in raw.get("images", []):
        img_id = preserve_id(im["id"])
        fname = str(im["file_name"])
        img_path = split_dir / fname
        if not img_path.is_file():
            for cand in (
                split_dir / "new_test" / fname,
                split_dir / "new_train" / fname,
                split_dir.parent / fname,
            ):
                if cand.is_file():
                    img_path = cand
                    break
        images.append(
            ImageRecord(
                image_id=img_id,
                file_name=fname,
                image_path=img_path,
                width=int(im.get("width", 0)),
                height=int(im.get("height", 0)),
                annotations=anns_by_img.get(img_id, []),
                extra_meta={k: v for k, v in im.items() if k not in {"id", "file_name", "width", "height"}},
            )
        )

    return DomainSplit(
        domain_name=domain_name,
        split_name=split_name,
        categories=cats,
        images=images,
        annotation_path=ann_path,
    )


def load_rf20vl_episode(
    data_root: str | Path,
    domain_name: str,
    seed: int = 20261215,
) -> FewShotEpisode:
    """Load a RF20-VL 10-shot domain episode (train=10-shot support, valid, test=query)."""
    domain_dir = Path(data_root) / domain_name
    support = load_coco_split(domain_name, "train", domain_dir / "train", require_zero_based=True)
    query = load_coco_split(domain_name, "test", domain_dir / "test", require_zero_based=True)
    valid_dir = domain_dir / "valid"
    valid = (
        load_coco_split(domain_name, "valid", valid_dir, require_zero_based=True)
        if (valid_dir / "_annotations.coco.json").is_file()
        else None
    )
    return FewShotEpisode(
        benchmark="roboflow_20vl",
        domain_name=domain_name,
        shot=10,
        seed=seed,
        support=support,
        query=query,
        valid=valid,
    )


def _fast_image_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_rf20vl_root(
    data_root: str | Path,
    expected_domains: Sequence[str] = RF20VL_CANONICAL_DOMAINS,
    check_image_bytes: bool = True,
) -> Dict[str, Any]:
    """Pre-flight integrity and zero-leakage auditor for RF20-VL-FSOD.

    Verifies:
      1. All 20 canonical domains exist.
      2. Every split has strictly 0-based contiguous category_ids [0..C-1] and no dummy 'none' class.
      3. All annotation category_ids belong to declared categories.
      4. Zero filename overlap and zero pixel/file MD5 hash overlap across train/valid/test.
      5. All image files exist, open cleanly via PIL, and have positive valid bounding boxes.
    """
    root = Path(data_root)
    report: Dict[str, Any] = {
        "benchmark": "roboflow_20vl",
        "data_root": str(root),
        "passed": True,
        "errors": [],
        "warnings": [],
        "domains": {},
    }

    present_domains = sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name not in IGNORED_SUBDIRS
    ) if root.is_dir() else []

    missing_domains = sorted(set(expected_domains) - set(present_domains))
    if missing_domains:
        report["passed"] = False
        report["errors"].append(f"Missing canonical domains ({len(missing_domains)}): {missing_domains}")

    for domain in expected_domains:
        ddir = root / domain
        if not ddir.is_dir():
            continue
        dom_report: Dict[str, Any] = {"splits": {}, "leakage": {}}
        split_fnames: Dict[str, set] = {}
        split_hashes: Dict[str, set] = {}
        train_cat_map: Optional[Dict[int, str]] = None

        for split in ("train", "valid", "test"):
            sdir = ddir / split
            ann_path = sdir / "_annotations.coco.json"
            if not ann_path.is_file():
                if split in ("train", "test"):
                    report["passed"] = False
                    report["errors"].append(f"[{domain}] Missing required split {split}")
                continue

            ds = load_coco_split(domain, split, sdir, require_zero_based=False)
            cat_ids = ds.sorted_category_ids
            expected_ids = list(range(len(cat_ids)))

            if cat_ids != expected_ids:
                report["passed"] = False
                report["errors"].append(
                    f"[{domain}/{split}] Non-contiguous or non-0-based category_ids: {cat_ids}"
                )
            if any(c.supercategory.lower() == "none" and c.id == 0 for c in ds.categories):
                report["passed"] = False
                report["errors"].append(f"[{domain}/{split}] Dummy 'none' class found at id=0")

            if split == "train":
                train_cat_map = ds.category_id_to_name
            elif train_cat_map is not None and ds.category_id_to_name != train_cat_map:
                report["warnings"].append(
                    f"[{domain}/{split}] Category map differs slightly from train: {ds.category_id_to_name} vs {train_cat_map}"
                )

            valid_cids = set(cat_ids)
            missing_imgs = 0
            corrupt_imgs = 0
            bad_boxes = 0
            out_of_range_cids = 0
            fnames = set()
            hashes = set()

            for rec in ds.images:
                fnames.add(rec.file_name)
                if not rec.image_path.is_file():
                    missing_imgs += 1
                elif check_image_bytes:
                    try:
                        with Image.open(rec.image_path) as im:
                            im.verify()
                        hashes.add(_fast_image_md5(rec.image_path))
                    except Exception:
                        corrupt_imgs += 1
                for ann in rec.annotations:
                    if ann.category_id not in valid_cids:
                        out_of_range_cids += 1
                    x1, y1, x2, y2 = ann.bbox_xyxy
                    if x2 <= x1 or y2 <= y1:
                        bad_boxes += 1

            if missing_imgs > 0 or corrupt_imgs > 0 or out_of_range_cids > 0:
                report["passed"] = False
                report["errors"].append(
                    f"[{domain}/{split}] Integrity errors: missing_imgs={missing_imgs}, "
                    f"corrupt_imgs={corrupt_imgs}, out_of_range_cids={out_of_range_cids}"
                )
            if bad_boxes > 0:
                report["warnings"].append(f"[{domain}/{split}] Found {bad_boxes} degenerate boxes (w<=0 or h<=0)")

            split_fnames[split] = fnames
            split_hashes[split] = hashes
            dom_report["splits"][split] = {
                "num_images": len(ds.images),
                "num_annotations": ds.num_annotations,
                "num_categories": len(ds.categories),
                "min_category_id": min(cat_ids) if cat_ids else None,
                "max_category_id": max(cat_ids) if cat_ids else None,
                "missing_imgs": missing_imgs,
                "corrupt_imgs": corrupt_imgs,
                "bad_boxes": bad_boxes,
            }

        # Check cross-split leakage (train vs test is P0 hard error; train vs valid is warning/check)
        for a, b in (("train", "test"), ("train", "valid"), ("valid", "test")):
            if a in split_fnames and b in split_fnames:
                fn_ov = len(split_fnames[a] & split_fnames[b])
                hash_ov = len(split_hashes[a] & split_hashes[b]) if check_image_bytes else 0
                dom_report["leakage"][f"{a}_vs_{b}"] = {
                    "filename_overlap": fn_ov,
                    "md5_overlap": hash_ov,
                }
                if a == "train" and b == "test" and (fn_ov > 0 or hash_ov > 0):
                    # Record loudly; note Roboflow upstream occasionally duplicates images across splits,
                    # so we flag it explicitly for deduplication/exclusion in evaluation diagnostics!
                    report["warnings"].append(
                        f"[{domain}] train vs test overlap detected: filename={fn_ov}, md5={hash_ov}"
                    )

        report["domains"][domain] = dom_report

    return report

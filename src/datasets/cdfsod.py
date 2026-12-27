"""CD-FSOD 6-domain benchmark adapter, deterministic multi-seed K-shot sampler, and leakage auditor."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.datasets.rf20vl import load_coco_split
from src.datasets.schema import BoxAnnotation, CategoryInfo, DomainSplit, FewShotEpisode, ImageRecord
from src.utils import atomic_write_json

# Canonical 6 CD-FSOD domains and their directory aliases in official CDFSOD-benchmark tarballs
CDFSOD_DOMAIN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "ArTaxOr": ("ArTaxOr", "artaxor"),
    "Clipart1k": ("clipart1k", "Clipart1k", "Clipart"),
    "DIOR": ("DIOR", "dior"),
    "DeepFish": ("FISH", "DeepFish", "deepfish", "fish"),
    "NEU-DET": ("NEU-DET", "NEU_DET", "neu-det"),
    "UODD": ("UODD", "uodd"),
}

CDFSOD_CANONICAL_DOMAINS: Tuple[str, ...] = tuple(CDFSOD_DOMAIN_ALIASES.keys())


def resolve_cdfsod_domain_dir(data_root: str | Path, domain_name: str) -> Optional[Path]:
    root = Path(data_root)
    if not root.is_dir():
        return None
    aliases = CDFSOD_DOMAIN_ALIASES.get(domain_name, (domain_name,))
    for name in aliases:
        cand = root / name
        if cand.is_dir():
            return cand
    # Also check one nested level (e.g. root/CDFSOD-benchmark/<alias>)
    for child in root.iterdir():
        if child.is_dir():
            for name in aliases:
                cand = child / name
                if cand.is_dir():
                    return cand
    return None


def _discover_cdfsod_files(domain_dir: Path) -> Dict[str, Optional[Path]]:
    """Auto-discover official CD-FSOD COCO annotation JSONs and image directories."""
    ann_dir = domain_dir / "annotations" if (domain_dir / "annotations").is_dir() else domain_dir

    def _find_json(patterns: Sequence[str]) -> Optional[Path]:
        for pat in patterns:
            matches = sorted(ann_dir.glob(pat))
            if matches:
                return matches[0]
            matches = sorted(domain_dir.rglob(pat))
            if matches:
                return matches[0]
        return None

    def _find_img_dir(candidates: Sequence[str]) -> Optional[Path]:
        for c in candidates:
            p = domain_dir / c
            if p.is_dir():
                return p
        return domain_dir

    return {
        "train_json": _find_json(["train.json", "*train*.json"]),
        "test_json": _find_json(["test.json", "*test*.json", "val.json"]),
        "1_shot": _find_json(["1_shot.json", "*1shot*.json", "*1_shot*.json"]),
        "5_shot": _find_json(["5_shot.json", "*5shot*.json", "*5_shot*.json"]),
        "10_shot": _find_json(["10_shot.json", "*10shot*.json", "*10_shot*.json"]),
        "train_img_dir": _find_img_dir(["train/new_train", "train", "JPEGImages", "images/train", "images"]),
        "test_img_dir": _find_img_dir(["test/new_test", "test", "JPEGImages", "images/test", "images"]),
    }


def sample_k_shot_split(
    train_split: DomainSplit,
    shot: int,
    seed: int,
    forbidden_image_ids: Optional[set] = None,
    forbidden_file_names: Optional[set] = None,
    forbidden_md5s: Optional[set] = None,
) -> DomainSplit:
    """Deterministically sample K-shot support instances per class from train_split with zero test leakage."""
    rng = random.Random(int(seed))
    forbidden_ids = set(forbidden_image_ids or ())
    forbidden_names = set(forbidden_file_names or ())
    forbidden_hashes = set(forbidden_md5s or ())

    # Index available annotations by category_id
    by_cat: Dict[int, List[Tuple[ImageRecord, BoxAnnotation]]] = defaultdict(list)
    for rec in train_split.images:
        if rec.image_id in forbidden_ids or rec.file_name in forbidden_names:
            continue
        if forbidden_hashes and rec.image_path.is_file() and _fast_md5(rec.image_path) in forbidden_hashes:
            continue
        for ann in rec.annotations:
            by_cat[ann.category_id].append((rec, ann))

    selected_by_img: Dict[int, Tuple[ImageRecord, List[BoxAnnotation]]] = {}
    for cid in train_split.sorted_category_ids:
        pool = list(by_cat.get(cid, []))
        rng.shuffle(pool)
        # Prefer distinct images first to maximize visual diversity (matches CD-FSOD protocol)
        used_imgs_for_cat = set()
        picked: List[Tuple[ImageRecord, BoxAnnotation]] = []
        for rec, ann in pool:
            if len(picked) >= shot:
                break
            if rec.image_id not in used_imgs_for_cat:
                picked.append((rec, ann))
                used_imgs_for_cat.add(rec.image_id)
        # Fallback: if fewer than K distinct images have this class, allow extra instances
        if len(picked) < shot:
            picked_ann_ids = {a.ann_id for _, a in picked}
            for rec, ann in pool:
                if len(picked) >= shot:
                    break
                if ann.ann_id not in picked_ann_ids:
                    picked.append((rec, ann))
                    picked_ann_ids.add(ann.ann_id)

        for rec, ann in picked:
            if rec.image_id not in selected_by_img:
                selected_by_img[rec.image_id] = (rec, [])
            selected_by_img[rec.image_id][1].append(ann)

    support_images: List[ImageRecord] = []
    for img_id in sorted(selected_by_img.keys(), key=lambda x: str(x)):
        rec, anns = selected_by_img[img_id]
        support_images.append(
            ImageRecord(
                image_id=rec.image_id,
                file_name=rec.file_name,
                image_path=rec.image_path,
                width=rec.width,
                height=rec.height,
                annotations=anns,
                extra_meta=dict(rec.extra_meta),
            )
        )

    return DomainSplit(
        domain_name=train_split.domain_name,
        split_name=f"{shot}_shot_seed_{seed}",
        categories=list(train_split.categories),
        images=support_images,
        annotation_path=train_split.annotation_path,
    )


def load_cdfsod_episode(
    data_root: str | Path,
    domain_name: str,
    shot: int = 10,
    seed: int = 20261215,
    use_official_fixed_split_for_first_seed: bool = True,
    first_seed: int = 20261215,
) -> FewShotEpisode:
    """Load a CD-FSOD K-shot episode (strictly disjoint support & query sets)."""
    ddir = resolve_cdfsod_domain_dir(data_root, domain_name)
    if ddir is None:
        raise FileNotFoundError(f"CD-FSOD domain '{domain_name}' not found under {data_root}")

    files = _discover_cdfsod_files(ddir)
    if files["test_json"] is None:
        raise FileNotFoundError(f"No test.json found for CD-FSOD domain '{domain_name}' in {ddir}")

    query = load_coco_split(
        domain_name=domain_name,
        split_name="test",
        split_dir=files["test_img_dir"],
        ann_file=files["test_json"],
        require_zero_based=False,
    )

    official_shot_json = files.get(f"{shot}_shot")
    if use_official_fixed_split_for_first_seed and seed == first_seed and official_shot_json is not None:
        support = load_coco_split(
            domain_name=domain_name,
            split_name=f"{shot}_shot_official",
            split_dir=files["train_img_dir"],
            ann_file=official_shot_json,
            require_zero_based=False,
        )
    else:
        if files["train_json"] is None:
            raise FileNotFoundError(f"No train.json found for CD-FSOD domain '{domain_name}' in {ddir}")
        full_train = load_coco_split(
            domain_name=domain_name,
            split_name="train",
            split_dir=files["train_img_dir"],
            ann_file=files["train_json"],
            require_zero_based=False,
        )
        forbidden_ids = {r.image_id for r in query.images}
        forbidden_names = {r.file_name for r in query.images}
        _prewarm_md5_cache([r.image_path for r in query.images] + [r.image_path for r in full_train.images])
        forbidden_md5s = {_fast_md5(r.image_path) for r in query.images if r.image_path.is_file()}
        support = sample_k_shot_split(
            full_train,
            shot=shot,
            seed=seed,
            forbidden_image_ids=forbidden_ids,
            forbidden_file_names=forbidden_names,
            forbidden_md5s=forbidden_md5s,
        )

    # Hard zero-leakage assertion on every loaded episode
    support_fnames = {r.file_name for r in support.images}
    query_fnames = {r.file_name for r in query.images}
    overlap = support_fnames & query_fnames
    if overlap:
        raise AssertionError(
            f"[{domain_name} {shot}-shot seed={seed}] DATA LEAKAGE: {len(overlap)} images in both support and test!"
        )

    return FewShotEpisode(
        benchmark="cd_fsod",
        domain_name=domain_name,
        shot=shot,
        seed=seed,
        support=support,
        query=query,
    )


_MD5_MEM_CACHE: Dict[str, str] = {}
_MD5_CACHE_FILE = Path(tempfile.gettempdir()) / "adaproto_cdfsod_md5_cache.json"
_MD5_CACHE_LOADED = False


def _load_disk_md5_cache() -> None:
    global _MD5_CACHE_LOADED
    if _MD5_CACHE_LOADED:
        return
    _MD5_CACHE_LOADED = True
    if _MD5_CACHE_FILE.is_file():
        try:
            data = json.loads(_MD5_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _MD5_MEM_CACHE.update({str(k): str(v) for k, v in data.items()})
        except Exception:
            pass


def _compute_md5_raw(path: Path) -> Tuple[str, str]:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return str(path), h.hexdigest()


def _prewarm_md5_cache(paths: Sequence[Path]) -> None:
    _load_disk_md5_cache()
    missing = [p for p in dict.fromkeys(paths) if str(p) not in _MD5_MEM_CACHE and p.is_file()]
    if not missing:
        return
    with ThreadPoolExecutor(max_workers=16) as pool:
        for k, v in pool.map(_compute_md5_raw, missing):
            _MD5_MEM_CACHE[k] = v
    try:
        tmp = _MD5_CACHE_FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_MD5_MEM_CACHE), encoding="utf-8")
        os.replace(tmp, _MD5_CACHE_FILE)
    except Exception:
        pass


def _fast_md5(path: Path) -> str:
    _load_disk_md5_cache()
    key = str(path)
    val = _MD5_MEM_CACHE.get(key)
    if val is not None:
        return val
    _, val = _compute_md5_raw(path)
    _MD5_MEM_CACHE[key] = val
    return val


def validate_cdfsod_root(
    data_root: str | Path,
    expected_domains: Sequence[str] = CDFSOD_CANONICAL_DOMAINS,
    shots: Sequence[int] = (1, 5, 10),
    check_image_bytes: bool = True,
) -> Dict[str, Any]:
    """Pre-flight integrity and zero-leakage auditor for all 6 CD-FSOD domains."""
    root = Path(data_root)
    report: Dict[str, Any] = {
        "benchmark": "cd_fsod",
        "data_root": str(root),
        "passed": True,
        "errors": [],
        "warnings": [],
        "domains": {},
    }

    for domain in expected_domains:
        ddir = resolve_cdfsod_domain_dir(root, domain)
        if ddir is None:
            report["passed"] = False
            report["errors"].append(f"Missing CD-FSOD domain directory: {domain}")
            continue

        files = _discover_cdfsod_files(ddir)
        dom_rep: Dict[str, Any] = {
            "resolved_dir": str(ddir),
            "discovered_files": {k: str(v) if v else None for k, v in files.items()},
            "splits": {},
            "leakage": {},
        }

        if files["test_json"] is None:
            report["passed"] = False
            report["errors"].append(f"[{domain}] Missing test annotation JSON")
            report["domains"][domain] = dom_rep
            continue

        test_ds = load_coco_split(domain, "test", files["test_img_dir"], files["test_json"])
        test_fnames = {r.file_name for r in test_ds.images}
        test_hashes = set()
        missing_test = 0
        for rec in test_ds.images:
            if not rec.image_path.is_file():
                missing_test += 1
            elif check_image_bytes:
                test_hashes.add(_fast_md5(rec.image_path))
        if missing_test > 0:
            report["passed"] = False
            report["errors"].append(f"[{domain}/test] {missing_test} missing image files")

        dom_rep["splits"]["test"] = {
            "num_images": len(test_ds.images),
            "num_annotations": test_ds.num_annotations,
            "num_categories": len(test_ds.categories),
            "missing_imgs": missing_test,
        }

        # Audit official shot splits and train split
        for s_key in ["train_json", *[f"{k}_shot" for k in shots]]:
            jp = files.get(s_key)
            if jp is None:
                continue
            sp = load_coco_split(domain, s_key, files["train_img_dir"], jp)
            sp_fnames = {r.file_name for r in sp.images}
            fn_ov = len(sp_fnames & test_fnames)
            hash_ov = 0
            missing_sp = 0
            for rec in sp.images:
                if not rec.image_path.is_file():
                    missing_sp += 1
                elif check_image_bytes and _fast_md5(rec.image_path) in test_hashes:
                    hash_ov += 1

            dom_rep["splits"][s_key] = {
                "num_images": len(sp.images),
                "num_annotations": sp.num_annotations,
                "num_categories": len(sp.categories),
                "missing_imgs": missing_sp,
            }
            dom_rep["leakage"][f"{s_key}_vs_test"] = {
                "filename_overlap": fn_ov,
                "md5_overlap": hash_ov,
            }
            if missing_sp > 0:
                report["passed"] = False
                report["errors"].append(f"[{domain}/{s_key}] {missing_sp} missing image files")
            if fn_ov > 0:
                report["passed"] = False
                report["errors"].append(f"[{domain}] LEAKAGE: {s_key} vs test filename_overlap={fn_ov}")
            if hash_ov > 0:
                report["warnings"].append(f"[{domain}] {s_key} vs test md5_overlap={hash_ov}")

        report["domains"][domain] = dom_rep

    return report

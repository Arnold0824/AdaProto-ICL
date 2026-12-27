#!/usr/bin/env python3
"""Pre-flight Integrity & Zero-Leakage Dataset Validator (Pure CPU, 0 GPU) for RF20-VL and CD-FSOD."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.datasets.cdfsod import validate_cdfsod_root
from src.datasets.rf20vl import validate_rf20vl_root
from src.utils import atomic_write_json


def _render_markdown(rf_rep: dict | None, cd_rep: dict | None) -> str:
    lines = ["# Dataset Integrity & Zero-Leakage Audit Report\n"]
    if rf_rep is not None:
        lines.append(
            f"## 1. Roboflow-20VL (`{rf_rep['data_root']}`)\n"
            f"- **Passed**: `{rf_rep['passed']}` | **Errors**: `{len(rf_rep['errors'])}` | **Warnings**: `{len(rf_rep['warnings'])}`\n"
        )
        lines.append("| Domain | Train Imgs/Anns | Valid Imgs/Anns | Test Imgs/Anns | Classes (min..max ID) | Train/Test Overlap |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for dom, info in sorted(rf_rep.get("domains", {}).items()):
            sp = info.get("splits", {})
            tr = sp.get("train", {})
            va = sp.get("valid", {})
            te = sp.get("test", {})
            lk = info.get("leakage", {}).get("train_vs_test", {})
            lines.append(
                f"| `{dom}` | {tr.get('num_images',0)}/{tr.get('num_annotations',0)} "
                f"| {va.get('num_images',0)}/{va.get('num_annotations',0)} "
                f"| {te.get('num_images',0)}/{te.get('num_annotations',0)} "
                f"| {tr.get('num_categories',0)} ({tr.get('min_category_id')}..{tr.get('max_category_id')}) "
                f"| fn={lk.get('filename_overlap',0)}, md5={lk.get('md5_overlap',0)} |"
            )
        lines.append("")

    if cd_rep is not None:
        lines.append(
            f"## 2. CD-FSOD 6 Domains (`{cd_rep['data_root']}`)\n"
            f"- **Passed**: `{cd_rep['passed']}` | **Errors**: `{len(cd_rep['errors'])}` | **Warnings**: `{len(cd_rep['warnings'])}`\n"
        )
        lines.append("| Domain | Test Imgs/Anns | Classes | 1-shot | 5-shot | 10-shot | Max Train/Test Overlap |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for dom, info in sorted(cd_rep.get("domains", {}).items()):
            sp = info.get("splits", {})
            te = sp.get("test", {})
            s1 = sp.get("1_shot", {})
            s5 = sp.get("5_shot", {})
            s10 = sp.get("10_shot", {})
            max_fn = max((v.get("filename_overlap", 0) for v in info.get("leakage", {}).values()), default=0)
            max_md5 = max((v.get("md5_overlap", 0) for v in info.get("leakage", {}).values()), default=0)
            lines.append(
                f"| `{dom}` | {te.get('num_images',0)}/{te.get('num_annotations',0)} "
                f"| {te.get('num_categories',0)} "
                f"| {s1.get('num_images',0)}/{s1.get('num_annotations',0)} "
                f"| {s5.get('num_images',0)}/{s5.get('num_annotations',0)} "
                f"| {s10.get('num_images',0)}/{s10.get('num_annotations',0)} "
                f"| fn={max_fn}, md5={max_md5} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run pre-flight integrity & zero-leakage validation on RF20-VL and CD-FSOD.")
    ap.add_argument("--rf20vl_root", default="data/rf20vl_fsod")
    ap.add_argument("--cdfsod_root", default="data/cd_fsod")
    ap.add_argument("--out_json", default="experiments/dataset_audit.json")
    ap.add_argument("--out_md", default="experiments/dataset_audit.md")
    ap.add_argument("--skip_bytes", action="store_true")
    args = ap.parse_args()

    rf_rep = None
    cd_rep = None
    if Path(args.rf20vl_root).is_dir() and any(Path(args.rf20vl_root).iterdir()):
        print(f"[AUDIT] Validating RF20-VL at {args.rf20vl_root} ...")
        rf_rep = validate_rf20vl_root(args.rf20vl_root, check_image_bytes=not args.skip_bytes)
        print(f"  -> RF20-VL passed={rf_rep['passed']}, errors={len(rf_rep['errors'])}, warnings={len(rf_rep['warnings'])}")

    if Path(args.cdfsod_root).is_dir() and any(Path(args.cdfsod_root).iterdir()):
        print(f"[AUDIT] Validating CD-FSOD at {args.cdfsod_root} ...")
        cd_rep = validate_cdfsod_root(args.cdfsod_root, check_image_bytes=not args.skip_bytes)
        print(f"  -> CD-FSOD passed={cd_rep['passed']}, errors={len(cd_rep['errors'])}, warnings={len(cd_rep['warnings'])}")

    combined = {"rf20vl": rf_rep, "cd_fsod": cd_rep}
    atomic_write_json(combined, args.out_json)
    md = _render_markdown(rf_rep, cd_rep)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(f"[OK] Saved dataset audit -> {args.out_json} and {args.out_md}")

    failed = (rf_rep is not None and not rf_rep["passed"]) or (cd_rep is not None and not cd_rep["passed"])
    if failed:
        if rf_rep and rf_rep["errors"]:
            print("RF20-VL ERRORS:", rf_rep["errors"][:10])
        if cd_rep and cd_rep["errors"]:
            print("CD-FSOD ERRORS:", cd_rep["errors"][:10])
        raise SystemExit(1)


if __name__ == "__main__":
    main()

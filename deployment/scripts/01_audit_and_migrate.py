#!/usr/bin/env python3
"""
AGNI MAP Project Audit, Inventory, Migration Plan, and SHA256-Verified Migration.
Does NOT delete or modify any original files.
"""

import csv
import hashlib
import os
import shutil
from pathlib import Path

SRC_ROOT = Path("/home/kundhan/Documents/data_FirePrediction")
DST_ROOT = SRC_ROOT / "AGNI_MAP"
DOC_DIR = DST_ROOT / "documentation"

SKIP_TOP = {".venv", "AGNI_MAP", "__pycache__", ".git"}
SKIP_SUB = {"node_modules", "__pycache__"}

MODEL_EXTS = {".pt", ".pth", ".joblib", ".pkl", ".onnx"}
DATA_EXTS = {".csv", ".parquet", ".xlsx", ".xls", ".json", ".mp4", ".avi", ".mov", ".mkv", ".jpg", ".jpeg", ".png", ".txt", ".xml", ".yaml", ".yml"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_and_map(rel: Path) -> tuple[str, Path]:
    parts = rel.parts
    top = parts[0]

    # 1. AGNI-NETRA (everything under camera/)
    if top == "camera":
        sub = parts[1] if len(parts) > 1 else ""
        rest = Path(*parts[2:]) if len(parts) > 2 else Path(".")
        if sub == "raw":
            return "NETRA", DST_ROOT / "AGNI_NETRA/data/raw" / rest
        if sub in {"processed", "frames", "thermal", "train", "validation", "test", "training_data"}:
            return "NETRA", DST_ROOT / "AGNI_NETRA/data/processed" / sub / rest
        if sub == "annotations":
            return "NETRA", DST_ROOT / "AGNI_NETRA/data/annotations" / rest
        if sub == "data":
            return "NETRA", DST_ROOT / "AGNI_NETRA/data/external/camera_data" / rest
        if sub == "datasets":
            return "NETRA", DST_ROOT / "AGNI_NETRA/datasets" / rest
        if sub == "camera_dataset_catalogue.xlsx":
            return "NETRA", DST_ROOT / "AGNI_NETRA/datasets/camera_dataset_catalogue.xlsx"
        if sub == "configs":
            return "NETRA", DST_ROOT / "AGNI_NETRA/config" / rest
        if sub == "models":
            return "NETRA", DST_ROOT / "AGNI_NETRA/models" / rest
        if sub == "inference":
            return "NETRA", DST_ROOT / "AGNI_NETRA/src/inference" / rest
        if sub == "training":
            return "NETRA", DST_ROOT / "AGNI_NETRA/src/training" / rest
        if sub == "evaluation":
            return "NETRA", DST_ROOT / "AGNI_NETRA/src/evaluation" / rest
        if sub == "scripts":
            return "NETRA", DST_ROOT / "AGNI_NETRA/scripts" / rest
        if sub == "tests":
            return "NETRA", DST_ROOT / "AGNI_NETRA/tests" / rest
        if sub == "reports":
            return "NETRA", DST_ROOT / "AGNI_NETRA/reports" / rest
        if sub == "visualisations":
            return "NETRA", DST_ROOT / "AGNI_NETRA/visualisations" / rest
        if sub == "api":
            return "NETRA", DST_ROOT / "backend/api/legacy_camera" / rest
        return "NETRA", DST_ROOT / "AGNI_NETRA/data/external" / rel

    # 2. AGNI-PURVA
    if top == "raw":
        return "PURVA", DST_ROOT / "AGNI_PURVA/data/raw" / Path(*parts[1:])
    if top == "processed":
        return "PURVA", DST_ROOT / "AGNI_PURVA/data/processed" / Path(*parts[1:])
    if top == "labels":
        return "PURVA", DST_ROOT / "AGNI_PURVA/data/interim/labels" / Path(*parts[1:])
    if top == "validation":
        return "PURVA", DST_ROOT / "AGNI_PURVA/data/external/validation" / Path(*parts[1:])
    if top == "datasets":
        return "PURVA", DST_ROOT / "AGNI_PURVA/datasets" / Path(*parts[1:])
    if top == "dataset_catalogue.xlsx":
        return "PURVA", DST_ROOT / "AGNI_PURVA/datasets/dataset_catalogue.xlsx"
    if top == "analysis":
        return "PURVA", DST_ROOT / "AGNI_PURVA/reports/analysis" / Path(*parts[1:])
    if top == "models":
        sub = parts[1] if len(parts) > 1 else ""
        rest = Path(*parts[2:]) if len(parts) > 2 else Path(".")
        model_map = {
            "pipeline_A_anomaly_ds14": "pipeline_A_anomaly",
            "pipeline_B_chemical_fire_ds05": "pipeline_B_chemical_fire",
            "pipeline_C_electrical_fault_ds15": "pipeline_C_electrical_fault",
            "pipeline_D_preignition_research_ds01": "pipeline_D_preignition",
        }
        mapped_sub = model_map.get(sub, sub)
        return "PURVA", DST_ROOT / "AGNI_PURVA/models" / mapped_sub / rest
    if top == "inference":
        return "PURVA", DST_ROOT / "AGNI_PURVA/src/inference" / Path(*parts[1:])
    if top == "scripts":
        return "PURVA", DST_ROOT / "AGNI_PURVA/scripts" / Path(*parts[1:])
    if top == "visualisations":
        return "PURVA", DST_ROOT / "AGNI_PURVA/visualisations" / Path(*parts[1:])
    if top == "safety_controller":
        return "PURVA", DST_ROOT / "AGNI_PURVA/src/risk_assessment" / Path(*parts[1:])

    # 3. Reports split by prefix
    if top == "reports":
        fname = parts[1] if len(parts) > 1 else ""
        if fname.startswith(("24_", "25_", "26_", "27_", "28_", "29_", "30_")):
            return "NETRA", DST_ROOT / "AGNI_NETRA/reports" / fname
        if fname.startswith(("31_", "32_", "33_")):
            return "DOCUMENTATION", DST_ROOT / "documentation/architecture" / fname
        return "PURVA", DST_ROOT / "AGNI_PURVA/reports" / Path(*parts[1:])

    # 4. Shared / Backend / Frontend / Tests / Docs
    if top == "api":
        return "SHARED", DST_ROOT / "backend/api/legacy_api" / Path(*parts[1:])
    if top == "agni_map":
        return "SHARED", DST_ROOT / "shared/legacy_agni_map" / Path(*parts[1:])
    if top == "dashboard":
        return "SHARED", DST_ROOT / "frontend" / Path(*parts[1:])
    if top == "tests":
        return "SHARED", DST_ROOT / "tests/integration" / Path(*parts[1:])
    if top == "README.md":
        return "DOCUMENTATION", DST_ROOT / "documentation/research/ORIGINAL_README.md"

    return "MIGRATION_REVIEW", DST_ROOT / "migration_review" / rel


def main():
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    all_files: list[Path] = []
    for root, dirs, files in os.walk(SRC_ROOT):
        rp = Path(root)
        rel_root = rp.relative_to(SRC_ROOT)
        if rel_root == Path("."):
            dirs[:] = [d for d in sorted(dirs) if d not in SKIP_TOP]
        else:
            dirs[:] = [d for d in sorted(dirs) if d not in SKIP_SUB]
        for fn in sorted(files):
            all_files.append(rp / fn)

    seen_hashes: dict[str, Path] = {}
    manifest_rows = []
    dataset_rows = []
    model_rows = []

    copied_count = 0
    verified_count = 0

    for src in all_files:
        rel = src.relative_to(SRC_ROOT)
        ownership, dst = classify_and_map(rel)
        digest = sha256_file(src)
        size = src.stat().st_size
        is_dup = digest in seen_hashes
        dup_of = str(seen_hashes[digest]) if is_dup else ""
        if not is_dup:
            seen_hashes[digest] = rel

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_count += 1
        dst_digest = sha256_file(dst)
        status = "VERIFIED" if dst_digest == digest else "CHECKSUM_MISMATCH"
        if status == "VERIFIED":
            verified_count += 1

        manifest_rows.append([
            str(rel), str(dst.relative_to(DST_ROOT)), ownership, digest, size, is_dup, dup_of, status
        ])

        # Record datasets
        if any(seg in rel.parts for seg in ("raw", "datasets", "training_data")) and src.suffix.lower() in DATA_EXTS:
            ds_id = rel.parts[1] if rel.parts[0] in {"raw", "datasets"} and len(rel.parts) > 1 else (
                rel.parts[2] if rel.parts[0] == "camera" and len(rel.parts) > 2 else rel.parts[0]
            )
            dataset_rows.append([ownership, ds_id, str(rel), str(dst.relative_to(DST_ROOT)), size, digest])

        # Record models
        if "models" in rel.parts and src.suffix.lower() in MODEL_EXTS:
            model_rows.append([ownership, rel.parts[1] if rel.parts[0] == "models" else rel.parts[2], str(rel), str(dst.relative_to(DST_ROOT)), size, digest])

    with open(DOC_DIR / "FILE_MIGRATION_MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["original_path", "new_path", "ownership", "sha256", "size_bytes", "is_duplicate", "duplicate_of", "status"])
        w.writerows(manifest_rows)

    with open(DOC_DIR / "DATASET_INVENTORY.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subsystem", "dataset_group", "original_path", "new_path", "size_bytes", "sha256"])
        w.writerows(dataset_rows)

    with open(DOC_DIR / "MODEL_INVENTORY.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subsystem", "model_name", "original_path", "new_path", "size_bytes", "sha256"])
        w.writerows(model_rows)

    print(f"Total files scanned: {len(all_files)}")
    print(f"Copied & verified: {verified_count}/{copied_count}")
    print(f"Dataset files indexed: {len(dataset_rows)}")
    print(f"Model weight files indexed: {len(model_rows)}")


if __name__ == "__main__":
    main()

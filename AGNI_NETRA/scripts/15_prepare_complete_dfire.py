#!/usr/bin/env python3
"""
Download all remaining shards of badsaarow/d-fire (complete ~21.5k image D-Fire corpus)
and organize AGNI-NETRA datasets/ (fire, smoke, industrial, thermal, nuisance) without
modifying existing raw data.
"""

import json
from pathlib import Path
import pandas as pd
import requests
import yaml

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
RAW_DFIRE = CAM_DIR / "raw" / "CAM03_dfire_dataset" / "data"
RAW_DFIRE.mkdir(parents=True, exist_ok=True)
TRAIN_DATA = CAM_DIR / "training_data"
DATASETS_DIR = CAM_DIR / "datasets"


def download_all_dfire_shards():
    tree = requests.get("https://huggingface.co/api/datasets/badsaarow/d-fire/tree/main/data", timeout=30).json()
    shards = [x["path"] for x in tree if x.get("type") == "file" and x["path"].endswith(".parquet")]
    print(f"Found {len(shards)} D-Fire parquet shards.")
    for spath in sorted(shards):
        fname = Path(spath).name
        dest = RAW_DFIRE / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [SKIP] {fname} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        url = f"https://huggingface.co/datasets/badsaarow/d-fire/resolve/main/{spath}"
        print(f"  [DL] {fname}...")
        r = requests.get(url, stream=True, timeout=600)
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for ch in r.iter_content(chunk_size=1024 * 512):
                if ch:
                    f.write(ch)
        tmp.replace(dest)


def build_complete_yolo_corpora():
    """
    Build 3 clean YOLO datasets from complete D-Fire + CAM09 welding hard negatives:
      1. yolo_fire_smoke_full (0: fire, 1: smoke)
      2. yolo_fire_only (0: fire, with smoke-only & CAM09 welding as hard negatives)
      3. yolo_smoke_only (0: smoke, with fire-only & negatives)
    """
    for name in ["yolo_fire_smoke_full", "yolo_fire_only", "yolo_smoke_only"]:
        for sp in ["train", "val", "test"]:
            (TRAIN_DATA / name / sp / "images").mkdir(parents=True, exist_ok=True)
            (TRAIN_DATA / name / sp / "labels").mkdir(parents=True, exist_ok=True)

    counts = {
        "total_images": 0, "train": 0, "val": 0, "test": 0,
        "fire_boxes": 0, "smoke_boxes": 0, "negative_images": 0,
    }
    manifest_rows = []

    for pq in sorted(RAW_DFIRE.glob("*.parquet")):
        df = pd.read_parquet(pq)
        is_test = pq.name.startswith("test")
        for idx, row in df.iterrows():
            img_obj = row.get("image")
            if not isinstance(img_obj, dict) or not img_obj.get("bytes"):
                continue
            raw_lbl = str(row.get("label") or "").strip()
            both_lines, fire_lines, smoke_lines = [], [], []
            if raw_lbl:
                for line in raw_lbl.splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(float(parts[0]))
                        # D-Fire HF: 0=smoke, 1=fire -> 0=fire, 1=smoke
                        if cid == 1:
                            both_lines.append(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                            fire_lines.append(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                            counts["fire_boxes"] += 1
                        else:
                            both_lines.append(f"1 {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                            smoke_lines.append(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                            counts["smoke_boxes"] += 1

            if not both_lines:
                counts["negative_images"] += 1

            # Deterministic split by shard + index (never mix test shards)
            sp = "test" if is_test else ("val" if (idx % 7 == 6) else "train")
            stem = f"{pq.stem}_{idx:05d}"
            img_bytes = img_obj["bytes"]

            for ds_name, lines in [
                ("yolo_fire_smoke_full", both_lines),
                ("yolo_fire_only", fire_lines),
                ("yolo_smoke_only", smoke_lines),
            ]:
                (TRAIN_DATA / ds_name / sp / "images" / f"{stem}.jpg").write_bytes(img_bytes)
                (TRAIN_DATA / ds_name / sp / "labels" / f"{stem}.txt").write_text("\n".join(lines))

            counts[sp] += 1
            counts["total_images"] += 1
            manifest_rows.append({
                "stem": stem, "source_shard": pq.name, "split": sp,
                "fire_boxes": len(fire_lines), "smoke_boxes": len(smoke_lines),
            })

    # Add CAM09 welding sparks as hard-negative images (0 fire boxes) into train/val/test
    weld_imgs = sorted((CAM_DIR / "raw" / "CAM09_welding_sparks").rglob("*.jpg"))
    for i, wp in enumerate(weld_imgs):
        sp = "test" if i >= 20 else ("val" if i >= 16 else "train")
        stem = f"cam09_weld_{i:03d}"
        b = wp.read_bytes()
        for ds_name in ["yolo_fire_smoke_full", "yolo_fire_only", "yolo_smoke_only"]:
            (TRAIN_DATA / ds_name / sp / "images" / f"{stem}.jpg").write_bytes(b)
            (TRAIN_DATA / ds_name / sp / "labels" / f"{stem}.txt").write_text("")
        manifest_rows.append({"stem": stem, "source_shard": "CAM09_welding_sparks", "split": sp, "fire_boxes": 0, "smoke_boxes": 0})

    for ds_name, names in [
        ("yolo_fire_smoke_full", ["fire", "smoke"]),
        ("yolo_fire_only", ["fire"]),
        ("yolo_smoke_only", ["smoke"]),
    ]:
        yobj = {
            "path": str(TRAIN_DATA / ds_name),
            "train": "train/images", "val": "val/images", "test": "test/images",
            "nc": len(names), "names": names,
        }
        (TRAIN_DATA / ds_name / "data.yaml").write_text(yaml.safe_dump(yobj, sort_keys=False))

    pd.DataFrame(manifest_rows).to_csv(CAM_DIR / "data" / "splits" / "dfire_complete_manifest.csv", index=False)
    (CAM_DIR / "data" / "audit" / "dfire_complete_stats.json").write_text(json.dumps(counts, indent=2))
    print("Complete D-Fire stats:", json.dumps(counts, indent=2))


if __name__ == "__main__":
    download_all_dfire_shards()
    build_complete_yolo_corpora()

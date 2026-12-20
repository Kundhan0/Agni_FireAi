#!/usr/bin/env python3
"""
Prepare clean, leakage-free YOLO training datasets for:
  1. Task 2: Fire & Smoke Detection (CAM03 D-Fire -> 0: fire, 1: smoke)
  2. Task 3a: People & PPE Detection (CAM07 PPE -> 9 classes)
  3. Task 3b: Industrial Objects & People (CAM08 Forklift COCO -> YOLO 0: forklift, 1: person)
"""

import json
import shutil
from pathlib import Path
import pandas as pd
import requests
import yaml

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
RAW_DIR = CAM_DIR / "raw"
UNPACK_DIR = CAM_DIR / "processed" / "_unpacked"
TRAIN_DATA = CAM_DIR / "training_data"


def ensure_dfire_train_shard():
    dest = RAW_DIR / "CAM03_dfire_dataset/data/train-00008-of-00009.parquet"
    if not dest.exists() or dest.stat().st_size == 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/datasets/badsaarow/d-fire/resolve/main/data/train-00008-of-00009.parquet"
        print("Downloading D-Fire shard train-00008-of-00009.parquet (163 MB)...")
        r = requests.get(url, stream=True, timeout=300)
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for ch in r.iter_content(chunk_size=1024 * 512):
                if ch:
                    f.write(ch)
        tmp.replace(dest)


def prepare_fire_smoke_yolo():
    ensure_dfire_train_shard()
    out = TRAIN_DATA / "yolo_fire_smoke"
    for sp in ["train", "val", "test"]:
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)

    # Also update unpacked CAM03 labels with real row['label'] strings
    dfire_unp = UNPACK_DIR / "CAM03_dfire_dataset"
    (dfire_unp / "images").mkdir(parents=True, exist_ok=True)
    (dfire_unp / "labels").mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "test": 0, "boxes": {"fire": 0, "smoke": 0}}
    for pq in sorted((RAW_DIR / "CAM03_dfire_dataset").rglob("*.parquet")):
        df = pd.read_parquet(pq)
        is_test = "test" in pq.name
        for idx, row in df.iterrows():
            img_obj = row.get("image")
            if not isinstance(img_obj, dict) or not img_obj.get("bytes"):
                continue
            raw_lbl = str(row.get("label") or "").strip()
            # D-Fire HF: 0=smoke, 1=fire -> map to Suraksha 0=fire, 1=smoke
            mapped_lines = []
            if raw_lbl:
                for line in raw_lbl.splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(float(parts[0]))
                        new_cid = 0 if cid == 1 else 1
                        stats["boxes"]["fire" if new_cid == 0 else "smoke"] += 1
                        mapped_lines.append(f"{new_cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")

            sp = "test" if is_test else ("val" if (idx % 6 == 5) else "train")
            stem = f"{pq.stem}_{idx:05d}"
            (out / sp / "images" / f"{stem}.jpg").write_bytes(img_obj["bytes"])
            (out / sp / "labels" / f"{stem}.txt").write_text("\n".join(mapped_lines))

            # Sync unpacked CAM03 too
            (dfire_unp / "images" / f"{stem}.jpg").write_bytes(img_obj["bytes"])
            (dfire_unp / "labels" / f"{stem}.txt").write_text("\n".join(mapped_lines))
            stats[sp] += 1

    yaml_obj = {
        "path": str(out),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 2,
        "names": ["fire", "smoke"],
    }
    (out / "data.yaml").write_text(yaml.safe_dump(yaml_obj, sort_keys=False))
    print("Prepared yolo_fire_smoke:", stats)


def prepare_ppe_yolo():
    src = RAW_DIR / "CAM07_ppe_detection"
    out = TRAIN_DATA / "yolo_ppe"
    for sp in ["train", "val", "test"]:
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)

    # Upstream has train (100) and test (100); split train 80/20 into train/val
    tr_imgs = sorted((src / "train" / "images").glob("*.jpg"))
    for i, ip in enumerate(tr_imgs):
        sp = "val" if i % 5 == 4 else "train"
        lp = src / "train" / "labels" / f"{ip.stem}.txt"
        shutil.copy2(ip, out / sp / "images" / ip.name)
        if lp.exists():
            shutil.copy2(lp, out / sp / "labels" / lp.name)

    for ip in sorted((src / "test" / "images").glob("*.jpg")):
        lp = src / "test" / "labels" / f"{ip.stem}.txt"
        shutil.copy2(ip, out / "test" / "images" / ip.name)
        if lp.exists():
            shutil.copy2(lp, out / "test" / "labels" / lp.name)

    y7 = yaml.safe_load((src / "data.yaml").read_text())
    yaml_obj = {
        "path": str(out),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(y7["names"]),
        "names": y7["names"],
    }
    (out / "data.yaml").write_text(yaml.safe_dump(yaml_obj, sort_keys=False))
    print("Prepared yolo_ppe:", {sp: len(list((out / sp / "images").glob("*.jpg"))) for sp in ["train", "val", "test"]})


def prepare_forklift_yolo():
    src = UNPACK_DIR / "CAM08_forklift_detection"
    out = TRAIN_DATA / "yolo_industrial_objects"
    for sp in ["train", "val", "test"]:
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)

    # Map COCO category names -> 0: forklift, 1: person
    for src_sp, dst_sp in [("train", "train"), ("valid", "val"), ("test", "test")]:
        jf = src / src_sp / "_annotations.coco.json"
        d = json.loads(jf.read_text())
        cats = {c["id"]: c["name"] for c in d["categories"]}
        imgs = {im["id"]: im for im in d["images"]}
        anns_by_img = {}
        for a in d["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)

        for img_id, im in imgs.items():
            ip = src / src_sp / im["file_name"]
            if not ip.exists():
                continue
            w, h = float(im["width"]), float(im["height"])
            lines = []
            for a in anns_by_img.get(img_id, []):
                cname = cats.get(a["category_id"], "")
                if cname not in {"forklift", "person"}:
                    continue
                cid = 0 if cname == "forklift" else 1
                bx, by, bw, bh = a["bbox"]
                xc = (bx + bw / 2.0) / w
                yc = (by + bh / 2.0) / h
                wn = bw / w
                hn = bh / h
                if wn > 0 and hn > 0:
                    lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            shutil.copy2(ip, out / dst_sp / "images" / ip.name)
            (out / dst_sp / "labels" / f"{ip.stem}.txt").write_text("\n".join(lines))

    yaml_obj = {
        "path": str(out),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 2,
        "names": ["forklift", "person"],
    }
    (out / "data.yaml").write_text(yaml.safe_dump(yaml_obj, sort_keys=False))
    print("Prepared yolo_industrial_objects:", {sp: len(list((out / sp / "images").glob("*.jpg"))) for sp in ["train", "val", "test"]})


def main():
    prepare_fire_smoke_yolo()
    prepare_ppe_yolo()
    prepare_forklift_yolo()


if __name__ == "__main__":
    main()

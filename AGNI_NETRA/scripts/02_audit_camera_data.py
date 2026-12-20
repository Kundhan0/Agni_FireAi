#!/usr/bin/env python3
"""
Phase 4 & 11: Comprehensive Camera Video & Image Quality Audit.
- Unpacks ZIP archives into camera/processed/_unpacked/ (never modifies raw/ or thermal/raw/).
- Extracts D-Fire parquet shards into camera/processed/_unpacked/CAM03_dfire_dataset/.
- Audits every video (duration, resolution, FPS, codec, frame count, integrity).
- Audits every image (resolution, format, integrity, exact MD5 duplicates, dhash near-duplicates).
- Checks annotation formats (YOLO, COCO, masks, CSV).
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path
import av
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
RAW_DIR = CAM_DIR / "raw"
THERM_RAW_DIR = CAM_DIR / "thermal" / "raw"
UNPACK_DIR = CAM_DIR / "processed" / "_unpacked"
AUDIT_DIR = CAM_DIR / "processed" / "audit"
UNPACK_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def unpack_archives():
    for root in [RAW_DIR, THERM_RAW_DIR]:
        for zpath in sorted(root.rglob("*.zip")):
            ds_id = zpath.relative_to(root).parts[0]
            out_dir = UNPACK_DIR / ds_id / zpath.stem
            if not out_dir.exists():
                out_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(out_dir)

    # Extract D-Fire parquet shards (images + YOLO/dict annotations)
    dfire_raw = RAW_DIR / "CAM03_dfire_dataset"
    dfire_out = UNPACK_DIR / "CAM03_dfire_dataset"
    if dfire_raw.exists() and not (dfire_out / "images").exists():
        (dfire_out / "images").mkdir(parents=True, exist_ok=True)
        (dfire_out / "labels").mkdir(parents=True, exist_ok=True)
        meta_rows = []
        for pq in sorted(dfire_raw.rglob("*.parquet")):
            split_tag = "test" if "test" in pq.name else "train"
            df = pd.read_parquet(pq)
            for idx, row in df.iterrows():
                img_obj = row.get("image")
                if isinstance(img_obj, dict) and img_obj.get("bytes"):
                    img_bytes = img_obj["bytes"]
                    fname = f"{split_tag}_{pq.stem}_{idx:05d}.jpg"
                    (dfire_out / "images" / fname).write_bytes(img_bytes)
                    # Save YOLO-like label if objects present
                    objs = row.get("objects")
                    lbl_lines = []
                    if isinstance(objs, dict) and "category" in objs and "bbox" in objs:
                        cats = objs["category"]
                        bboxes = objs["bbox"]
                        for c, b in zip(cats, bboxes):
                            lbl_lines.append(f"{c} {b[0]} {b[1]} {b[2]} {b[3]}")
                    (dfire_out / "labels" / f"{Path(fname).stem}.txt").write_text("\n".join(lbl_lines))
                    meta_rows.append({"filename": fname, "split": split_tag, "n_objects": len(lbl_lines)})
        pd.DataFrame(meta_rows).to_csv(dfire_out / "dfire_extracted_index.csv", index=False)


def inspect_video(vpath: Path, ds_id: str, modality: str) -> dict:
    info = {
        "dataset_id": ds_id,
        "filename": vpath.name,
        "rel_path": str(vpath.relative_to(CAM_DIR)),
        "modality": modality,
        "size_mb": round(vpath.stat().st_size / (1024 * 1024), 3),
        "corrupted": False,
    }
    try:
        container = av.open(str(vpath))
        vstream = container.streams.video[0]
        codec = vstream.codec_context.name
        w, h = vstream.codec_context.width, vstream.codec_context.height
        fps = float(vstream.average_rate) if vstream.average_rate else 0.0
        dur = float(container.duration / av.time_base) if container.duration else 0.0
        fc = int(vstream.frames or round(dur * fps))
        # Verify first frame decodes cleanly
        try:
            first_frame = next(container.decode(video=0))
            if first_frame is None:
                info["corrupted"] = True
        except Exception:
            info["corrupted"] = True
        container.close()
        info.update({
            "resolution": f"{w}x{h}",
            "width": int(w),
            "height": int(h),
            "fps": round(fps, 3),
            "duration_s": round(dur, 2),
            "frame_count": fc,
            "codec": codec,
            "low_res_flag": (w < 320 or h < 240),
        })
    except Exception as e:
        info["corrupted"] = True
        info["error"] = str(e)
    return info


def inspect_images_for_dataset(ds_id: str, img_paths: list[Path], modality: str) -> tuple[dict, list[dict]]:
    res_counts = {}
    fmt_counts = {}
    corrupted = []
    md5_seen = {}
    exact_dups = 0
    dhash_seen = {}
    near_dups = 0
    low_res = 0
    sample_rows = []

    for i, p in enumerate(img_paths):
        try:
            raw_bytes = p.read_bytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()
            if md5 in md5_seen:
                exact_dups += 1
            else:
                md5_seen[md5] = p.name
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.verify()
            with Image.open(io.BytesIO(raw_bytes)) as im2:
                w, h = im2.size
                fmt = im2.format or p.suffix.lower().strip(".")
                dh = str(imagehash.dhash(im2.convert("RGB")))
            if dh in dhash_seen:
                near_dups += 1
            else:
                dhash_seen[dh] = p.name
            rk = f"{w}x{h}"
            res_counts[rk] = res_counts.get(rk, 0) + 1
            fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
            if w < 224 or h < 224:
                low_res += 1
            if i < 50:
                sample_rows.append({
                    "dataset_id": ds_id,
                    "filename": p.name,
                    "rel_path": str(p.relative_to(CAM_DIR)),
                    "modality": modality,
                    "width": w,
                    "height": h,
                    "format": fmt,
                    "dhash": dh,
                })
        except Exception as e:
            corrupted.append({"file": str(p.relative_to(CAM_DIR)), "error": str(e)})

    top_res = sorted(res_counts.items(), key=lambda x: -x[1])[:5]
    summary = {
        "dataset_id": ds_id,
        "modality": modality,
        "image_count": len(img_paths),
        "corrupted_count": len(corrupted),
        "exact_duplicates": exact_dups,
        "near_duplicates_dhash": near_dups,
        "low_res_under_224px": low_res,
        "formats": fmt_counts,
        "top_resolutions": dict(top_res),
    }
    return summary, sample_rows


def main():
    print("Unpacking archives & D-Fire shards into camera/processed/_unpacked/ ...")
    unpack_archives()

    # Map datasets to their search roots (raw direct files + unpacked files)
    ds_roots = {}
    for root, mod in [(RAW_DIR, "RGB"), (THERM_RAW_DIR, "Thermal")]:
        for d in sorted(root.iterdir()):
            if d.is_dir():
                ds_roots.setdefault(d.name, {"modality": mod, "paths": []})["paths"].append(d)
    for d in sorted(UNPACK_DIR.iterdir()):
        if d.is_dir():
            mod = "Thermal" if d.name in {"CAM04_motor_thermal_images", "CAM05_transformer_thermal_images", "CAM06_rgbt_fusion_fire"} else "RGB"
            ds_roots.setdefault(d.name, {"modality": mod, "paths": []})["paths"].append(d)

    video_rows = []
    image_summaries = []
    image_samples = []
    ds_overview = {}

    for ds_id, cfg in sorted(ds_roots.items()):
        mod = cfg["modality"]
        vids = []
        imgs = []
        ann_counts = {".txt": 0, ".json": 0, ".xml": 0, ".csv": 0, ".yaml": 0}
        seen_files = set()
        for r in cfg["paths"]:
            for p in sorted(r.rglob("*")):
                if not p.is_file() or "__MACOSX" in str(p):
                    continue
                if p.resolve() in seen_files:
                    continue
                seen_files.add(p.resolve())
                ext = p.suffix.lower()
                if ext in VIDEO_EXTS:
                    vids.append(p)
                elif ext in IMAGE_EXTS:
                    imgs.append(p)
                elif ext in ann_counts:
                    ann_counts[ext] += 1

        print(f"Auditing {ds_id}: {len(vids)} videos, {len(imgs)} images, anns={ann_counts}")
        for vp in vids:
            video_rows.append(inspect_video(vp, ds_id, mod))

        if imgs:
            img_sum, samples = inspect_images_for_dataset(ds_id, imgs, mod)
            image_summaries.append(img_sum)
            image_samples.extend(samples)

        ds_overview[ds_id] = {
            "modality": mod,
            "video_count": len(vids),
            "image_count": len(imgs),
            "annotation_file_counts": ann_counts,
        }

    if video_rows:
        pd.DataFrame(video_rows).to_csv(AUDIT_DIR / "video_audit.csv", index=False)
    if image_summaries:
        pd.DataFrame(image_summaries).to_csv(AUDIT_DIR / "image_audit_summary.csv", index=False)
    if image_samples:
        pd.DataFrame(image_samples).to_csv(AUDIT_DIR / "image_samples.csv", index=False)
    (AUDIT_DIR / "dataset_overview.json").write_text(json.dumps(ds_overview, indent=2))
    print("Audit complete! Saved to", AUDIT_DIR)


if __name__ == "__main__":
    main()

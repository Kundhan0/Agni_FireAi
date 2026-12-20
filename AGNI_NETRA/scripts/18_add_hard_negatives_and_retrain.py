#!/usr/bin/env python3
"""
Add CAM01 negative video frames as hard negatives (empty .txt labels, video-disjoint splits)
to yolo_fire_only and yolo_smoke_only, then fine-tune both YOLO11s models for 10 epochs.
"""

from pathlib import Path
import av
from ultralytics import YOLO

NETRA_DIR = Path("/home/kundhan/Documents/data_FirePrediction/AGNI_MAP/AGNI_NETRA")
NEG_DIRS = [
    NETRA_DIR / "data/raw/CAM01_firesense_videos/fire_videos.1406/neg",
    NETRA_DIR / "data/raw/CAM01_firesense_videos/smoke_videos.1407/neg",
]
DATASETS = [
    NETRA_DIR / "data/processed/training_data/yolo_fire_only",
    NETRA_DIR / "data/processed/training_data/yolo_smoke_only",
]


def extract_hard_negatives():
    vids = sorted([p for d in NEG_DIRS for p in d.rglob("*") if p.suffix.lower() in {".avi", ".mp4"}])
    added = {"train": 0, "val": 0, "test": 0}
    for v_idx, vp in enumerate(vids):
        # Video-disjoint split: 70% train, 15% val, 15% test
        mod = v_idx % 10
        split = "train" if mod < 7 else ("val" if mod < 8 else "test")
        try:
            c = av.open(str(vp))
            fps = float(c.streams.video[0].average_rate or 25.0)
            step = max(1, int(round(fps * 2.0)))  # 1 frame every 2s
            saved = 0
            for f_idx, frame in enumerate(c.decode(video=0)):
                if f_idx % step != 0:
                    continue
                pil = frame.to_image().convert("RGB")
                stem = f"cam01_neg_{vp.stem}_{f_idx:05d}"
                for ds in DATASETS:
                    img_out = ds / split / "images" / f"{stem}.jpg"
                    lbl_out = ds / split / "labels" / f"{stem}.txt"
                    if not img_out.exists():
                        pil.save(img_out, format="JPEG", quality=90)
                        lbl_out.write_text("", encoding="utf-8")
                added[split] += 1
                saved += 1
                if saved >= 12:
                    break
            c.close()
        except Exception as e:
            print(f"Skip {vp.name}: {e}")
    print(f"Hard-negative frames added: {added}")


def fine_tune(model_name: str, ds_dir: Path, epochs: int = 10):
    weights = NETRA_DIR / "models" / model_name / "weights/best.pt"
    model = YOLO(str(weights))
    model.train(
        data=str(ds_dir / "data.yaml"),
        epochs=epochs,
        imgsz=640,
        batch=16,
        device=0,
        project=str(NETRA_DIR / "models"),
        name=f"{model_name}_ft",
        exist_ok=True,
        verbose=False,
    )
    ft_best = NETRA_DIR / "models" / f"{model_name}_ft/weights/best.pt"
    if ft_best.exists():
        weights.write_bytes(ft_best.read_bytes())
        print(f"Updated {weights} from {ft_best}")


def main():
    extract_hard_negatives()
    fine_tune("yolo_fire_only", DATASETS[0], epochs=10)
    fine_tune("yolo_smoke_only", DATASETS[1], epochs=10)


if __name__ == "__main__":
    main()

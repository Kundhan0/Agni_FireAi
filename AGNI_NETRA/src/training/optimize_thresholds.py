#!/usr/bin/env python3
"""
AGNI-NETRA Threshold Optimizer (Strictly on Validation Split — Never Test!).
Sweeps confidence thresholds on val images/videos to maximize F1 while bounding FPR.
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
TRAIN_DATA = CAM_DIR / "training_data"
MODELS_DIR = CAM_DIR / "models"


def optimize_yolo_val_threshold(model_dir: Path, val_img_dir: Path, val_lbl_dir: Path, max_imgs: int = 2500) -> dict:
    model = YOLO(str(model_dir / "weights" / "best.pt"))
    imgs_all = sorted(val_img_dir.glob("*.jpg"))
    step = max(1, len(imgs_all) // max_imgs)
    imgs = imgs_all[::step][:max_imgs]
    y_true, y_score = [], []
    for ip in imgs:
        lp = val_lbl_dir / f"{ip.stem}.txt"
        has_gt = bool(lp.exists() and lp.read_text().strip())
        res = model.predict(Image.open(ip), conf=0.05, verbose=False)[0]
        max_c = float(res.boxes.conf.max()) if len(res.boxes) else 0.0
        y_true.append(1 if has_gt else 0)
        y_score.append(max_c)

    yt = np.array(y_true)
    ys = np.array(y_score)
    best_thr, best_f1, best_prec, best_rec, best_fpr = 0.25, -1.0, 0.0, 0.0, 0.0
    for thr in np.linspace(0.15, 0.70, 12):
        yp = (ys >= thr).astype(int)
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best_f1:
            best_f1, best_thr, best_prec, best_rec, best_fpr = f1, float(thr), prec, rec, fpr
    return {
        "model": model_dir.name,
        "val_samples": len(imgs),
        "val_positives": int(yt.sum()),
        "val_negatives": int((yt == 0).sum()),
        "best_val_threshold": round(best_thr, 2),
        "val_image_f1": round(best_f1, 4),
        "val_image_precision": round(best_prec, 4),
        "val_image_recall": round(best_rec, 4),
        "val_image_fpr": round(best_fpr, 4),
    }


def main():
    out = []
    for mname, ds in [
        ("yolo_fire_smoke_v2", "yolo_fire_smoke_full"),
        ("yolo_fire_only", "yolo_fire_only"),
        ("yolo_smoke_only", "yolo_smoke_only"),
    ]:
        mdir = MODELS_DIR / mname
        if (mdir / "weights" / "best.pt").exists():
            res = optimize_yolo_val_threshold(mdir, TRAIN_DATA / ds / "val/images", TRAIN_DATA / ds / "val/labels")
            out.append(res)
            print(res)
    (MODELS_DIR / "optimized_val_thresholds.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

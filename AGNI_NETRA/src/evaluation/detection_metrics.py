#!/usr/bin/env python3
"""
AGNI-NETRA Detection Metrics Evaluation (Held-out Test Split).
Evaluates image-level & box-level metrics using validation-selected thresholds.
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score
from ultralytics import YOLO

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
TRAIN_DATA = CAM_DIR / "training_data"
MODELS_DIR = CAM_DIR / "models"
REPORTS_DIR = CAM_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def eval_image_level_test(model_name: str, ds_name: str, thr: float, max_imgs: int = 1000) -> dict:
    mdir = MODELS_DIR / model_name
    model = YOLO(str(mdir / "weights" / "best.pt"))
    img_dir = TRAIN_DATA / ds_name / "test" / "images"
    lbl_dir = TRAIN_DATA / ds_name / "test" / "labels"
    imgs_all = sorted(img_dir.glob("*.jpg"))
    step = max(1, len(imgs_all) // max_imgs)
    imgs = imgs_all[::step][:max_imgs]

    y_true, y_score = [], []
    for ip in imgs:
        lp = lbl_dir / f"{ip.stem}.txt"
        has_gt = bool(lp.exists() and lp.read_text().strip())
        res = model.predict(Image.open(ip), conf=0.05, verbose=False)[0]
        max_c = float(res.boxes.conf.max()) if len(res.boxes) else 0.0
        y_true.append(1 if has_gt else 0)
        y_score.append(max_c)

    yt = np.array(y_true)
    ys = np.array(y_score)
    yp = (ys >= thr).astype(int)
    tp = int(((yp == 1) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())
    tn = int(((yp == 0) & (yt == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    pr_auc = float(average_precision_score(yt, ys)) if yt.sum() > 0 else 0.0
    return {
        "model": model_name,
        "val_selected_threshold": thr,
        "test_samples": len(imgs),
        "test_positives": int(yt.sum()),
        "test_negatives": int((yt == 0).sum()),
        "image_precision": round(prec, 4),
        "image_recall": round(rec, 4),
        "image_f1": round(f1, 4),
        "image_pr_auc": round(pr_auc, 4),
        "image_fpr": round(fpr, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main():
    val_thrs = {}
    thr_file = MODELS_DIR / "optimized_val_thresholds.json"
    if thr_file.exists():
        for row in json.loads(thr_file.read_text()):
            val_thrs[row["model"]] = row["best_val_threshold"]

    yolo_comp = []
    comp_file = MODELS_DIR / "agni_netra_yolo_comparison.json"
    if comp_file.exists():
        yolo_comp = json.loads(comp_file.read_text())

    img_evals = []
    for mname, ds in [
        ("yolo_fire_smoke_v2", "yolo_fire_smoke_full"),
        ("yolo_fire_only", "yolo_fire_only"),
        ("yolo_smoke_only", "yolo_smoke_only"),
    ]:
        thr = val_thrs.get(mname, 0.25)
        img_evals.append(eval_image_level_test(mname, ds, thr))

    out = {
        "yolo_box_comparison": yolo_comp,
        "yolo_image_level_test": img_evals,
    }
    (REPORTS_DIR / "detection_metrics_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

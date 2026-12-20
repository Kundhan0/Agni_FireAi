#!/usr/bin/env python3
"""
AGNI-NETRA Training Script: YOLO Fire, Smoke, and Fire+Smoke Detectors.
Compares YOLO11n vs YOLO11s on complete D-Fire (21,527 images + CAM09 welding hard negatives).
Pretrained source: Ultralytics YOLO11 COCO weights (yolo11n.pt, yolo11s.pt).
Evaluates strictly on unseen test split (4,306 D-Fire + 6 CAM09 welding images).
"""

import json
from pathlib import Path
import torch
from ultralytics import YOLO

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
TRAIN_DATA = CAM_DIR / "training_data"
MODELS_DIR = CAM_DIR / "models"


def train_and_eval(run_name: str, weights_init: str, data_yaml: Path, epochs: int = 15, batch: int = 32, imgsz: int = 640) -> dict:
    out_dir = MODELS_DIR / run_name
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(weights_init)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(MODELS_DIR),
        name=run_name,
        exist_ok=True,
        seed=42,
        verbose=False,
    )
    best_pt = out_dir / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))

    val_res = best_model.val(data=str(data_yaml), split="val", device=device, project=str(MODELS_DIR), name=f"{run_name}_val_eval", exist_ok=True, verbose=False)
    test_res = best_model.val(data=str(data_yaml), split="test", device=device, project=str(MODELS_DIR), name=f"{run_name}_test_eval", exist_ok=True, verbose=False)

    metrics = {
        "model_name": run_name,
        "base_weights": weights_init,
        "data_yaml": str(data_yaml),
        "epochs": epochs,
        "val_mAP50": round(float(val_res.box.map50), 4),
        "val_mAP50_95": round(float(val_res.box.map), 4),
        "test_mAP50": round(float(test_res.box.map50), 4),
        "test_mAP50_95": round(float(test_res.box.map), 4),
        "test_precision": round(float(test_res.box.mp), 4),
        "test_recall": round(float(test_res.box.mr), 4),
        "per_class_test_ap50": {
            test_res.names[i]: round(float(ap), 4)
            for i, ap in enumerate(test_res.box.ap50)
        } if hasattr(test_res.box, "ap50") and len(test_res.box.ap50) else {},
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "MODEL_CARD.md").write_text(
        f"# Model Card: {run_name}\n"
        f"- **Subsystem:** AGNI-NETRA (Fire & Smoke Detection)\n"
        f"- **Architecture:** {weights_init} (Ultralytics COCO pretrained)\n"
        f"- **Dataset:** Complete D-Fire (`21,527` images) + `CAM09` welding hard negatives\n"
        f"- **Val Metrics:** mAP50=`{metrics['val_mAP50']}`, mAP50-95=`{metrics['val_mAP50_95']}`\n"
        f"- **Test Metrics:** mAP50=`{metrics['test_mAP50']}`, mAP50-95=`{metrics['test_mAP50_95']}`, "
        f"P=`{metrics['test_precision']}`, R=`{metrics['test_recall']}`\n"
        f"- **Per-Class AP50:** `{json.dumps(metrics['per_class_test_ap50'])}`\n"
        f"- **Limitations:** Detects visible fire/smoke only (NOT pre-ignition). Requires site calibration.\n"
    )
    print(f"=== {run_name} ===", json.dumps(metrics))
    return metrics


def main():
    results = [
        train_and_eval("yolo_fire_smoke_v2_n", "yolo11n.pt", TRAIN_DATA / "yolo_fire_smoke_full/data.yaml", epochs=15, batch=32),
        train_and_eval("yolo_fire_smoke_v2", "yolo11s.pt", TRAIN_DATA / "yolo_fire_smoke_full/data.yaml", epochs=15, batch=32),
        train_and_eval("yolo_fire_only", "yolo11s.pt", TRAIN_DATA / "yolo_fire_only/data.yaml", epochs=15, batch=32),
        train_and_eval("yolo_smoke_only", "yolo11s.pt", TRAIN_DATA / "yolo_smoke_only/data.yaml", epochs=15, batch=32),
    ]
    (MODELS_DIR / "agni_netra_yolo_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

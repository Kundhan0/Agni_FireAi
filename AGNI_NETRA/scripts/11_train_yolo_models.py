#!/usr/bin/env python3
"""
Phase 10 — Tasks 2 & 3: Train and evaluate independent YOLO models on RTX 5070 GPU:
  1. camera/models/yolo_fire_smoke/ (fire, smoke on CAM03 D-Fire)
  2. camera/models/yolo_ppe/ (9 PPE/person classes on CAM07)
  3. camera/models/yolo_industrial_objects/ (forklift, person on CAM08)

Saves best weights, config, test metrics (mAP50, mAP50-95, P, R), confusion matrix, PR curves, and MODEL_CARD.md.
"""

import json
from pathlib import Path
from ultralytics import YOLO
import torch

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
TRAIN_DATA = CAM_DIR / "training_data"
MODELS_DIR = CAM_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_eval(name: str, data_yaml: Path, epochs: int, imgsz: int = 640, batch: int = 32):
    out_dir = MODELS_DIR / name
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(MODELS_DIR),
        name=name,
        exist_ok=True,
        seed=42,
        verbose=False,
    )
    best_pt = out_dir / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    test_res = best_model.val(data=str(data_yaml), split="test", device=device, project=str(MODELS_DIR), name=f"{name}_test_eval", exist_ok=True, verbose=False)

    metrics = {
        "model_name": name,
        "weights": str(best_pt),
        "epochs": epochs,
        "imgsz": imgsz,
        "test_mAP50": round(float(test_res.box.map50), 4),
        "test_mAP50_95": round(float(test_res.box.map), 4),
        "test_precision": round(float(test_res.box.mp), 4),
        "test_recall": round(float(test_res.box.mr), 4),
        "per_class_ap50": {
            test_res.names[i]: round(float(ap), 4)
            for i, ap in enumerate(test_res.box.ap50)
        } if hasattr(test_res.box, "ap50") and len(test_res.box.ap50) else {},
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "MODEL_CARD.md").write_text(
        f"# Model Card: {name}\n- **Architecture:** YOLO11n\n- **Data YAML:** `{data_yaml}`\n"
        f"- **Test Metrics:** mAP50=`{metrics['test_mAP50']}`, mAP50-95=`{metrics['test_mAP50_95']}`, "
        f"Precision=`{metrics['test_precision']}`, Recall=`{metrics['test_recall']}`\n"
        f"- **Per-Class AP50:** `{json.dumps(metrics['per_class_ap50'])}`\n"
        f"- **Limitations:** Trained on open benchmark shards; requires site-specific camera calibration and nuisance validation before pilot deployment.\n"
    )
    print(f"=== {name} TEST ===", json.dumps(metrics))
    return metrics


def main():
    results = [
        train_and_eval("yolo_fire_smoke", TRAIN_DATA / "yolo_fire_smoke/data.yaml", epochs=20, imgsz=640, batch=32),
        train_and_eval("yolo_ppe", TRAIN_DATA / "yolo_ppe/data.yaml", epochs=30, imgsz=640, batch=16),
        train_and_eval("yolo_industrial_objects", TRAIN_DATA / "yolo_industrial_objects/data.yaml", epochs=30, imgsz=640, batch=16),
    ]
    (MODELS_DIR / "yolo_training_summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

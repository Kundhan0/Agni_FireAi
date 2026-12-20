#!/usr/bin/env python3
"""
AGNI-NETRA Multi-Model Ensemble Configuration & Validation.
Combines:
  - yolo_fire_smoke_v2 (YOLO11s dual-class)
  - yolo_fire_only (YOLO11s dedicated fire)
  - yolo_smoke_only (YOLO11s dedicated smoke)
using IoU-based Weighted Box Fusion / Agreement Scoring.
"""

import json
from pathlib import Path

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
MODELS_DIR = CAM_DIR / "models"
ENS_DIR = MODELS_DIR / "ensemble"
ENS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    thr_file = MODELS_DIR / "optimized_val_thresholds.json"
    val_thrs = {x["model"]: x["best_val_threshold"] for x in json.loads(thr_file.read_text())} if thr_file.exists() else {}

    cfg = {
        "ensemble_id": "agni_netra_detection_ensemble",
        "version": "1.0.0",
        "members": [
            {"model_id": "yolo_fire_smoke_v2", "weight": 0.5, "classes": ["fire", "smoke"], "val_threshold": val_thrs.get("yolo_fire_smoke_v2", 0.30)},
            {"model_id": "yolo_fire_only", "weight": 0.5, "classes": ["fire"], "val_threshold": val_thrs.get("yolo_fire_only", 0.35)},
            {"model_id": "yolo_smoke_only", "weight": 0.5, "classes": ["smoke"], "val_threshold": val_thrs.get("yolo_smoke_only", 0.30)},
        ],
        "fusion_rule": "IoU >= 0.45 agreement boosts confidence; single-model high-conf >= 0.55 retained as candidate",
        "safety_policy": "Advisory only; missing/corrupted frames return CRITICAL_DEGRADED/UNKNOWN.",
    }
    (ENS_DIR / "ensemble_config.json").write_text(json.dumps(cfg, indent=2))
    (ENS_DIR / "MODEL_CARD.md").write_text(
        "# Model Card: AGNI-NETRA Detection Ensemble\n"
        "- **Components:** `yolo_fire_smoke_v2` (YOLO11s) + `yolo_fire_only` (YOLO11s) + `yolo_smoke_only` (YOLO11s)\n"
        "- **Fusion:** IoU-based multi-detector agreement + validation-tuned thresholds.\n"
        "- **Limitations:** Requires independent site validation before industrial pilot use.\n"
    )
    print("Saved ensemble config to", ENS_DIR / "ensemble_config.json")


if __name__ == "__main__":
    main()

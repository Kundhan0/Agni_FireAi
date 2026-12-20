#!/usr/bin/env python3
"""
AGNI-NETRA Training Script: Thermal Anomaly Classifier (ResNet18).
Syncs validated CAM04 FLIR thermal ResNet18 artifact into camera/models/thermal_resnet/.
Distinguishes colorized thermal imagery from calibrated radiometric measurements.
"""

import json
import shutil
from pathlib import Path

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
SRC_DIR = CAM_DIR / "models" / "thermal_anomaly_resnet18"
DST_DIR = CAM_DIR / "models" / "thermal_resnet"
DST_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not (SRC_DIR / "best_model.pt").exists():
        raise FileNotFoundError(f"Missing {SRC_DIR / 'best_model.pt'}; run scripts/12_train_thermal_anomaly.py first.")
    for fname in ["best_model.pt", "test_metrics.json", "test_predictions.parquet", "confusion_matrix.png", "pr_curve.png", "MODEL_CARD.md"]:
        p = SRC_DIR / fname
        if p.exists():
            shutil.copy2(p, DST_DIR / fname)
    cfg = {
        "model_id": "agni_netra_thermal_resnet",
        "source_model": "thermal_anomaly_resnet18",
        "dataset": "CAM04_motor_thermal_images",
        "radiometric_calibrated": False,
        "note": "Colorized FLIR C5 JPEG hotspot classifier; no calibrated °C regression.",
    }
    (DST_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    print("Synced thermal_resnet artifact to", DST_DIR)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
AGNI-NETRA Training Script: Temporal Video Sequence Model (PyTorch GRU + XGBoost Baseline).
Syncs validated CAM01 FIRESENSE GRU artifact into camera/models/temporal_video/.
"""

import json
import shutil
from pathlib import Path

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
SRC_DIR = CAM_DIR / "models" / "temporal_video_gru"
DST_DIR = CAM_DIR / "models" / "temporal_video"
DST_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not (SRC_DIR / "best_gru.pt").exists():
        raise FileNotFoundError(f"Missing {SRC_DIR / 'best_gru.pt'}; run scripts/13_train_temporal_video.py first.")
    for fname in ["best_gru.pt", "test_metrics.json", "test_predictions.parquet", "confusion_matrix.png", "MODEL_CARD.md"]:
        p = SRC_DIR / fname
        if p.exists():
            shutil.copy2(p, DST_DIR / fname)
    cfg = {
        "model_id": "agni_netra_temporal_video",
        "source_model": "temporal_video_gru",
        "dataset": "CAM01_firesense_videos (49 unique videos, video-disjoint splits)",
        "scope": "Post-ignition fire/smoke vs negative/nuisance sequence classification (NOT pre-ignition).",
    }
    (DST_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    print("Synced temporal_video artifact to", DST_DIR)


if __name__ == "__main__":
    main()

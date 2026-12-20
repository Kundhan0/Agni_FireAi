"""Independent Camera Inference: Temporal Video Sequence Analyzer (PyTorch GRU)."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from AGNI_NETRA.src.inference.schema import CameraEvent, utc_now_iso

MODEL_DIR = Path(__file__).resolve().parents[3] / "AGNI_NETRA/models/temporal_video_gru"


class VideoGRU(nn.Module):
    def __init__(self, in_dim=6, hid=32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hid, batch_first=True)
        self.fc = nn.Linear(hid, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1]).squeeze(-1)


class TemporalVideoAnalyzer:
    model_id = "temporal_video_gru"
    model_version = "1.0.0-research"

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VideoGRU().to(self.device)
        self.model.load_state_dict(torch.load(MODEL_DIR / "best_gru.pt", map_location=self.device))
        self.model.eval()
        self.threshold = 0.5

    def predict_sequence(self, pil_frames: list[Image.Image], camera_id: str = "cam_01", timestamp: str | None = None) -> CameraEvent:
        ts = timestamp or utc_now_iso()
        if not pil_frames:
            return CameraEvent(
                camera_id=camera_id, timestamp=ts, frame_id="seq",
                model_id=self.model_id, model_version=self.model_version,
                class_name="UNKNOWN", confidence=0.0, event_type="camera_fault",
                input_quality="CRITICAL_DEGRADED", ood_flag=True,
            )
        feats = []
        prev_gray = None
        prev_hot = 0.0
        for im in pil_frames:
            arr = np.asarray(im.convert("RGB").resize((160, 120)), dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            gray = arr.mean(axis=2)
            flame_ratio = float(((r > 190) & (r > g + 20) & (g > b)).mean())
            sat = np.max(arr, axis=2) - np.min(arr, axis=2)
            smoke_ratio = float(((sat < 25) & (gray > 90) & (gray < 210)).mean())
            motion = float(np.mean(np.abs(gray - prev_gray))) if prev_gray is not None else 0.0
            d_flame = flame_ratio - prev_hot
            prev_gray, prev_hot = gray, flame_ratio
            feats.append([flame_ratio, smoke_ratio, motion / 255.0, d_flame, float(gray.mean() / 255.0), float(gray.std() / 255.0)])

        seq = torch.tensor([feats], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            prob = float(torch.sigmoid(self.model(seq).squeeze()).cpu())
        is_pos = prob >= self.threshold
        return CameraEvent(
            camera_id=camera_id, timestamp=ts, frame_id=f"seq_{len(pil_frames)}f",
            model_id=self.model_id, model_version=self.model_version,
            class_name="post_ignition_fire_or_smoke" if is_pos else "normal_or_nuisance",
            confidence=round(max(prob, 1.0 - prob), 4),
            event_type="temporal_fire_smoke_alert" if is_pos else "normal_operation",
            input_quality="GOOD", ood_flag=False,
        )

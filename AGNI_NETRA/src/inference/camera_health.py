"""AGNI-NETRA Camera Health Monitor: disconnection, frozen frame, low-light, glare, and corruption checks."""

from datetime import datetime, timezone
import numpy as np
from PIL import Image


class CameraHealthMonitor:
    def __init__(self):
        self.prev_frames: dict[str, np.ndarray] = {}
        self.last_seen: dict[str, str] = {}

    def check(self, img: Image.Image | None, camera_id: str) -> dict:
        ts = datetime.now(timezone.utc).isoformat()
        if img is None:
            return {"camera_id": camera_id, "timestamp": ts, "status": "CRITICAL_DEGRADED", "reason": "camera_disconnected_no_frame"}

        try:
            arr = np.asarray(img.convert("RGB").resize((160, 120)), dtype=np.float32)
        except Exception as e:
            return {"camera_id": camera_id, "timestamp": ts, "status": "CRITICAL_DEGRADED", "reason": f"corrupted_frame:{e}"}

        gray = arr.mean(axis=2)
        warnings = []
        if float(gray.std()) < 1.5:
            warnings.append("blank_or_constant_frame")
        elif float(gray.mean()) < 12.0:
            warnings.append("low_light_degraded")
        elif float(gray.mean()) > 245.0:
            warnings.append("overexposed_glare")

        prev = self.prev_frames.get(camera_id)
        if prev is not None and float(np.mean(np.abs(gray - prev))) < 0.15:
            warnings.append("frozen_video_frame")

        self.prev_frames[camera_id] = gray
        self.last_seen[camera_id] = ts

        if "blank_or_constant_frame" in warnings or "frozen_video_frame" in warnings:
            status = "CRITICAL_DEGRADED"
        elif warnings:
            status = "DEGRADED"
        else:
            status = "HEALTHY"
        return {"camera_id": camera_id, "timestamp": ts, "status": status, "warnings": warnings}

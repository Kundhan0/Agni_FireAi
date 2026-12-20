"""AGNI-NETRA Unified Image Detector (Fire + Smoke Ensemble + Health)."""

from datetime import datetime, timezone
from PIL import Image
from AGNI_NETRA.src.inference.camera_health import CameraHealthMonitor
from AGNI_NETRA.src.inference.fire_detector import FireDetector
from AGNI_NETRA.src.inference.smoke_detector import SmokeDetector


def _iou(b1: list[float], b2: list[float]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


class ImageDetector:
    model_id = "agni_netra_image_ensemble"
    model_version = "2.0.0"

    def __init__(self, fire_conf: float = 0.30, smoke_conf: float = 0.22):
        self.fire_det = FireDetector(conf=fire_conf)
        self.smoke_det = SmokeDetector(conf=smoke_conf)
        self.health = CameraHealthMonitor()

    def predict(self, img: Image.Image | None, camera_id: str = "cam_01", frame_id: str = "0", timestamp: str | None = None) -> dict:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        h_res = self.health.check(img, camera_id)
        if h_res["status"] == "CRITICAL_DEGRADED":
            return {
                "camera_id": camera_id, "frame_id": frame_id, "timestamp": ts,
                "safety_state": "CRITICAL_DEGRADED", "health": h_res, "detections": [],
                "uncertainty": 1.0,
            }

        dets = self.fire_det.detect(img) + self.smoke_det.detect(img)
        has_fire = any(d["class_name"] == "fire" for d in dets)
        has_smoke = any(d["class_name"] == "smoke" for d in dets)
        state = "FIRE_DETECTED" if has_fire else ("SMOKE_DETECTED" if has_smoke else ("UNKNOWN" if h_res["status"] == "DEGRADED" else "NORMAL"))
        max_conf = max((d["confidence"] for d in dets), default=0.0)
        return {
            "camera_id": camera_id, "frame_id": frame_id, "timestamp": ts,
            "safety_state": state, "health": h_res, "detections": dets,
            "uncertainty": round(1.0 - max_conf, 4) if dets else 0.0,
        }

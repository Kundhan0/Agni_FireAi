"""AGNI-NETRA Dedicated Fire Detector (YOLO11s fire-only)."""

from pathlib import Path
from PIL import Image
from ultralytics import YOLO

FIRE_WEIGHTS = Path(__file__).resolve().parents[3] / "AGNI_NETRA/models/yolo_fire_only/weights/best.pt"
FALLBACK_WEIGHTS = Path(__file__).resolve().parents[3] / "AGNI_NETRA/models/yolo_fire_smoke/weights/best.pt"


class FireDetector:
    model_id = "agni_netra_fire_yolo"
    model_version = "2.0.0-yolo11s"

    def __init__(self, conf: float = 0.35):
        w = FIRE_WEIGHTS if FIRE_WEIGHTS.exists() else FALLBACK_WEIGHTS
        self.model = YOLO(str(w))
        self.conf = conf

    def detect(self, img: Image.Image) -> list[dict]:
        res = self.model.predict(img, conf=self.conf, verbose=False)[0]
        out = []
        for b in res.boxes:
            cname = res.names[int(b.cls[0])]
            if cname != "fire":
                continue
            out.append({
                "class_name": "fire",
                "confidence": round(float(b.conf[0]), 4),
                "bounding_box": [round(float(x), 1) for x in b.xyxy[0].tolist()],
                "model_id": self.model_id,
            })
        return out

"""Independent Camera Inference: Thermal Anomaly Detection (ResNet18 on FLIR Palette)."""

import json
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from AGNI_NETRA.src.inference.schema import CameraEvent, check_frame_quality, utc_now_iso

MODEL_DIR = Path(__file__).resolve().parents[3] / "AGNI_NETRA/models/thermal_anomaly_resnet18"


class ThermalAnomalyDetector:
    model_id = "thermal_anomaly_resnet18"
    model_version = "1.0.0-research"

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, 1)
        self.model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location=self.device))
        self.model.to(self.device).eval()
        self.metrics = json.loads((MODEL_DIR / "test_metrics.json").read_text())
        self.threshold = float(self.metrics.get("val_tuned_threshold", 0.5))
        self.tfm = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict_frame(self, img: Image.Image, camera_id: str = "therm_01", frame_id: str = "0", timestamp: str | None = None) -> CameraEvent:
        ts = timestamp or utc_now_iso()
        qual, ood, _, _ = check_frame_quality(img)
        if qual == "CRITICAL_DEGRADED":
            return CameraEvent(
                camera_id=camera_id, timestamp=ts, frame_id=frame_id,
                model_id=self.model_id, model_version=self.model_version,
                class_name="UNKNOWN", confidence=0.0, event_type="thermal_sensor_fault",
                input_quality=qual, ood_flag=True,
            )
        x = self.tfm(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob = float(torch.sigmoid(self.model(x).squeeze()).cpu())
        is_anom = prob >= self.threshold
        return CameraEvent(
            camera_id=camera_id, timestamp=ts, frame_id=frame_id,
            model_id=self.model_id, model_version=self.model_version,
            class_name="thermal_hotspot_anomaly" if is_anom else "normal_thermal",
            confidence=round(max(prob, 1.0 - prob), 4),
            event_type="thermal_anomaly" if is_anom else "normal_operation",
            input_quality=qual, ood_flag=ood,
        )

"""AGNI-NETRA Thermal Anomaly Detector Wrapper."""

from PIL import Image
from AGNI_NETRA.src.inference.thermal_anomaly import ThermalAnomalyDetector


class ThermalDetector:
    model_id = "agni_netra_thermal_resnet"
    model_version = "1.0.0-resnet18"

    def __init__(self):
        self._det = ThermalAnomalyDetector()

    def detect(self, img: Image.Image, camera_id: str = "therm_01", frame_id: str = "0") -> dict:
        ev = self._det.predict_frame(img, camera_id=camera_id, frame_id=frame_id)
        return ev.model_dump()

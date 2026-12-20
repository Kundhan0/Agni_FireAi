"""Independent Camera Inference: Industrial PPE Compliance Detection (YOLO11n)."""

from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from AGNI_NETRA.src.inference.schema import CameraEvent, check_frame_quality, utc_now_iso

WEIGHTS = Path(__file__).resolve().parents[3] / "AGNI_NETRA/models/yolo_ppe/weights/best.pt"


class PPEDetector:
    model_id = "yolo_ppe"
    model_version = "1.0.0-yolo11n"

    def __init__(self, conf: float = 0.25):
        self.model = YOLO(str(WEIGHTS))
        self.conf = conf

    def predict_frame(self, img: Image.Image, camera_id: str = "cam_01", frame_id: str = "0", timestamp: str | None = None) -> list[CameraEvent]:
        ts = timestamp or utc_now_iso()
        qual, ood, _, _ = check_frame_quality(img)
        if qual == "CRITICAL_DEGRADED":
            return [CameraEvent(
                camera_id=camera_id, timestamp=ts, frame_id=frame_id,
                model_id=self.model_id, model_version=self.model_version,
                class_name="UNKNOWN", confidence=0.0, event_type="camera_fault",
                input_quality=qual, ood_flag=True,
            )]
        res = self.model.predict(img, conf=self.conf, verbose=False)[0]
        events = []
        for b in res.boxes:
            cname = res.names[int(b.cls[0])]
            evt = "ppe_violation" if cname.startswith("no_") else ("person_detected" if cname == "person" else "ppe_compliant")
            events.append(CameraEvent(
                camera_id=camera_id, timestamp=ts, frame_id=frame_id,
                model_id=self.model_id, model_version=self.model_version,
                class_name=cname, confidence=round(float(b.conf[0]), 4),
                bounding_box=[round(float(x), 1) for x in b.xyxy[0].tolist()],
                event_type=evt, input_quality=qual, ood_flag=ood,
            ))
        return events

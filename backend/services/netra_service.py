"""
AGNI-NETRA Service Layer:
Loads and runs AGNI-NETRA camera/thermal/video models independently of AGNI-PURVA.
"""

from pathlib import Path
from typing import Any
from PIL import Image

from AGNI_NETRA.src.inference.camera_manager import CameraManager
from AGNI_NETRA.src.inference.video_detector import VideoDetector
from AGNI_NETRA.src.inference.thermal_detector import ThermalDetector
from AGNI_NETRA.src.inference.ppe import PPEDetector
from AGNI_NETRA.src.inference.industrial_objects import IndustrialObjectsDetector
from shared.schemas.events import ModelVersionInfo, UnifiedCameraEvent
from shared.utils.time_utils import utc_now_iso


class NetraService:
    def __init__(self):
        self.cam_mgr = CameraManager()
        self.video_det = VideoDetector(self.cam_mgr.img_detector)
        self.thermal_det = ThermalDetector()
        self.ppe_det = PPEDetector()
        self.obj_det = IndustrialObjectsDetector()
        self.history: list[dict[str, Any]] = []

    def list_models(self) -> list[ModelVersionInfo]:
        return [
            ModelVersionInfo(subsystem="AGNI-NETRA", model_id="yolo_fire_smoke", model_version="2.0.0-yolo11s", status="loaded", readiness="needs_more_data"),
            ModelVersionInfo(subsystem="AGNI-NETRA", model_id="yolo_ppe", model_version="1.0.0-yolo11n", status="loaded", readiness="needs_more_data"),
            ModelVersionInfo(subsystem="AGNI-NETRA", model_id="yolo_industrial_objects", model_version="1.0.0-yolo11n", status="loaded", readiness="experimental_prototype"),
            ModelVersionInfo(subsystem="AGNI-NETRA", model_id="thermal_anomaly_resnet18", model_version="1.0.0-resnet18", status="loaded", readiness="experimental_prototype_uncalibrated"),
            ModelVersionInfo(subsystem="AGNI-NETRA", model_id="temporal_video_gru", model_version="1.0.0-gru", status="loaded", readiness="offline_research_only"),
        ]

    def detect_frame(
        self,
        img: Image.Image | None,
        camera_id: str = "cam_01",
        location_id: str = "zone_a",
        frame_id: str = "0",
        timestamp: str | None = None,
        modality: str = "rgb",
    ) -> UnifiedCameraEvent:
        ts = timestamp or utc_now_iso()
        if modality == "thermal":
            if img is None:
                ev = UnifiedCameraEvent(
                    location_id=location_id, camera_id=camera_id, timestamp=ts, modality="thermal",
                    model_ids=[self.thermal_det.model_id], safety_state="CRITICAL_DEGRADED", health_status="CRITICAL_DEGRADED",
                )
            else:
                tres = self.thermal_det.detect(img, camera_id=camera_id, frame_id=frame_id)
                anom = (
                    tres.get("event_type") == "thermal_anomaly"
                    or tres.get("class_name") == "thermal_hotspot_anomaly"
                )
                quality = str(tres.get("input_quality", "nominal")).upper()
                health = "CRITICAL_DEGRADED" if "CRITICAL" in quality else ("DEGRADED" if tres.get("ood_flag") else "HEALTHY")
                state = "CRITICAL_DEGRADED" if health == "CRITICAL_DEGRADED" else ("THERMAL_ANOMALY_OBSERVED" if anom else "NORMAL")
                ev = UnifiedCameraEvent(
                    location_id=location_id, camera_id=camera_id, timestamp=ts, modality="thermal",
                    model_ids=[self.thermal_det.model_id],
                    safety_state=state,
                    health_status=health,
                    thermal_anomaly=anom,
                    max_confidence=float(tres.get("confidence", 0.0)),
                    detections=[tres],
                )
        else:
            res = self.cam_mgr.process_frame(img, camera_id=camera_id, frame_id=frame_id, timestamp=ts)
            dets = res.get("detections", [])
            ev = UnifiedCameraEvent(
                location_id=location_id, camera_id=camera_id, timestamp=ts, modality="rgb",
                model_ids=["yolo_fire_only:2.0.0", "yolo_smoke_only:2.0.0"],
                safety_state=res["safety_state"],
                health_status=res["health"]["status"],
                fire_detected=(res["safety_state"] == "FIRE_DETECTED"),
                smoke_detected=(res["safety_state"] == "SMOKE_DETECTED"),
                max_confidence=max((d["confidence"] for d in dets), default=0.0),
                detections=dets,
            )
        self.history.append(ev.model_dump())
        if len(self.history) > 500:
            self.history = self.history[-500:]
        return ev

    def analyze_video(self, video_path: Path, camera_id: str = "cam_01", base_fps: float = 1.0, max_frames: int = 30) -> dict[str, Any]:
        return self.video_det.analyze(video_path, camera_id=camera_id, base_fps=base_fps, max_frames=max_frames)

    def detect_ppe(self, img: Image.Image, camera_id: str = "cam_01") -> dict[str, Any]:
        return {"events": [e.model_dump() for e in self.ppe_det.predict_frame(img, camera_id=camera_id)]}

    def detect_industrial_objects(self, img: Image.Image, camera_id: str = "cam_01") -> dict[str, Any]:
        return {"events": [e.model_dump() for e in self.obj_det.predict_frame(img, camera_id=camera_id)]}

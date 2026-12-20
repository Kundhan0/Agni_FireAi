"""
AGNI-NETRA FastAPI Router (Section 8):
  - POST /api/v1/netra/image/detect
  - POST /api/v1/netra/video/analyze
  - POST /api/v1/netra/camera/frame
  - GET  /api/v1/netra/status
  - GET  /api/v1/netra/models
  - GET  /api/v1/netra/events
  - GET  /api/v1/netra/metrics
"""

import base64
import io
import tempfile
from pathlib import Path
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from camera.inference.camera_manager import CameraManager
from camera.inference.video_detector import VideoDetector
from camera.inference.thermal_detector import ThermalDetector

router = APIRouter(prefix="/api/v1/netra", tags=["agni-netra"])

_MANAGER: CameraManager | None = None
_VIDEO_DET: VideoDetector | None = None
_THERMAL_DET: ThermalDetector | None = None
_NETRA_METRICS = {"image_requests": 0, "video_requests": 0, "frame_requests": 0, "fire_alerts": 0, "smoke_alerts": 0, "degraded_states": 0}


def _get_manager() -> CameraManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = CameraManager()
    return _MANAGER


def _get_video_det() -> VideoDetector:
    global _VIDEO_DET
    if _VIDEO_DET is None:
        _VIDEO_DET = VideoDetector(_get_manager().img_detector)
    return _VIDEO_DET


def _get_thermal_det() -> ThermalDetector:
    global _THERMAL_DET
    if _THERMAL_DET is None:
        _THERMAL_DET = ThermalDetector()
    return _THERMAL_DET


class LiveFrameRequest(BaseModel):
    camera_id: str = "cam_cctv_01"
    frame_id: str = "0"
    timestamp: str | None = None
    modality: str = "rgb"  # rgb or thermal
    image_base64: str | None = None
    image_path: str | None = None


@router.get("/status")
def netra_status():
    return {
        "subsystem": "AGNI-NETRA",
        "role": "Advisory Visual Fire, Smoke & Thermal Anomaly Detection (NOT pre-ignition)",
        "advisory_only": True,
        "direct_actuation_permitted": False,
        "supported_states": ["NORMAL", "FIRE_DETECTED", "SMOKE_DETECTED", "CRITICAL_DEGRADED", "UNKNOWN"],
    }


@router.get("/models")
def netra_models():
    return {
        "models": [
            {"model_id": "agni_netra_fire_yolo", "type": "YOLO11s", "class": "fire"},
            {"model_id": "agni_netra_smoke_yolo", "type": "YOLO11s", "class": "smoke"},
            {"model_id": "agni_netra_thermal_resnet", "type": "ResNet18", "class": "thermal_hotspot_anomaly"},
            {"model_id": "agni_netra_temporal_video", "type": "PyTorch_GRU", "class": "post_ignition_fire_or_smoke"},
        ]
    }


@router.get("/events")
def netra_events(limit: int = 50):
    mgr = _get_manager()
    return {"total_events": len(mgr.recent_events), "events": mgr.recent_events[-limit:]}


@router.get("/metrics")
def netra_metrics():
    return _NETRA_METRICS


@router.post("/image/detect")
async def netra_image_detect(
    file: UploadFile = File(...),
    camera_id: str = Form("cam_upload_01"),
    modality: str = Form("rgb"),
):
    _NETRA_METRICS["image_requests"] += 1
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        _NETRA_METRICS["degraded_states"] += 1
        return {"camera_id": camera_id, "safety_state": "CRITICAL_DEGRADED", "reason": "corrupted_image_upload"}

    if modality == "thermal":
        res = _get_thermal_det().detect(img, camera_id=camera_id)
        return {"camera_id": camera_id, "modality": "thermal", "result": res}

    out = _get_manager().img_detector.predict(img, camera_id=camera_id, frame_id=file.filename or "upload")
    if out["safety_state"] == "FIRE_DETECTED":
        _NETRA_METRICS["fire_alerts"] += 1
    elif out["safety_state"] == "SMOKE_DETECTED":
        _NETRA_METRICS["smoke_alerts"] += 1
    elif out["safety_state"] in {"CRITICAL_DEGRADED", "UNKNOWN"}:
        _NETRA_METRICS["degraded_states"] += 1
    return out


@router.post("/video/analyze")
async def netra_video_analyze(
    file: UploadFile = File(...),
    camera_id: str = Form("cam_video_01"),
    base_fps: float = Form(1.0),
    max_frames: int = Form(30),
):
    _NETRA_METRICS["video_requests"] += 1
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        res = _get_video_det().analyze(Path(tmp.name), camera_id=camera_id, base_fps=base_fps, max_frames=max_frames)
    if res["safety_state"] == "FIRE_DETECTED":
        _NETRA_METRICS["fire_alerts"] += 1
    elif res["safety_state"] == "SMOKE_DETECTED":
        _NETRA_METRICS["smoke_alerts"] += 1
    elif res["safety_state"] == "CRITICAL_DEGRADED":
        _NETRA_METRICS["degraded_states"] += 1
    return res


@router.post("/camera/frame")
def netra_camera_frame(req: LiveFrameRequest):
    _NETRA_METRICS["frame_requests"] += 1
    img = None
    if req.image_base64:
        try:
            img = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
        except Exception:
            img = None
    elif req.image_path and Path(req.image_path).exists():
        try:
            img = Image.open(req.image_path).convert("RGB")
        except Exception:
            img = None

    if req.modality == "thermal":
        if img is None:
            _NETRA_METRICS["degraded_states"] += 1
            return {"camera_id": req.camera_id, "safety_state": "CRITICAL_DEGRADED", "reason": "camera_disconnected"}
        return _get_thermal_det().detect(img, camera_id=req.camera_id, frame_id=req.frame_id)

    out = _get_manager().process_frame(img, camera_id=req.camera_id, frame_id=req.frame_id, timestamp=req.timestamp)
    if out["safety_state"] == "FIRE_DETECTED":
        _NETRA_METRICS["fire_alerts"] += 1
    elif out["safety_state"] == "SMOKE_DETECTED":
        _NETRA_METRICS["smoke_alerts"] += 1
    elif out["safety_state"] in {"CRITICAL_DEGRADED", "UNKNOWN"}:
        _NETRA_METRICS["degraded_states"] += 1
    return out

"""
Phase 10 — Task 7: Modular Camera FastAPI Router mounted alongside Sensor API.
Endpoints:
  - POST /api/v1/camera/frame/predict
  - POST /api/v1/camera/video/analyze
  - POST /api/v1/camera/events
  - GET  /api/v1/camera/models
  - GET  /api/v1/camera/health
"""

import base64
import io
import logging
from pathlib import Path
import av
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel

from camera.inference.fire_smoke import FireSmokeDetector
from camera.inference.ppe import PPEDetector
from camera.inference.industrial_objects import IndustrialObjectsDetector
from camera.inference.thermal_anomaly import ThermalAnomalyDetector
from camera.inference.temporal_analysis import TemporalVideoAnalyzer
from camera.inference.person_tracking import PersonZoneTracker, ZoneConfig

logger = logging.getLogger("suraksha.camera.api")
router = APIRouter(prefix="/api/v1/camera", tags=["camera"])

CAM_MODELS = {}
CAM_ERRORS = {}
for mid, cls in [
    ("yolo_fire_smoke", FireSmokeDetector),
    ("yolo_ppe", PPEDetector),
    ("yolo_industrial_objects", IndustrialObjectsDetector),
    ("thermal_anomaly_resnet18", ThermalAnomalyDetector),
    ("temporal_video_gru", TemporalVideoAnalyzer),
]:
    try:
        CAM_MODELS[mid] = cls()
    except Exception as e:
        CAM_ERRORS[mid] = str(e)
        logger.error("Failed loading camera model %s: %s", mid, e)

TRACKER = PersonZoneTracker(zones=[
    ZoneConfig(zone_id="electrical_panel_zone", bbox=[0, 0, 320, 480], restricted=True, max_occupancy=2),
    ZoneConfig(zone_id="emergency_exit_corridor", bbox=[320, 0, 640, 480], restricted=False, max_occupancy=10, is_emergency_exit=True),
])
EVENT_LOG: list[dict] = []


class FramePredictRequest(BaseModel):
    model_id: str = "yolo_fire_smoke"
    camera_id: str = "cam_01"
    frame_id: str = "0"
    timestamp: str | None = None
    image_base64: str | None = None
    image_path: str | None = None


class VideoAnalyzeRequest(BaseModel):
    video_path: str
    camera_id: str = "cam_01"
    max_frames: int = 15


def _load_pil(req: FramePredictRequest) -> Image.Image:
    if req.image_base64:
        return Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    if req.image_path and Path(req.image_path).exists():
        return Image.open(req.image_path).convert("RGB")
    raise HTTPException(status_code=400, detail="Provide valid image_base64 or existing image_path.")


@router.get("/health")
def camera_health():
    return {"status": "healthy" if not CAM_ERRORS else "degraded", "loaded_models": list(CAM_MODELS.keys()), "failed_models": CAM_ERRORS}


@router.get("/models")
def list_camera_models():
    return {"models": [{"model_id": k, "model_version": v.model_version, "status": "loaded"} for k, v in CAM_MODELS.items()]}


@router.post("/frame/predict")
def predict_frame(req: FramePredictRequest):
    if req.model_id not in CAM_MODELS:
        raise HTTPException(status_code=503, detail=f"Camera model '{req.model_id}' unavailable.")
    img = _load_pil(req)
    m = CAM_MODELS[req.model_id]
    if req.model_id == "yolo_fire_smoke":
        events, _ = m.predict_frame(img, camera_id=req.camera_id, frame_id=req.frame_id, timestamp=req.timestamp)
    elif req.model_id == "thermal_anomaly_resnet18":
        events = [m.predict_frame(img, camera_id=req.camera_id, frame_id=req.frame_id, timestamp=req.timestamp)]
    else:
        events = m.predict_frame(img, camera_id=req.camera_id, frame_id=req.frame_id, timestamp=req.timestamp)

    # Run zone tracking if person detections exist
    track_res = TRACKER.update(events, camera_id=req.camera_id, frame_id=req.frame_id, timestamp=req.timestamp)
    out_dicts = [e.model_dump() for e in events]
    EVENT_LOG.extend(out_dicts)
    return {"events": out_dicts, "tracking": track_res}


@router.post("/video/analyze")
def analyze_video(req: VideoAnalyzeRequest):
    vp = Path(req.video_path)
    if not vp.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {vp}")
    c = av.open(str(vp))
    vs = c.streams.video[0]
    fps = float(vs.average_rate) if vs.average_rate else 25.0
    step = max(1, int(round(fps)))
    frames = []
    for idx, frame in enumerate(c.decode(video=0)):
        if idx % step == 0:
            frames.append(frame.to_image())
            if len(frames) >= req.max_frames:
                break
    c.close()
    temp_ev = CAM_MODELS["temporal_video_gru"].predict_sequence(frames, camera_id=req.camera_id)
    return {"video": vp.name, "frames_sampled": len(frames), "temporal_event": temp_ev.model_dump()}


@router.post("/events")
def query_or_log_events(limit: int = 50):
    return {"total_logged": len(EVENT_LOG), "recent_events": EVENT_LOG[-limit:]}

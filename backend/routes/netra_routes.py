"""
AGNI-NETRA FastAPI Router (/api/v1/netra/*).
Operates independently without importing AGNI-PURVA.
"""

import base64
import io
import tempfile
import uuid
from pathlib import Path
import av
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from backend.services.netra_service import NetraService

router = APIRouter(prefix="/api/v1/netra", tags=["agni-netra"])
_SERVICE: NetraService | None = None


def get_netra_service() -> NetraService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = NetraService()
    return _SERVICE


class FrameIngestRequest(BaseModel):
    camera_id: str = "cam_01"
    location_id: str = "zone_a"
    frame_id: str = "0"
    timestamp: str | None = None
    modality: str = "rgb"
    image_base64: str | None = None


@router.get("/health")
@router.get("/status")
def netra_health():
    return {
        "subsystem": "AGNI-NETRA",
        "status": "healthy",
        "advisory_only": True,
        "direct_actuation_permitted": False,
        "supported_states": ["NORMAL", "FIRE_DETECTED", "SMOKE_DETECTED", "THERMAL_ANOMALY_OBSERVED", "CRITICAL_DEGRADED", "UNKNOWN"],
    }


@router.get("/models")
def netra_models():
    return {"models": [m.model_dump() for m in get_netra_service().list_models()]}


@router.post("/frame")
@router.post("/camera/frame")
def netra_frame(req: FrameIngestRequest):
    img = None
    if req.image_base64:
        img = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    ev = get_netra_service().detect_frame(img, req.camera_id, req.location_id, req.frame_id, req.timestamp, req.modality)
    return ev.model_dump()


@router.post("/detect/fire-smoke")
@router.post("/image/detect")
async def netra_detect_image(
    file: UploadFile = File(...),
    camera_id: str = Form("cam_upload_01"),
    location_id: str = Form("zone_a"),
    modality: str = Form("rgb"),
):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    ev = get_netra_service().detect_frame(img, camera_id=camera_id, location_id=location_id, modality=modality)
    return ev.model_dump()


@router.post("/detect/thermal")
async def netra_detect_thermal(file: UploadFile = File(...), camera_id: str = Form("cam_therm_01"), location_id: str = Form("zone_a")):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    ev = get_netra_service().detect_frame(img, camera_id=camera_id, location_id=location_id, modality="thermal")
    return ev.model_dump()


@router.post("/detect/ppe")
async def netra_detect_ppe(file: UploadFile = File(...), camera_id: str = Form("cam_ppe_01")):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return get_netra_service().detect_ppe(img, camera_id=camera_id)


@router.post("/detect/objects")
async def netra_detect_objects(file: UploadFile = File(...), camera_id: str = Form("cam_obj_01")):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return get_netra_service().detect_industrial_objects(img, camera_id=camera_id)


_PREVIEW_DIR = Path(tempfile.gettempdir()) / "agni_netra_previews"
_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def _transcode_to_mp4(src_path: Path, dst_path: Path, max_w: int = 640) -> bool:
    try:
        in_c = av.open(str(src_path))
        vs = in_c.streams.video[0]
        fps = float(vs.average_rate) if vs.average_rate else 25.0
        if fps <= 0 or fps > 120:
            fps = 25.0
        w, h = vs.width, vs.height
        if w > max_w:
            scale = max_w / w
            w = max_w
            h = int(round(h * scale / 2) * 2)
        else:
            w = w - (w % 2)
            h = h - (h % 2)

        out_c = av.open(str(dst_path), mode="w")
        stream = out_c.add_stream("libx264", rate=int(round(fps)))
        stream.width = max(2, w)
        stream.height = max(2, h)
        stream.pix_fmt = "yuv420p"

        for frame in in_c.decode(video=0):
            pil = frame.to_image().convert("RGB").resize((stream.width, stream.height))
            av_f = av.VideoFrame.from_image(pil)
            for pkt in stream.encode(av_f):
                out_c.mux(pkt)
        for pkt in stream.encode():
            out_c.mux(pkt)
        in_c.close()
        out_c.close()
        return True
    except Exception:
        return False


@router.get("/video/preview/{preview_id}")
def netra_video_preview(preview_id: str):
    p = _PREVIEW_DIR / f"{preview_id}.mp4"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(str(p), media_type="video/mp4")


@router.post("/video/analyze")
async def netra_video_analyze(
    file: UploadFile = File(...),
    camera_id: str = Form("cam_vid_01"),
    base_fps: float = Form(1.0),
    max_frames: int = Form(30),
):
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        src = Path(tmp.name)
        res = get_netra_service().analyze_video(src, camera_id=camera_id, base_fps=base_fps, max_frames=max_frames)
        if suffix.lower() != ".mp4":
            pid = uuid.uuid4().hex[:12]
            dst = _PREVIEW_DIR / f"{pid}.mp4"
            if _transcode_to_mp4(src, dst):
                res["preview_url"] = f"/api/v1/netra/video/preview/{pid}"
        return res


@router.get("/events")
def netra_events(limit: int = 50):
    hist = get_netra_service().history[-limit:]
    return {"total": len(get_netra_service().history), "events": list(reversed(hist))}

"""
AGNI MAP System API Router (/api/v1/system/* + /api/v1/agni-map/* compatibility):
Provides unified system health, model registry, event aggregation, and audit logs.
"""

import base64
import io
from typing import Any
from fastapi import APIRouter
import httpx
from PIL import Image
from pydantic import BaseModel, Field

from backend.controllers.system_controller import SystemFusionGuardController
from backend.routes.purva_routes import get_purva_service
from backend.routes.netra_routes import get_netra_service
from shared.schemas.events import ModelVersionInfo, UnifiedCameraEvent, UnifiedSensorEvent
from shared.utils.time_utils import utc_now_iso

router = APIRouter(tags=["agni-system"])
CONTROLLER = SystemFusionGuardController()


class CorrelateSensorInput(BaseModel):
    model_id: str = "pipeline_B_chemical_fire_ds05"
    sensor_id: str = "sensor_01"
    timestamp: str | None = None
    readings: dict[str, Any] = Field(default_factory=dict)


class CorrelateCameraInput(BaseModel):
    camera_id: str = "cam_01"
    frame_id: str = "0"
    timestamp: str | None = None
    modality: str = "rgb"
    image_base64: str | None = None


class SystemCorrelateRequest(BaseModel):
    location_id: str = "zone_a"
    sensor: CorrelateSensorInput | None = None
    camera: CorrelateCameraInput | None = None
    certified_hardware_alarm: bool = False


class ScenarioRequest(BaseModel):
    scenario: str = "nominal"
    location_id: str = "zone_battery_bay"


@router.get("/api/v1/system/health")
@router.get("/api/v1/agni-map/status")
def system_health():
    purva = get_purva_service()
    return {
        "platform": "AGNI MAP",
        "version": "2.0.0-advisory",
        "advisory_only": True,
        "actuation_permitted": False,
        "subsystems": {
            "AGNI-PURVA": {"status": "healthy" if not purva.errors else "degraded", "loaded_models": list(purva.models.keys())},
            "AGNI-NETRA": {"status": "healthy"},
            "AGNI-FUSION": {"status": "healthy", "version": CONTROLLER.fusion_version, "history_count": len(CONTROLLER.history)},
            "AGNI-GUARD": {"status": "healthy", "version": CONTROLLER.guard_version, "audit_count": len(CONTROLLER.audit_logs)},
        },
    }


@router.get("/api/v1/system/models")
@router.get("/api/v1/agni-map/models")
def system_models():
    models = []
    models.extend([m.model_dump() for m in get_purva_service().list_models()])
    models.extend([m.model_dump() for m in get_netra_service().list_models()])
    models.append(ModelVersionInfo(subsystem="AGNI-FUSION", model_id="agni_fusion_correlator", model_version=CONTROLLER.fusion_version, status="loaded", readiness="prototype_integration_ready").model_dump())
    models.append(ModelVersionInfo(subsystem="AGNI-GUARD", model_id="agni_guard_controller", model_version=CONTROLLER.guard_version, status="loaded", readiness="advisory_prototype_ready").model_dump())
    return {"models": models}


@router.post("/api/v1/system/aggregate")
@router.post("/api/v1/agni-map/correlate")
def system_aggregate(req: SystemCorrelateRequest):
    s_ev = None
    if req.sensor is not None:
        s_ev = get_purva_service().predict(
            req.sensor.model_id, req.sensor.readings, req.location_id, req.sensor.sensor_id, req.sensor.timestamp
        )
    c_ev = None
    if req.camera is not None:
        img = None
        if req.camera.image_base64:
            img = Image.open(io.BytesIO(base64.b64decode(req.camera.image_base64))).convert("RGB")
        c_ev = get_netra_service().detect_frame(
            img, req.camera.camera_id, req.location_id, req.camera.frame_id, req.camera.timestamp, req.camera.modality
        )
    fe, ae = CONTROLLER.correlate_and_guard(req.location_id, s_ev, c_ev, req.certified_hardware_alarm)
    return {
        "fusion_event": fe.model_dump(),
        "guard_directive": ae.model_dump(),
        "camera_event": c_ev.model_dump() if c_ev else None,
    }


@router.get("/api/v1/system/events")
@router.get("/api/v1/agni-map/history")
def system_events(limit: int = 50):
    items = CONTROLLER.history[-limit:]
    return {"total": len(CONTROLLER.history), "events": [e.model_dump() for e in reversed(items)]}


@router.get("/api/v1/system/audit-logs")
@router.get("/api/v1/agni-map/audit-logs")
def system_audit_logs(limit: int = 50):
    items = CONTROLLER.audit_logs[-limit:]
    return {"total": len(CONTROLLER.audit_logs), "audit_logs": [a.model_dump() for a in reversed(items)]}


@router.post("/api/v1/system/simulate-scenario")
@router.post("/api/v1/agni-map/simulate-scenario")
def system_simulate(req: ScenarioRequest):
    ts = utc_now_iso()
    sc = req.scenario
    s_ev: UnifiedSensorEvent | None = None
    c_ev: UnifiedCameraEvent | None = None
    hw = False

    if sc == "certified_hardware_alarm":
        hw = True
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_B_chemical_fire_ds05", model_version="1.0.0", prediction="NORMAL", confidence=0.1, risk_level="MINIMAL", input_quality="GOOD")
    elif sc == "purva_pre_ignition_risk":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_D_preignition_research_ds01", model_version="1.0.0", prediction="PRE_IGNITION_RISK", confidence=0.78, risk_level="HIGH", input_quality="GOOD")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="NORMAL", health_status="HEALTHY")
    elif sc == "netra_fire_detected":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_B_chemical_fire_ds05", model_version="1.0.0", prediction="FIRE", confidence=0.89, risk_level="HIGH", input_quality="GOOD")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="FIRE_DETECTED", health_status="HEALTHY", fire_detected=True, max_confidence=0.91)
    elif sc == "netra_smoke_detected":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_B_chemical_fire_ds05", model_version="1.0.0", prediction="NORMAL", confidence=0.35, risk_level="LOW", input_quality="GOOD")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="SMOKE_DETECTED", health_status="HEALTHY", smoke_detected=True, max_confidence=0.84)
    elif sc == "thermal_anomaly":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_C_electrical_fault_ds15", model_version="1.0.0", prediction="ELECTRICAL_FAULT", confidence=0.81, risk_level="HIGH", input_quality="GOOD")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_therm1", timestamp=ts, modality="thermal", safety_state="THERMAL_ANOMALY_OBSERVED", health_status="HEALTHY", thermal_anomaly=True, max_confidence=0.87)
    elif sc == "missing_camera":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_A_anomaly_ds14", model_version="1.0.0", prediction="NORMAL", confidence=0.12, risk_level="MINIMAL", input_quality="GOOD")
    elif sc == "missing_sensor":
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="NORMAL", health_status="HEALTHY")
    elif sc == "ood_degraded":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_B_chemical_fire_ds05", model_version="1.0.0", prediction="UNKNOWN / UNCLASSIFIED", confidence=0.42, risk_level="UNKNOWN", input_quality="CRITICAL_DEGRADED", out_of_distribution_flag=True)
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="CRITICAL_DEGRADED", health_status="CRITICAL_DEGRADED")
    else:
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_A_anomaly_ds14", model_version="1.0.0", prediction="NORMAL", confidence=0.08, risk_level="MINIMAL", input_quality="GOOD")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="NORMAL", health_status="HEALTHY")

    fe, ae = CONTROLLER.correlate_and_guard(req.location_id, s_ev, c_ev, hw)
    return {"fusion_event": fe.model_dump(), "guard_directive": ae.model_dump()}


class CaptureCameraUrlRequest(BaseModel):
    url: str
    camera_id: str = "esp32_cam_01"
    location_id: str = "zone_battery_bay"
    modality: str = "rgb"


@router.post("/api/v1/system/capture-camera-url")
@router.post("/api/v1/agni-map/capture-camera-url")
def system_capture_camera_url(req: CaptureCameraUrlRequest):
    """Fetch a snapshot from an ESP32-CAM / IP camera HTTP URL, run AGNI-NETRA + FUSION + GUARD."""
    ts = utc_now_iso()
    img = None
    b64_out = None
    fetch_error = None
    try:
        resp = httpx.get(req.url, timeout=4.0)
        if resp.status_code == 200 and resp.content:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            b64_out = base64.b64encode(resp.content).decode("ascii")
        else:
            fetch_error = f"http_{resp.status_code}"
    except Exception as exc:
        fetch_error = str(exc)

    c_ev = get_netra_service().detect_frame(img, req.camera_id, req.location_id, "live", ts, req.modality)
    fe, ae = CONTROLLER.correlate_and_guard(req.location_id, None, c_ev, False)
    return {
        "fusion_event": fe.model_dump(),
        "guard_directive": ae.model_dump(),
        "camera_event": c_ev.model_dump(),
        "preview_base64": b64_out,
        "fetch_error": fetch_error,
    }

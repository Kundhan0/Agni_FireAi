"""
Unified FastAPI Router for AGNI MAP (/api/v1/agni-map/*):
Integrates AGNI-PURVA (sensor prediction), AGNI-NETRA (visual/thermal detection),
AGNI-FUSION (correlation + timeline), and AGNI-GUARD (safety controller + audit logs).
"""

import base64
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import APIRouter
from PIL import Image
from pydantic import BaseModel, Field

from agni_map.fusion import AgniFusionEngine
from agni_map.guard import AgniGuardController
from agni_map.schema import ModelVersionInfo, UnifiedCameraEvent, UnifiedSensorEvent
from inference.pipeline_A_anomaly import AnomalyDetectorA
from inference.pipeline_B_chemical_fire import ChemicalFireDetectorB
from inference.pipeline_C_electrical_fault import ElectricalFaultDetectorC
from inference.pipeline_D_preignition import PreIgnitionResearchD
from camera.inference.camera_manager import CameraManager
from camera.inference.thermal_detector import ThermalDetector

router = APIRouter(prefix="/api/v1/agni-map", tags=["agni-map"])

FUSION = AgniFusionEngine()
GUARD = AgniGuardController()

_PURVA_MODELS: dict[str, Any] = {}
_PURVA_ERRORS: dict[str, str] = {}
for _mid, _cls in [
    ("pipeline_A_anomaly_ds14", AnomalyDetectorA),
    ("pipeline_B_chemical_fire_ds05", ChemicalFireDetectorB),
    ("pipeline_C_electrical_fault_ds15", ElectricalFaultDetectorC),
    ("pipeline_D_preignition_research_ds01", PreIgnitionResearchD),
]:
    try:
        _PURVA_MODELS[_mid] = _cls()
    except Exception as _e:
        _PURVA_ERRORS[_mid] = str(_e)

_CAM_MGR: CameraManager | None = None
_THERMAL_DET: ThermalDetector | None = None


def _get_cam_mgr() -> CameraManager:
    global _CAM_MGR
    if _CAM_MGR is None:
        _CAM_MGR = CameraManager()
    return _CAM_MGR


def _get_thermal_det() -> ThermalDetector:
    global _THERMAL_DET
    if _THERMAL_DET is None:
        _THERMAL_DET = ThermalDetector()
    return _THERMAL_DET


class SensorInputPayload(BaseModel):
    model_id: str = "pipeline_B_chemical_fire_ds05"
    sensor_id: str = "sensor_01"
    timestamp: str | None = None
    readings: dict[str, Any] = Field(default_factory=dict)


class CameraInputPayload(BaseModel):
    camera_id: str = "cam_01"
    frame_id: str = "0"
    timestamp: str | None = None
    modality: str = "rgb"  # rgb | thermal
    image_base64: str | None = None
    image_path: str | None = None


class CorrelateRequest(BaseModel):
    location_id: str = "zone_a"
    sensor: SensorInputPayload | None = None
    camera: CameraInputPayload | None = None
    certified_hardware_alarm: bool = False
    use_cached_peer: bool = False


def _run_purva(location_id: str, s: SensorInputPayload) -> UnifiedSensorEvent:
    ts = s.timestamp or datetime.now(timezone.utc).isoformat()
    mdl = _PURVA_MODELS.get(s.model_id)
    if mdl is None:
        return UnifiedSensorEvent(
            location_id=location_id, sensor_id=s.sensor_id, timestamp=ts,
            model_id=s.model_id, model_version="unavailable",
            prediction="UNKNOWN / UNCLASSIFIED", confidence=0.0, risk_level="UNKNOWN",
            input_quality="CRITICAL_DEGRADED", out_of_distribution_flag=True,
            explanation=f"AGNI-PURVA model unavailable: {_PURVA_ERRORS.get(s.model_id, 'not_loaded')}",
        )
    out = mdl.predict_one(s.readings, timestamp=ts, experiment_id=location_id, sensor_id=s.sensor_id)
    return UnifiedSensorEvent(
        location_id=location_id, sensor_id=out.sensor_id, timestamp=out.timestamp,
        model_id=out.model_id, model_version=out.model_version,
        prediction=out.prediction, confidence=out.confidence, risk_level=out.risk_level,
        input_quality=out.input_quality, out_of_distribution_flag=out.out_of_distribution_flag,
        explanation=out.explanation,
    )


def _run_netra(location_id: str, c: CameraInputPayload) -> UnifiedCameraEvent:
    ts = c.timestamp or datetime.now(timezone.utc).isoformat()
    img = None
    if c.image_base64:
        img = Image.open(io.BytesIO(base64.b64decode(c.image_base64))).convert("RGB")
    elif c.image_path and Path(c.image_path).exists():
        img = Image.open(c.image_path).convert("RGB")

    if c.modality == "thermal":
        td = _get_thermal_det()
        if img is None:
            return UnifiedCameraEvent(
                location_id=location_id, camera_id=c.camera_id, timestamp=ts, modality="thermal",
                model_ids=[td.model_id], safety_state="CRITICAL_DEGRADED", health_status="CRITICAL_DEGRADED",
            )
        tres = td.predict(img, camera_id=c.camera_id)
        anom = tres["prediction"] == "THERMAL_ANOMALY"
        return UnifiedCameraEvent(
            location_id=location_id, camera_id=c.camera_id, timestamp=ts, modality="thermal",
            model_ids=[td.model_id],
            safety_state="THERMAL_ANOMALY_OBSERVED" if anom else "NORMAL",
            health_status="HEALTHY",
            thermal_anomaly=anom,
            max_confidence=tres["anomaly_probability"],
            detections=[tres],
        )

    mgr = _get_cam_mgr()
    res = mgr.process_frame(img, camera_id=c.camera_id, frame_id=c.frame_id, timestamp=ts)
    dets = res.get("detections", [])
    max_conf = max((d["confidence"] for d in dets), default=0.0)
    return UnifiedCameraEvent(
        location_id=location_id, camera_id=c.camera_id, timestamp=ts, modality="rgb",
        model_ids=["agni_netra_fire_yolo:2.0.0", "agni_netra_smoke_yolo:2.0.0"],
        safety_state=res["safety_state"],
        health_status=res["health"]["status"],
        fire_detected=(res["safety_state"] == "FIRE_DETECTED"),
        smoke_detected=(res["safety_state"] == "SMOKE_DETECTED"),
        thermal_anomaly=False,
        max_confidence=max_conf,
        detections=dets,
    )


@router.get("/status")
def agni_map_status():
    return {
        "platform": "AGNI MAP",
        "version": "1.0.0-advisory",
        "advisory_only": True,
        "actuation_permitted": False,
        "subsystems": {
            "AGNI-PURVA": {"status": "healthy" if not _PURVA_ERRORS else "degraded", "loaded_models": list(_PURVA_MODELS.keys()), "errors": _PURVA_ERRORS},
            "AGNI-NETRA": {"status": "healthy", "capabilities": ["rgb_fire", "rgb_smoke", "thermal_hotspot", "video_tracking"]},
            "AGNI-FUSION": {"status": "healthy", "version": FUSION.fusion_version, "history_count": len(FUSION.history)},
            "AGNI-GUARD": {"status": "healthy", "version": GUARD.guard_version, "audit_count": len(GUARD.audit_entries)},
        },
    }


@router.get("/models")
def agni_map_models():
    versions: list[ModelVersionInfo] = []
    for mid, mdl in _PURVA_MODELS.items():
        versions.append(ModelVersionInfo(subsystem="AGNI-PURVA", model_id=mid, model_version=getattr(mdl, "model_version", "1.0.0"), status="loaded"))
    for mid, err in _PURVA_ERRORS.items():
        versions.append(ModelVersionInfo(subsystem="AGNI-PURVA", model_id=mid, model_version="error", status=f"unavailable:{err}"))
    versions.extend([
        ModelVersionInfo(subsystem="AGNI-NETRA", model_id="yolo_fire_smoke_v2", model_version="2.0.0-yolo11s", status="loaded"),
        ModelVersionInfo(subsystem="AGNI-NETRA", model_id="yolo_fire_only", model_version="2.0.0-yolo11s", status="loaded"),
        ModelVersionInfo(subsystem="AGNI-NETRA", model_id="yolo_smoke_only", model_version="2.0.0-yolo11s", status="loaded"),
        ModelVersionInfo(subsystem="AGNI-NETRA", model_id="thermal_resnet", model_version="1.0.0-resnet18", status="loaded"),
        ModelVersionInfo(subsystem="AGNI-FUSION", model_id="agni_fusion_correlator", model_version=FUSION.fusion_version, status="loaded"),
        ModelVersionInfo(subsystem="AGNI-GUARD", model_id="agni_guard_controller", model_version=GUARD.guard_version, status="loaded"),
    ])
    return {"models": [v.model_dump() for v in versions]}


@router.post("/correlate")
def agni_map_correlate(req: CorrelateRequest):
    s_ev = _run_purva(req.location_id, req.sensor) if req.sensor is not None else None
    c_ev = _run_netra(req.location_id, req.camera) if req.camera is not None else None
    fusion_ev = FUSION.correlate(
        location_id=req.location_id,
        sensor_event=s_ev,
        camera_event=c_ev,
        certified_hardware_alarm=req.certified_hardware_alarm,
        use_cached_peer=req.use_cached_peer,
    )
    guard_entry = GUARD.evaluate(fusion_ev)
    return {"fusion_event": fusion_ev.model_dump(), "guard_directive": guard_entry.model_dump()}


@router.get("/history")
def agni_map_history(limit: int = 50):
    items = FUSION.history[-limit:]
    return {"total": len(FUSION.history), "events": [e.model_dump() for e in reversed(items)]}


@router.get("/audit-logs")
def agni_map_audit_logs(limit: int = 50):
    items = GUARD.audit_entries[-limit:]
    return {"total": len(GUARD.audit_entries), "audit_logs": [a.model_dump() for a in reversed(items)]}


class ScenarioRequest(BaseModel):
    scenario: str = "nominal"
    location_id: str = "zone_battery_bay"


@router.post("/simulate-scenario")
def agni_map_simulate(req: ScenarioRequest):
    """Run deterministic end-to-end scenario through AGNI-PURVA/NETRA/FUSION/GUARD for dashboard verification."""
    ts = datetime.now(timezone.utc).isoformat()
    sc = req.scenario
    s_ev: UnifiedSensorEvent | None = None
    c_ev: UnifiedCameraEvent | None = None
    hw_alarm = False

    if sc == "certified_hardware_alarm":
        hw_alarm = True
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_B_chemical_fire_ds05", model_version="1.0.0", prediction="NORMAL", confidence=0.1, risk_level="MINIMAL", input_quality="GOOD")
    elif sc == "purva_pre_ignition_risk":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_D_preignition_research_ds01", model_version="1.0.0", prediction="PRE_IGNITION_RISK", confidence=0.78, risk_level="HIGH", input_quality="GOOD", explanation="Elevated CO/VOC trend before visual flame.")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="NORMAL", health_status="HEALTHY", max_confidence=0.0)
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
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="NORMAL", health_status="HEALTHY", max_confidence=0.0)
    elif sc == "ood_degraded":
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_B_chemical_fire_ds05", model_version="1.0.0", prediction="UNKNOWN / UNCLASSIFIED", confidence=0.42, risk_level="UNKNOWN", input_quality="CRITICAL_DEGRADED", out_of_distribution_flag=True)
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="CRITICAL_DEGRADED", health_status="CRITICAL_DEGRADED")
    else:  # nominal
        s_ev = UnifiedSensorEvent(location_id=req.location_id, sensor_id="sen_bay1", timestamp=ts, model_id="pipeline_A_anomaly_ds14", model_version="1.0.0", prediction="NORMAL", confidence=0.08, risk_level="MINIMAL", input_quality="GOOD")
        c_ev = UnifiedCameraEvent(location_id=req.location_id, camera_id="cam_bay1", timestamp=ts, safety_state="NORMAL", health_status="HEALTHY", max_confidence=0.0)

    fusion_ev = FUSION.correlate(req.location_id, sensor_event=s_ev, camera_event=c_ev, certified_hardware_alarm=hw_alarm, use_cached_peer=False)
    guard_entry = GUARD.evaluate(fusion_ev)
    return {"fusion_event": fusion_ev.model_dump(), "guard_directive": guard_entry.model_dump()}

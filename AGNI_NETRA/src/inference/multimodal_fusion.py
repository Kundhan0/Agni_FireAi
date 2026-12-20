"""
Phase 10 — Task 8: Research Multimodal Camera + Sensor Fusion Module.
Combines:
  - Camera fire/smoke detections (CameraEvent)
  - Thermal anomalies (CameraEvent)
  - Sensor predictions (PredictionOutput)
  - Synchronized timestamps & health flags

Never treats missing camera or sensor data as proof of safety.
"""

from datetime import datetime, timezone
import pandas as pd
from pydantic import BaseModel
from AGNI_NETRA.src.inference.schema import CameraEvent
from shared.schemas.events import UnifiedSensorEvent as PredictionOutput


class FusionOutput(BaseModel):
    timestamp: str
    event_classification: str
    supporting_evidence: list[str]
    source_timestamps: dict[str, str | None]
    data_quality: str
    unknown_event_status: bool
    escalation_recommendation: str


def fuse_camera_and_sensor(
    cam_events: list[CameraEvent] | None = None,
    therm_event: CameraEvent | None = None,
    sensor_pred: PredictionOutput | None = None,
    max_sync_skew_s: float = 10.0,
) -> FusionOutput:
    ts = datetime.now(timezone.utc).isoformat()
    cam_events = cam_events or []
    evidence = []
    src_ts = {
        "camera": cam_events[0].timestamp if cam_events else None,
        "thermal": therm_event.timestamp if therm_event else None,
        "sensor": sensor_pred.timestamp if sensor_pred else None,
    }

    # Check data availability & missingness (never treat missing as SAFE!)
    missing_sources = []
    if not cam_events and therm_event is None:
        missing_sources.append("camera_missing")
    if sensor_pred is None:
        missing_sources.append("sensor_missing")

    # Check timestamp synchronization skew if both camera and sensor present
    sync_ok = True
    if src_ts["camera"] and src_ts["sensor"]:
        t_c = pd.to_datetime(src_ts["camera"], errors="coerce", utc=True)
        t_s = pd.to_datetime(src_ts["sensor"], errors="coerce", utc=True)
        if pd.notna(t_c) and pd.notna(t_s):
            skew = abs((t_c - t_s).total_seconds())
            if skew > max_sync_skew_s:
                sync_ok = False
                evidence.append(f"timestamp_skew_{skew:.1f}s_gt_{max_sync_skew_s}s")

    cam_fire = any(e.class_name == "fire" for e in cam_events)
    cam_smoke = any(e.class_name == "smoke" for e in cam_events)
    cam_fault = any(e.input_quality == "CRITICAL_DEGRADED" for e in cam_events)
    therm_hot = bool(therm_event and therm_event.event_type == "thermal_anomaly")
    therm_fault = bool(therm_event and therm_event.input_quality == "CRITICAL_DEGRADED")

    sen_fire = bool(sensor_pred and sensor_pred.prediction == "FIRE")
    sen_fault = bool(sensor_pred and sensor_pred.input_quality == "CRITICAL_DEGRADED")
    sen_ood = bool(sensor_pred and (sensor_pred.out_of_distribution_flag or sensor_pred.prediction == "UNKNOWN / UNCLASSIFIED"))

    if cam_fire:
        evidence.append("camera:fire_bbox")
    if cam_smoke:
        evidence.append("camera:smoke_bbox")
    if therm_hot:
        evidence.append("thermal:hotspot_anomaly")
    if sen_fire:
        evidence.append(f"sensor:FIRE(conf={sensor_pred.confidence})")
    if missing_sources:
        evidence.extend(missing_sources)
    if cam_fault or therm_fault or sen_fault:
        evidence.append("degraded_modality_detected")

    quality = "GOOD" if (not missing_sources and sync_ok and not cam_fault and not therm_fault and not sen_fault) else "DEGRADED"

    # Conservative decision logic
    if (cam_fire or cam_smoke) and sen_fire:
        return FusionOutput(
            timestamp=ts, event_classification="CONFIRMED_MULTIMODAL_FIRE_OR_SMOKE",
            supporting_evidence=evidence, source_timestamps=src_ts, data_quality=quality,
            unknown_event_status=False, escalation_recommendation="IMMEDIATE_OPERATOR_VERIFICATION_AND_EMERGENCY_RESPONSE",
        )
    if cam_fire or (cam_smoke and therm_hot) or sen_fire:
        return FusionOutput(
            timestamp=ts, event_classification="SINGLE_MODALITY_FIRE_OR_SMOKE_ALERT",
            supporting_evidence=evidence, source_timestamps=src_ts, data_quality=quality,
            unknown_event_status=False, escalation_recommendation="ESCALATE_OPERATOR_VERIFY_SECONDARY_SENSORS",
        )
    if therm_hot:
        return FusionOutput(
            timestamp=ts, event_classification="EQUIPMENT_THERMAL_HOTSPOT",
            supporting_evidence=evidence, source_timestamps=src_ts, data_quality=quality,
            unknown_event_status=False, escalation_recommendation="INSPECT_EQUIPMENT_BEFORE_IGNITION",
        )
    if sen_ood or cam_fault or therm_fault or sen_fault or missing_sources or not sync_ok:
        return FusionOutput(
            timestamp=ts, event_classification="UNKNOWN_OR_DEGRADED_DATA",
            supporting_evidence=evidence, source_timestamps=src_ts, data_quality=quality,
            unknown_event_status=True, escalation_recommendation="CHECK_SENSOR_AND_CAMERA_HEALTH_DO_NOT_ASSUME_SAFE",
        )

    return FusionOutput(
        timestamp=ts, event_classification="NOMINAL_MONITORING",
        supporting_evidence=evidence or ["all_modalities_nominal"], source_timestamps=src_ts,
        data_quality=quality, unknown_event_status=False, escalation_recommendation="CONTINUE_MONITORING",
    )

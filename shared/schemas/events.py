"""Shared Pydantic schemas for AGNI-PURVA, AGNI-NETRA, AGNI-FUSION, and AGNI-GUARD."""

from typing import Any
from pydantic import BaseModel, Field


class ModelVersionInfo(BaseModel):
    subsystem: str  # AGNI-PURVA | AGNI-NETRA | AGNI-FUSION | AGNI-GUARD
    model_id: str
    model_version: str
    status: str
    readiness: str = "experimental"


class UnifiedSensorEvent(BaseModel):
    location_id: str = "zone_a"
    sensor_id: str = "sensor_01"
    timestamp: str
    model_id: str
    model_version: str
    prediction: str
    confidence: float
    risk_level: str
    input_quality: str
    out_of_distribution_flag: bool = False
    explanation: str = ""


class UnifiedCameraEvent(BaseModel):
    location_id: str = "zone_a"
    camera_id: str = "cam_01"
    timestamp: str
    modality: str = "rgb"
    model_ids: list[str] = Field(default_factory=list)
    safety_state: str
    health_status: str
    fire_detected: bool = False
    smoke_detected: bool = False
    thermal_anomaly: bool = False
    max_confidence: float = 0.0
    detections: list[dict[str, Any]] = Field(default_factory=list)


class UnifiedFusionEvent(BaseModel):
    event_id: str
    fusion_timestamp: str
    location_id: str
    sensor_timestamp: str | None = None
    camera_timestamp: str | None = None
    time_delta_s: float | None = None
    sync_status: str
    purva_prediction: str | None = None
    purva_risk_level: str = "UNKNOWN"
    purva_pre_ignition_risk: float | None = None
    netra_safety_state: str = "MISSING"
    netra_fire_detected: bool = False
    netra_smoke_detected: bool = False
    netra_thermal_anomaly: bool = False
    netra_confidence: float | None = None
    confirmed_fire: bool = False
    predicted_risk_only: bool = False
    unified_state: str
    multimodal_confidence: float
    sensor_status: str
    camera_status: str
    ood_flag: bool = False
    degraded_flag: bool = False
    missing_modalities: list[str] = Field(default_factory=list)
    hardware_alarm_active: bool = False
    model_versions: dict[str, str] = Field(default_factory=dict)
    advisory_only: bool = True
    actuation_permitted: bool = False
    summary: str


class AuditLogEntry(BaseModel):
    audit_id: str
    timestamp: str
    event_id: str
    location_id: str
    unified_state: str
    priority_level: int
    directive: str
    human_escalation_required: bool
    certified_hardware_alarm: bool
    confirmed_fire: bool
    predicted_risk_only: bool
    actuation_permitted: bool = False
    model_versions: dict[str, str] = Field(default_factory=dict)
    reason: str

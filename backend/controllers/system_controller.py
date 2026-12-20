"""
AGNI-FUSION & AGNI-GUARD System Controller:
Correlates AGNI-PURVA and AGNI-NETRA events by location and timestamp while
preserving strict separation between predicted risk and confirmed fire,
and enforcing certified hardware alarm priority.
"""

import json
import uuid
import pandas as pd

from shared.config.settings import LOGS_DIR, MAX_SYNC_DELTA_S
from shared.schemas.events import AuditLogEntry, UnifiedCameraEvent, UnifiedFusionEvent, UnifiedSensorEvent
from shared.utils.time_utils import utc_now_iso

HISTORY_PATH = LOGS_DIR / "system_history.jsonl"
AUDIT_PATH = LOGS_DIR / "system_audit.jsonl"


class SystemFusionGuardController:
    fusion_version = "2.0.0-agni-fusion"
    guard_version = "2.0.0-agni-guard"

    def __init__(self, max_sync_delta_s: float = MAX_SYNC_DELTA_S):
        self.max_sync_delta_s = max_sync_delta_s
        self.history: list[UnifiedFusionEvent] = []
        self.audit_logs: list[AuditLogEntry] = []

    def correlate_and_guard(
        self,
        location_id: str,
        sensor_event: UnifiedSensorEvent | None = None,
        camera_event: UnifiedCameraEvent | None = None,
        certified_hardware_alarm: bool = False,
    ) -> tuple[UnifiedFusionEvent, AuditLogEntry]:
        now_ts = utc_now_iso()
        missing = []
        if sensor_event is None:
            missing.append("sensor")
        if camera_event is None:
            missing.append("camera")

        time_delta_s = None
        if sensor_event and camera_event:
            t_s = pd.to_datetime(sensor_event.timestamp, errors="coerce", utc=True)
            t_c = pd.to_datetime(camera_event.timestamp, errors="coerce", utc=True)
            if pd.notna(t_s) and pd.notna(t_c):
                time_delta_s = round(abs((t_s - t_c).total_seconds()), 3)
                sync_status = "SYNCHRONIZED" if time_delta_s <= self.max_sync_delta_s else "ASYNC_STALE"
            else:
                sync_status = "ASYNC_STALE"
        elif sensor_event:
            sync_status = "SENSOR_ONLY"
        elif camera_event:
            sync_status = "CAMERA_ONLY"
        else:
            sync_status = "NO_INPUTS"

        sensor_status = sensor_event.input_quality if sensor_event else "MISSING"
        camera_status = camera_event.health_status if camera_event else "MISSING"
        ood_flag = bool(
            (sensor_event and (sensor_event.out_of_distribution_flag or sensor_event.prediction == "UNKNOWN / UNCLASSIFIED"))
            or (camera_event and camera_event.safety_state == "UNKNOWN")
        )
        degraded_flag = bool(
            missing
            or sync_status == "ASYNC_STALE"
            or sensor_status in {"DEGRADED", "CRITICAL_DEGRADED", "MISSING"}
            or camera_status in {"DEGRADED", "CRITICAL_DEGRADED", "MISSING"}
        )

        netra_fire = bool(camera_event and camera_event.fire_detected)
        netra_smoke = bool(camera_event and camera_event.smoke_detected)
        netra_thermal = bool(camera_event and camera_event.thermal_anomaly)
        purva_elevated = bool(
            sensor_event and (
                sensor_event.risk_level in {"HIGH", "MEDIUM"}
                or sensor_event.prediction in {"FIRE", "ANOMALY", "ELECTRICAL_FAULT", "PRE_IGNITION_RISK"}
            )
        )
        confirmed_fire = bool(certified_hardware_alarm or netra_fire)
        predicted_risk_only = bool(purva_elevated and not confirmed_fire and not netra_smoke and not netra_thermal)

        if certified_hardware_alarm:
            unified_state = "CERTIFIED_HARDWARE_ALARM"
        elif netra_fire:
            unified_state = "CONFIRMED_FIRE"
        elif netra_smoke:
            unified_state = "CONFIRMED_SMOKE"
        elif netra_thermal:
            unified_state = "THERMAL_ANOMALY_OBSERVED"
        elif sensor_status == "CRITICAL_DEGRADED" or camera_status == "CRITICAL_DEGRADED" or sync_status == "NO_INPUTS":
            unified_state = "CRITICAL_DEGRADED"
        elif purva_elevated:
            unified_state = "PRE_IGNITION_RISK_ELEVATED"
        elif ood_flag:
            unified_state = "UNKNOWN_OR_OOD"
        else:
            unified_state = "NOMINAL"

        confs = []
        if sensor_event is not None:
            confs.append(sensor_event.confidence)
        if camera_event is not None and (camera_event.max_confidence > 0 or camera_event.health_status == "HEALTHY"):
            confs.append(camera_event.max_confidence if camera_event.max_confidence > 0 else 0.85)
        mm_conf = round(sum(confs) / len(confs), 4) if confs else 0.0

        versions = {"AGNI-FUSION": self.fusion_version, "AGNI-GUARD": self.guard_version}
        if sensor_event:
            versions[f"AGNI-PURVA:{sensor_event.model_id}"] = sensor_event.model_version
        if camera_event:
            versions["AGNI-NETRA"] = ",".join(camera_event.model_ids) if camera_event.model_ids else "2.0.0"

        fe = UnifiedFusionEvent(
            event_id=f"agni_{uuid.uuid4().hex[:10]}",
            fusion_timestamp=now_ts,
            location_id=location_id,
            sensor_timestamp=sensor_event.timestamp if sensor_event else None,
            camera_timestamp=camera_event.timestamp if camera_event else None,
            time_delta_s=time_delta_s,
            sync_status=sync_status,
            purva_prediction=sensor_event.prediction if sensor_event else None,
            purva_risk_level=sensor_event.risk_level if sensor_event else "UNKNOWN",
            purva_pre_ignition_risk=sensor_event.confidence if sensor_event else None,
            netra_safety_state=camera_event.safety_state if camera_event else "MISSING",
            netra_fire_detected=netra_fire,
            netra_smoke_detected=netra_smoke,
            netra_thermal_anomaly=netra_thermal,
            netra_confidence=camera_event.max_confidence if camera_event else None,
            confirmed_fire=confirmed_fire,
            predicted_risk_only=predicted_risk_only,
            unified_state=unified_state,
            multimodal_confidence=mm_conf,
            sensor_status=sensor_status,
            camera_status=camera_status,
            ood_flag=ood_flag,
            degraded_flag=degraded_flag,
            missing_modalities=missing,
            hardware_alarm_active=certified_hardware_alarm,
            model_versions=versions,
            advisory_only=True,
            actuation_permitted=False,
            summary=f"state={unified_state} | sync={sync_status}",
        )

        if certified_hardware_alarm:
            prio, directive, esc = 1, "CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE", True
            reason = "Certified physical fire alarm active; immediate unconditional priority."
        elif netra_fire:
            prio, directive, esc = 2, "NETRA_CONFIRMED_FIRE_HUMAN_VERIFY", True
            reason = f"AGNI-NETRA observed fire (conf={fe.netra_confidence}); human verification required."
        elif netra_smoke or netra_thermal:
            prio, directive, esc = 3, "NETRA_SMOKE_OR_THERMAL_ALERT_INSPECT", True
            reason = f"AGNI-NETRA observed smoke={netra_smoke}, thermal={netra_thermal}."
        elif predicted_risk_only:
            prio, directive, esc = 4, "PURVA_PRE_IGNITION_RISK_ADVISORY_INSPECT", True
            reason = "AGNI-PURVA elevated risk (NOT confirmed fire); inspect equipment."
        elif sensor_status == "CRITICAL_DEGRADED" or camera_status == "CRITICAL_DEGRADED" or ood_flag:
            prio, directive, esc = 5, "DEGRADED_OR_OOD_CHECK_HARDWARE", True
            reason = "Degraded or OOD input; never assume safe."
        else:
            prio, directive, esc = 6, "NOMINAL_MONITORING_ADVISORY", False
            reason = "Available modalities nominal."

        ae = AuditLogEntry(
            audit_id=f"aud_{uuid.uuid4().hex[:10]}",
            timestamp=now_ts,
            event_id=fe.event_id,
            location_id=location_id,
            unified_state=unified_state,
            priority_level=prio,
            directive=directive,
            human_escalation_required=esc,
            certified_hardware_alarm=certified_hardware_alarm,
            confirmed_fire=confirmed_fire,
            predicted_risk_only=predicted_risk_only,
            actuation_permitted=False,
            model_versions=versions,
            reason=reason,
        )

        self.history.append(fe)
        self.audit_logs.append(ae)
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(fe.model_dump_json() + "\n")
        with open(AUDIT_PATH, "a", encoding="utf-8") as f:
            f.write(ae.model_dump_json() + "\n")
        return fe, ae

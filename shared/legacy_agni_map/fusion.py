"""
AGNI-FUSION: Common Intelligence & Timestamp/Location Correlation Layer.
Correlates AGNI-PURVA sensor predictions with AGNI-NETRA visual/thermal detections
while keeping prediction risk strictly separate from observed fire/smoke.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from agni_map.schema import UnifiedCameraEvent, UnifiedFusionEvent, UnifiedSensorEvent

LOG_DIR = Path("/home/kundhan/Documents/data_FirePrediction/agni_map/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_PATH = LOG_DIR / "historical_events.jsonl"


class AgniFusionEngine:
    fusion_version = "1.0.0-agni-fusion"

    def __init__(self, max_sync_delta_s: float = 10.0):
        self.max_sync_delta_s = max_sync_delta_s
        self.latest_sensors_by_loc: dict[str, UnifiedSensorEvent] = {}
        self.latest_cameras_by_loc: dict[str, UnifiedCameraEvent] = {}
        self.history: list[UnifiedFusionEvent] = []
        self._load_existing_history()

    def _load_existing_history(self, limit: int = 200):
        if not HISTORY_PATH.exists():
            return
        lines = HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-limit:]
        for ln in lines:
            if not ln.strip():
                continue
            try:
                self.history.append(UnifiedFusionEvent(**json.loads(ln)))
            except Exception:
                continue

    def _append_history(self, ev: UnifiedFusionEvent):
        self.history.append(ev)
        if len(self.history) > 500:
            self.history = self.history[-500:]
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(ev.model_dump_json() + "\n")

    def correlate(
        self,
        location_id: str,
        sensor_event: UnifiedSensorEvent | None = None,
        camera_event: UnifiedCameraEvent | None = None,
        certified_hardware_alarm: bool = False,
        use_cached_peer: bool = True,
    ) -> UnifiedFusionEvent:
        now_ts = datetime.now(timezone.utc).isoformat()
        if sensor_event is not None:
            self.latest_sensors_by_loc[location_id] = sensor_event
        elif use_cached_peer:
            sensor_event = self.latest_sensors_by_loc.get(location_id)

        if camera_event is not None:
            self.latest_cameras_by_loc[location_id] = camera_event
        elif use_cached_peer:
            camera_event = self.latest_cameras_by_loc.get(location_id)

        missing_modalities: list[str] = []
        if sensor_event is None:
            missing_modalities.append("sensor")
        if camera_event is None:
            missing_modalities.append("camera")

        # Timestamp synchronization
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
            missing_modalities
            or sync_status == "ASYNC_STALE"
            or sensor_status in {"DEGRADED", "CRITICAL_DEGRADED", "MISSING"}
            or camera_status in {"DEGRADED", "CRITICAL_DEGRADED", "MISSING"}
        )

        # Strictly separate observed fire/smoke (AGNI-NETRA) from predicted risk (AGNI-PURVA)
        netra_fire = bool(camera_event and camera_event.fire_detected)
        netra_smoke = bool(camera_event and camera_event.smoke_detected)
        netra_thermal = bool(camera_event and camera_event.thermal_anomaly)
        purva_risk = sensor_event.confidence if sensor_event else None
        purva_risk_level = sensor_event.risk_level if sensor_event else "UNKNOWN"
        purva_pred = sensor_event.prediction if sensor_event else None

        confirmed_fire = bool(certified_hardware_alarm or netra_fire)
        purva_elevated = bool(
            sensor_event and (
                sensor_event.risk_level in {"HIGH", "MEDIUM"}
                or sensor_event.prediction in {"FIRE", "ANOMALY", "ELECTRICAL_FAULT", "PRE_IGNITION_RISK"}
            )
        )
        predicted_risk_only = bool(purva_elevated and not confirmed_fire and not netra_smoke and not netra_thermal)

        # Determine unified state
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

        # Transparent multimodal confidence (never fabricate missing channels)
        confs = []
        if sensor_event is not None:
            confs.append(sensor_event.confidence)
        if camera_event is not None and (camera_event.max_confidence > 0 or camera_event.health_status == "HEALTHY"):
            confs.append(camera_event.max_confidence if camera_event.max_confidence > 0 else 0.85)
        mm_conf = round(sum(confs) / len(confs), 4) if confs else 0.0

        model_versions = {"AGNI-FUSION": self.fusion_version}
        if sensor_event:
            model_versions[f"AGNI-PURVA:{sensor_event.model_id}"] = sensor_event.model_version
        if camera_event:
            model_versions["AGNI-NETRA"] = ",".join(camera_event.model_ids) if camera_event.model_ids else "2.0.0"

        summary_parts = [
            f"state={unified_state}",
            f"sync={sync_status}",
            f"purva={purva_pred or 'MISSING'}({purva_risk_level})",
            f"netra={camera_event.safety_state if camera_event else 'MISSING'}",
        ]
        if missing_modalities:
            summary_parts.append(f"missing={','.join(missing_modalities)}")

        ev = UnifiedFusionEvent(
            event_id=f"agni_{uuid.uuid4().hex[:10]}",
            fusion_timestamp=now_ts,
            location_id=location_id,
            sensor_timestamp=sensor_event.timestamp if sensor_event else None,
            camera_timestamp=camera_event.timestamp if camera_event else None,
            time_delta_s=time_delta_s,
            sync_status=sync_status,
            purva_prediction=purva_pred,
            purva_risk_level=purva_risk_level,
            purva_pre_ignition_risk=purva_risk,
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
            missing_modalities=missing_modalities,
            hardware_alarm_active=certified_hardware_alarm,
            model_versions=model_versions,
            advisory_only=True,
            actuation_permitted=False,
            summary=" | ".join(summary_parts),
        )
        self._append_history(ev)
        return ev

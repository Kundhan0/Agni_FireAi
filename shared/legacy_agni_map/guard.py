"""
AGNI-GUARD: Deterministic Safety Controller for AGNI MAP.
Enforces:
- Certified hardware alarm unconditional priority (Priority 1).
- Strict separation: AGNI-PURVA prediction risk NEVER escalates as confirmed fire.
- Missing/degraded/OOD cameras or sensors never return SAFE/NORMAL without warning.
- Advisory only: actuation_permitted is ALWAYS False.
- Persistent JSONL audit logging.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from agni_map.schema import AuditLogEntry, UnifiedFusionEvent

LOG_DIR = Path("/home/kundhan/Documents/data_FirePrediction/agni_map/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_LOG_PATH = LOG_DIR / "audit_log.jsonl"


class AgniGuardController:
    guard_version = "1.0.0-agni-guard"

    def __init__(self):
        self.audit_entries: list[AuditLogEntry] = []
        self._load_audit_log()

    def _load_audit_log(self, limit: int = 200):
        if not AUDIT_LOG_PATH.exists():
            return
        for ln in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()[-limit:]:
            if not ln.strip():
                continue
            try:
                self.audit_entries.append(AuditLogEntry(**json.loads(ln)))
            except Exception:
                continue

    def _write_audit(self, entry: AuditLogEntry):
        self.audit_entries.append(entry)
        if len(self.audit_entries) > 500:
            self.audit_entries = self.audit_entries[-500:]
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(entry.model_dump_json() + "\n")

    def evaluate(self, fusion_ev: UnifiedFusionEvent) -> AuditLogEntry:
        ts = datetime.now(timezone.utc).isoformat()
        versions = {**fusion_ev.model_versions, "AGNI-GUARD": self.guard_version}

        if fusion_ev.hardware_alarm_active:
            prio, directive, esc = 1, "CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE", True
            reason = "Certified physical fire alarm active; immediate unconditional priority."
        elif fusion_ev.netra_fire_detected:
            prio, directive, esc = 2, "NETRA_CONFIRMED_FIRE_HUMAN_VERIFY", True
            reason = f"AGNI-NETRA observed fire (conf={fusion_ev.netra_confidence}); advisory human verification."
        elif fusion_ev.netra_smoke_detected or fusion_ev.netra_thermal_anomaly:
            prio, directive, esc = 3, "NETRA_SMOKE_OR_THERMAL_ALERT_INSPECT", True
            reason = f"AGNI-NETRA observed smoke={fusion_ev.netra_smoke_detected}, thermal={fusion_ev.netra_thermal_anomaly}."
        elif fusion_ev.predicted_risk_only:
            prio, directive, esc = 4, "PURVA_PRE_IGNITION_RISK_ADVISORY_INSPECT", True
            reason = (
                f"AGNI-PURVA elevated risk ({fusion_ev.purva_prediction}, {fusion_ev.purva_risk_level}); "
                "NOT confirmed fire — inspect equipment/environment."
            )
        elif fusion_ev.sensor_status == "CRITICAL_DEGRADED" or fusion_ev.camera_status == "CRITICAL_DEGRADED" or fusion_ev.ood_flag:
            prio, directive, esc = 5, "DEGRADED_OR_OOD_CHECK_HARDWARE", True
            reason = (
                f"Degraded/OOD state (sensor={fusion_ev.sensor_status}, camera={fusion_ev.camera_status}, "
                f"ood={fusion_ev.ood_flag}); never assume safe."
            )
        else:
            prio, directive, esc = 6, "NOMINAL_MONITORING_ADVISORY", False
            reason = "Available modalities report nominal; advisory monitoring active."

        entry = AuditLogEntry(
            audit_id=f"aud_{uuid.uuid4().hex[:10]}",
            timestamp=ts,
            event_id=fusion_ev.event_id,
            location_id=fusion_ev.location_id,
            unified_state=fusion_ev.unified_state,
            priority_level=prio,
            directive=directive,
            human_escalation_required=esc,
            certified_hardware_alarm=fusion_ev.hardware_alarm_active,
            confirmed_fire=fusion_ev.confirmed_fire,
            predicted_risk_only=fusion_ev.predicted_risk_only,
            actuation_permitted=False,
            model_versions=versions,
            reason=reason,
        )
        self._write_audit(entry)
        return entry

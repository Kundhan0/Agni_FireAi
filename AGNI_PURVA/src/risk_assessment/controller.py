"""
Phase 9.8: Deterministic Safety Controller Interface (Simulated Only).
Enforces:
- Existing certified fire detection & alarm systems remain 100% independent (AI never delays certified alarms).
- Deterministic alarm priorities (CERTIFIED_HARDWARE > AI_FIRE > CHEMICAL_ANOMALY > ELECTRICAL_FAULT > UNKNOWN/SENSOR_FAULT).
- No real physical actuator control; returns structured advisory & human-escalation directives with audit logging.
"""

from datetime import datetime, timezone
from pydantic import BaseModel
from AGNI_PURVA.src.inference.schema import PredictionOutput


class SafetyDirective(BaseModel):
    timestamp: str
    experiment_id: str
    sensor_id: str
    priority_level: int  # 1 = highest (Certified Hardware), 5 = lowest (Advisory)
    directive: str
    human_escalation_required: bool
    certified_system_bypass: bool
    actuation_permitted: bool  # Always False in Phase 9 simulated interface
    audit_reason: str


class DeterministicSafetyController:
    def evaluate(self, ai_outputs: list[PredictionOutput], certified_hardware_alarm: bool = False) -> SafetyDirective:
        ts = datetime.now(timezone.utc).isoformat()
        exp_id = ai_outputs[0].experiment_id if ai_outputs else "unknown"
        sen_id = ai_outputs[0].sensor_id if ai_outputs else "unknown"

        # Rule 1: Certified hardware fire alarm ALWAYS takes immediate unconditional priority
        if certified_hardware_alarm:
            return SafetyDirective(
                timestamp=ts, experiment_id=exp_id, sensor_id=sen_id,
                priority_level=1,
                directive="CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE",
                human_escalation_required=True,
                certified_system_bypass=True,
                actuation_permitted=False,
                audit_reason="Certified physical fire alarm active; AI inference bypassed without delay.",
            )

        preds = {o.model_id: o for o in ai_outputs}
        any_crit = any(o.input_quality == "CRITICAL_DEGRADED" for o in ai_outputs)
        any_ood = any(o.out_of_distribution_flag or o.prediction == "UNKNOWN / UNCLASSIFIED" for o in ai_outputs)

        # Rule 2: Fire detection alert (Pipeline B)
        b = preds.get("pipeline_B_chemical_fire_ds05")
        if b and b.prediction == "FIRE" and b.confidence >= 0.65:
            return SafetyDirective(
                timestamp=ts, experiment_id=exp_id, sensor_id=sen_id,
                priority_level=2,
                directive="AI_FIRE_RISK_HIGH_HUMAN_VERIFICATION",
                human_escalation_required=True,
                certified_system_bypass=False,
                actuation_permitted=False,
                audit_reason=f"Pipeline B FIRE (conf={b.confidence}); escalate to operator for visual/physical verification.",
            )

        # Rule 3: Electrical / Equipment fault alert (Pipeline C or A)
        c = preds.get("pipeline_C_electrical_fault_ds15")
        a = preds.get("pipeline_A_anomaly_ds14")
        if (c and c.prediction == "ELECTRICAL_FAULT") or (a and a.prediction == "ANOMALY"):
            return SafetyDirective(
                timestamp=ts, experiment_id=exp_id, sensor_id=sen_id,
                priority_level=3,
                directive="EQUIPMENT_OR_ELECTRICAL_FAULT_INSPECT",
                human_escalation_required=True,
                certified_system_bypass=False,
                actuation_permitted=False,
                audit_reason="Electrical fault or mechanical anomaly detected; schedule maintenance inspection.",
            )

        # Rule 4: Sensor fault / Unknown OOD alert (never report degraded/unavailable as SAFE!)
        if any_crit or any_ood:
            return SafetyDirective(
                timestamp=ts, experiment_id=exp_id, sensor_id=sen_id,
                priority_level=4,
                directive="SENSOR_FAULT_OR_UNKNOWN_EVENT_CHECK_HARDWARE",
                human_escalation_required=True,
                certified_system_bypass=False,
                actuation_permitted=False,
                audit_reason="Input CRITICAL_DEGRADED or out-of-distribution; AI abstained.",
            )

        # Rule 5: Nominal advisory
        return SafetyDirective(
            timestamp=ts, experiment_id=exp_id, sensor_id=sen_id,
            priority_level=5,
            directive="NOMINAL_MONITORING_ADVISORY",
            human_escalation_required=False,
            certified_system_bypass=False,
            actuation_permitted=False,
            audit_reason="All active AI pipelines report normal within calibrated bounds.",
        )

"""
AGNI-PURVA Service Layer:
Loads and runs AGNI-PURVA sensor prediction models independently of AGNI-NETRA.
"""

from typing import Any
from AGNI_PURVA.src.inference.pipeline_A_anomaly import AnomalyDetectorA
from AGNI_PURVA.src.inference.pipeline_B_chemical_fire import ChemicalFireDetectorB
from AGNI_PURVA.src.inference.pipeline_C_electrical_fault import ElectricalFaultDetectorC
from AGNI_PURVA.src.inference.pipeline_D_preignition import PreIgnitionResearchD
from shared.schemas.events import ModelVersionInfo, UnifiedSensorEvent
from shared.utils.time_utils import utc_now_iso


PURVA_READINESS = {
    "pipeline_A_anomaly_ds14": "experimental_prototype_only",
    "pipeline_B_chemical_fire_ds05": "research_training",
    "pipeline_C_electrical_fault_ds15": "experimental_prototype_only",
    "pipeline_D_preignition_research_ds01": "more_data_required",
}


class PurvaService:
    def __init__(self):
        self.models: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.history: list[dict[str, Any]] = []
        for mid, cls in [
            ("pipeline_A_anomaly_ds14", AnomalyDetectorA),
            ("pipeline_B_chemical_fire_ds05", ChemicalFireDetectorB),
            ("pipeline_C_electrical_fault_ds15", ElectricalFaultDetectorC),
            ("pipeline_D_preignition_research_ds01", PreIgnitionResearchD),
        ]:
            try:
                self.models[mid] = cls()
            except Exception as exc:
                self.errors[mid] = str(exc)

    def list_models(self) -> list[ModelVersionInfo]:
        out = []
        for mid, mdl in self.models.items():
            out.append(ModelVersionInfo(
                subsystem="AGNI-PURVA",
                model_id=mid,
                model_version=getattr(mdl, "model_version", "1.0.0"),
                status="loaded",
                readiness=PURVA_READINESS.get(mid, "research"),
            ))
        for mid, err in self.errors.items():
            out.append(ModelVersionInfo(
                subsystem="AGNI-PURVA",
                model_id=mid,
                model_version="unavailable",
                status=f"error:{err}",
                readiness=PURVA_READINESS.get(mid, "research"),
            ))
        return out

    def predict(
        self,
        model_id: str,
        readings: dict[str, Any],
        location_id: str = "zone_a",
        sensor_id: str = "sensor_01",
        timestamp: str | None = None,
    ) -> UnifiedSensorEvent:
        ts = timestamp or utc_now_iso()
        mdl = self.models.get(model_id)
        if mdl is None:
            ev = UnifiedSensorEvent(
                location_id=location_id,
                sensor_id=sensor_id,
                timestamp=ts,
                model_id=model_id,
                model_version="unavailable",
                prediction="UNKNOWN / UNCLASSIFIED",
                confidence=0.0,
                risk_level="UNKNOWN",
                input_quality="CRITICAL_DEGRADED",
                out_of_distribution_flag=True,
                explanation=f"Model {model_id} unavailable: {self.errors.get(model_id, 'not_found')}",
            )
            self.history.append(ev.model_dump())
            return ev

        raw = mdl.predict_one(readings, timestamp=ts, experiment_id=location_id, sensor_id=sensor_id)
        ev = UnifiedSensorEvent(
            location_id=location_id,
            sensor_id=raw.sensor_id,
            timestamp=raw.timestamp,
            model_id=raw.model_id,
            model_version=raw.model_version,
            prediction=raw.prediction,
            confidence=raw.confidence,
            risk_level=raw.risk_level,
            input_quality=raw.input_quality,
            out_of_distribution_flag=raw.out_of_distribution_flag,
            explanation=raw.explanation,
        )
        self.history.append(ev.model_dump())
        if len(self.history) > 500:
            self.history = self.history[-500:]
        return ev

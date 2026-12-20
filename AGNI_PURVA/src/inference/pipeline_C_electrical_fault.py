"""Independent Inference Module for Pipeline C — Electrical Equipment Fault Classification (DS15)."""

import json
from pathlib import Path
import joblib
import numpy as np
from AGNI_PURVA.src.inference.schema import PredictionOutput, assess_input_and_ood, map_risk_level, utc_now_iso

MODEL_DIR = Path(__file__).resolve().parents[3] / "AGNI_PURVA/models/pipeline_C_electrical_fault"
FEATURES = ["temperature", "current", "voltage", "power"]


class ElectricalFaultDetectorC:
    model_id = "pipeline_C_electrical_fault_ds15"
    model_version = "1.0.0"

    def __init__(self):
        self.model = joblib.load(MODEL_DIR / "model.joblib")
        self.imputer = joblib.load(MODEL_DIR / "imputer.joblib")
        self.bounds = json.loads((MODEL_DIR / "train_feature_bounds.json").read_text())
        self.threshold = 0.5

    def predict_one(self, readings: dict, timestamp: str | None = None, experiment_id: str = "live", sensor_id: str = "default") -> PredictionOutput:
        vals, miss_cnt, quality, ood, reasons = assess_input_and_ood(readings, FEATURES, self.bounds)
        ts = timestamp or utc_now_iso()

        if quality == "CRITICAL_DEGRADED" or ood:
            return PredictionOutput(
                model_id=self.model_id, model_version=self.model_version, timestamp=ts,
                experiment_id=experiment_id, sensor_id=sensor_id,
                prediction="UNKNOWN / UNCLASSIFIED", confidence=0.0, risk_level="UNKNOWN",
                input_quality=quality, missing_sensor_count=miss_cnt, out_of_distribution_flag=ood,
                explanation=f"Abstained due to {quality}: {', '.join(reasons)}",
                limitations="Electrical fault detector ONLY (not fire prediction); trained on 10 rad/s PMSM inverter bench.",
            )

        X = self.imputer.transform(np.array([vals], dtype=float))
        prob = float(self.model.predict_proba(X)[0, 1])
        pred = "ELECTRICAL_FAULT" if prob >= self.threshold else "NORMAL"
        conf = round(max(prob, 1.0 - prob), 4)

        return PredictionOutput(
            model_id=self.model_id, model_version=self.model_version, timestamp=ts,
            experiment_id=experiment_id, sensor_id=sensor_id,
            prediction=pred, confidence=conf, risk_level=map_risk_level(prob, pred),
            input_quality=quality, missing_sensor_count=miss_cnt, out_of_distribution_flag=ood,
            explanation=f"P(electrical_fault)={prob:.4f} (90.4% weight on NTC temp)" + (f"; warnings={reasons}" if reasons else ""),
            limitations="Test set only verified F7 overheating vs F0 normal; does not predict fire.",
        )

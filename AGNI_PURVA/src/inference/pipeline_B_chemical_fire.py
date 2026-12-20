"""Independent Inference Module for Pipeline B — Chemical Fire vs Nuisance (DS05)."""

import json
from pathlib import Path
import joblib
import numpy as np
from AGNI_PURVA.src.inference.schema import PredictionOutput, assess_input_and_ood, map_risk_level, utc_now_iso

MODEL_DIR = Path(__file__).resolve().parents[3] / "AGNI_PURVA/models/pipeline_B_chemical_fire"
RAW_FEATURES = ["co", "co2", "voc"]


class ChemicalFireDetectorB:
    model_id = "pipeline_B_chemical_fire_ds05"
    model_version = "1.0.0"

    def __init__(self):
        self.model = joblib.load(MODEL_DIR / "model.joblib")
        self.imputer = joblib.load(MODEL_DIR / "imputer.joblib")
        self.scaler = joblib.load(MODEL_DIR / "scaler.joblib")
        self.bounds = json.loads((MODEL_DIR / "train_feature_bounds.json").read_text())
        self.log = json.loads((MODEL_DIR / "train_log.json").read_text())
        self.threshold = float(self.log.get("val_tuned_threshold", 0.5))

    def predict_window(self, window_readings: list[dict], timestamp: str | None = None, experiment_id: str = "live", sensor_id: str = "default") -> PredictionOutput:
        ts = timestamp or utc_now_iso()
        if not window_readings:
            return PredictionOutput(
                model_id=self.model_id, model_version=self.model_version, timestamp=ts,
                experiment_id=experiment_id, sensor_id=sensor_id,
                prediction="UNKNOWN / UNCLASSIFIED", confidence=0.0, risk_level="UNKNOWN",
                input_quality="CRITICAL_DEGRADED", missing_sensor_count=len(RAW_FEATURES), out_of_distribution_flag=False,
                explanation="Empty sensor window provided.",
                limitations="Requires 10-step chemical sensor window (co, co2, voc).",
            )

        last_r = window_readings[-1]
        _, miss_cnt, quality, ood, reasons = assess_input_and_ood(last_r, RAW_FEATURES, self.bounds)
        if quality == "CRITICAL_DEGRADED" or ood:
            return PredictionOutput(
                model_id=self.model_id, model_version=self.model_version, timestamp=ts,
                experiment_id=experiment_id, sensor_id=sensor_id,
                prediction="UNKNOWN / UNCLASSIFIED", confidence=0.0, risk_level="UNKNOWN",
                input_quality=quality, missing_sensor_count=miss_cnt, out_of_distribution_flag=ood,
                explanation=f"Abstained due to {quality}: {', '.join(reasons)}",
                limitations="DS05 trained on conditioned MOX/NDIR/PID sensor voltages, not calibrated ppm.",
            )

        mat = np.array([[r.get(f, np.nan) for f in RAW_FEATURES] for r in window_readings], dtype=float)
        mat_sc = self.scaler.transform(self.imputer.transform(mat))
        feat_vec = np.concatenate([mat_sc[-1], mat_sc.mean(axis=0), mat_sc.std(axis=0), mat_sc[-1] - mat_sc[0]]).reshape(1, -1)
        prob = float(self.model.predict_proba(feat_vec)[0, 1])
        pred = "FIRE" if prob >= self.threshold else "NUISANCE_OR_NONFIRE"
        conf = round(max(prob, 1.0 - prob), 4)

        return PredictionOutput(
            model_id=self.model_id, model_version=self.model_version, timestamp=ts,
            experiment_id=experiment_id, sensor_id=sensor_id,
            prediction=pred, confidence=conf, risk_level=map_risk_level(prob, pred),
            input_quality=quality, missing_sensor_count=miss_cnt, out_of_distribution_flag=ood,
            explanation=f"P(fire)={prob:.4f} vs val_thr={self.threshold:.3f} over {len(window_readings)}-step window",
            limitations="Trained on DS05 smoldering fires vs chemical/steam nuisances; CO/CO2 are conditioned voltages.",
        )

    def predict_one(self, readings: dict, timestamp: str | None = None, experiment_id: str = "live", sensor_id: str = "default") -> PredictionOutput:
        return self.predict_window([readings], timestamp=timestamp, experiment_id=experiment_id, sensor_id=sensor_id)

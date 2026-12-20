"""Independent Inference Module for Pipeline A — Industrial Sensor Anomaly Detection (DS14)."""

import json
from pathlib import Path
import joblib
import numpy as np
from AGNI_PURVA.src.inference.schema import PredictionOutput, assess_input_and_ood, map_risk_level, utc_now_iso

MODEL_DIR = Path(__file__).resolve().parents[3] / "AGNI_PURVA/models/pipeline_A_anomaly"
FEATURES = ["temperature", "current", "voltage", "power", "vibration", "pressure"]


class AnomalyDetectorA:
    model_id = "pipeline_A_anomaly_ds14"
    model_version = "1.0.0"

    def __init__(self):
        self.model = joblib.load(MODEL_DIR / "model.joblib")
        self.imputer = joblib.load(MODEL_DIR / "imputer.joblib")
        self.scaler = joblib.load(MODEL_DIR / "scaler.joblib")
        self.bounds = json.loads((MODEL_DIR / "train_feature_bounds.json").read_text())
        self.log = json.loads((MODEL_DIR / "train_log.json").read_text())
        self.threshold = float(self.log.get("val_tuned_threshold", 0.0))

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
                limitations="DS14 Isolation Forest is an experimental prototype for pump/valve anomalies only (not fire).",
            )

        X = np.array([vals], dtype=float)
        X_imp = self.imputer.transform(X)
        X_sc = self.scaler.transform(X_imp)
        raw_score = float(-self.model.decision_function(X_sc)[0])
        # Map decision_function score around threshold to [0, 1] via logistic transform
        prob = float(1.0 / (1.0 + np.exp(-5.0 * (raw_score - self.threshold))))
        pred = "ANOMALY" if raw_score >= self.threshold else "NORMAL"
        conf = round(max(prob, 1.0 - prob), 4)

        return PredictionOutput(
            model_id=self.model_id, model_version=self.model_version, timestamp=ts,
            experiment_id=experiment_id, sensor_id=sensor_id,
            prediction=pred, confidence=conf, risk_level=map_risk_level(prob, pred),
            input_quality=quality, missing_sensor_count=miss_cnt, out_of_distribution_flag=ood,
            explanation=f"IF anomaly_score={raw_score:.4f} vs val_thr={self.threshold:.4f}" + (f"; warnings={reasons}" if reasons else ""),
            limitations="High FPR on unseen valve regimes without >=10s smoothing; does not detect fire or gas.",
        )

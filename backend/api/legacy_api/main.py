"""
Phase 9.7: Central Sensor Inference FastAPI Service for Suraksha.
Endpoints:
  - POST /api/v1/sensors/predict
  - POST /api/v1/sensors/batch-predict
  - GET  /api/v1/models
  - GET  /api/v1/models/{model_id}/status
  - GET  /api/v1/health
  - GET  /api/v1/metrics
"""

import logging
import sys
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from inference.pipeline_A_anomaly import AnomalyDetectorA
from inference.pipeline_B_chemical_fire import ChemicalFireDetectorB
from inference.pipeline_C_electrical_fault import ElectricalFaultDetectorC
from inference.pipeline_D_preignition import PreIgnitionResearchD
from inference.schema import PredictionOutput
from safety_controller.controller import DeterministicSafetyController, SafetyDirective
from api.camera_routes import router as camera_router
from camera.api.routes import router as netra_router
from agni_map.api_routes import router as agni_map_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("suraksha.api")

app = FastAPI(title="AGNI MAP — Unified Multimodal Fire Intelligence API", version="2.0.0-advisory")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(camera_router)
app.include_router(netra_router)
app.include_router(agni_map_router)

# Load independent modules safely
MODELS: dict[str, Any] = {}
MODEL_ERRORS: dict[str, str] = {}
for mid, cls in [
    ("pipeline_A_anomaly_ds14", AnomalyDetectorA),
    ("pipeline_B_chemical_fire_ds05", ChemicalFireDetectorB),
    ("pipeline_C_electrical_fault_ds15", ElectricalFaultDetectorC),
    ("pipeline_D_preignition_research_ds01", PreIgnitionResearchD),
]:
    try:
        MODELS[mid] = cls()
    except Exception as e:
        MODEL_ERRORS[mid] = str(e)
        logger.error("Failed loading %s: %s", mid, e)

SAFETY_CTRL = DeterministicSafetyController()
METRICS = {"total_requests": 0, "total_predictions": 0, "unknown_or_degraded_count": 0, "model_errors": 0}


class SensorPayload(BaseModel):
    model_id: str = Field(..., description="Target pipeline ID")
    experiment_id: str = "live_session"
    sensor_id: str = "sensor_01"
    timestamp: str | None = None
    readings: dict[str, Any]
    certified_hardware_alarm: bool = False


class BatchSensorPayload(BaseModel):
    model_id: str
    experiment_id: str = "live_session"
    sensor_id: str = "sensor_01"
    records: list[dict[str, Any]]  # Each item may include 'timestamp' and sensor keys
    certified_hardware_alarm: bool = False


class PredictResponse(BaseModel):
    prediction: PredictionOutput
    safety_directive: SafetyDirective
    timestamp_warnings: list[str] = []


def validate_timestamps(timestamps: list[str | None]) -> list[str]:
    warnings = []
    parsed = [pd.to_datetime(t, errors="coerce", utc=True) if t else pd.NaT for t in timestamps]
    if any(pd.isna(p) for p in parsed):
        warnings.append("missing_or_unparseable_timestamp")
        return warnings
    if len(parsed) >= 2:
        diffs = [(parsed[i] - parsed[i - 1]).total_seconds() for i in range(1, len(parsed))]
        if any(d <= 0 for d in diffs):
            warnings.append("non_monotonic_timestamp_order")
        if any(d > 15.0 for d in diffs):
            warnings.append(f"timestamp_gap_detected_max_{max(diffs):.1f}s")
    return warnings


@app.get("/api/v1/health")
def health():
    status = "healthy" if not MODEL_ERRORS else "degraded"
    return {"status": status, "loaded_models": list(MODELS.keys()), "failed_models": MODEL_ERRORS}


@app.get("/api/v1/models")
def list_models():
    return {
        "models": [
            {"model_id": mid, "model_version": m.model_version, "status": "loaded"}
            for mid, m in MODELS.items()
        ] + [{"model_id": mid, "status": "unavailable", "error": err} for mid, err in MODEL_ERRORS.items()]
    }


@app.get("/api/v1/models/{model_id}/status")
def model_status(model_id: str):
    if model_id in MODELS:
        m = MODELS[model_id]
        return {"model_id": model_id, "model_version": m.model_version, "status": "loaded"}
    if model_id in MODEL_ERRORS:
        return {"model_id": model_id, "status": "unavailable", "error": MODEL_ERRORS[model_id]}
    raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")


@app.get("/api/v1/metrics")
def get_metrics():
    return METRICS


@app.post("/api/v1/sensors/predict", response_model=PredictResponse)
def predict(payload: SensorPayload):
    METRICS["total_requests"] += 1
    if payload.model_id not in MODELS:
        METRICS["model_errors"] += 1
        # Never represent an unavailable model as normal/safe!
        raise HTTPException(status_code=503, detail=f"Model '{payload.model_id}' unavailable; cannot classify as safe.")

    ts_warn = validate_timestamps([payload.timestamp])
    try:
        m = MODELS[payload.model_id]
        out: PredictionOutput = m.predict_one(
            payload.readings, timestamp=payload.timestamp,
            experiment_id=payload.experiment_id, sensor_id=payload.sensor_id,
        )
    except Exception as e:
        METRICS["model_errors"] += 1
        raise HTTPException(status_code=500, detail=f"Inference failure: {e}")

    METRICS["total_predictions"] += 1
    if out.prediction == "UNKNOWN / UNCLASSIFIED" or out.input_quality != "GOOD":
        METRICS["unknown_or_degraded_count"] += 1

    directive = SAFETY_CTRL.evaluate([out], certified_hardware_alarm=payload.certified_hardware_alarm)
    logger.info("predict model=%s pred=%s quality=%s directive=%s", out.model_id, out.prediction, out.input_quality, directive.directive)
    return PredictResponse(prediction=out, safety_directive=directive, timestamp_warnings=ts_warn)


@app.post("/api/v1/sensors/batch-predict")
def batch_predict(payload: BatchSensorPayload):
    METRICS["total_requests"] += 1
    if payload.model_id not in MODELS:
        METRICS["model_errors"] += 1
        raise HTTPException(status_code=503, detail=f"Model '{payload.model_id}' unavailable; cannot classify as safe.")

    ts_list = [r.get("timestamp") for r in payload.records]
    ts_warn = validate_timestamps(ts_list)
    m = MODELS[payload.model_id]

    if payload.model_id == "pipeline_B_chemical_fire_ds05":
        out = m.predict_window(payload.records, timestamp=ts_list[-1] if ts_list else None, experiment_id=payload.experiment_id, sensor_id=payload.sensor_id)
        preds = [out]
    else:
        preds = [
            m.predict_one(r, timestamp=r.get("timestamp"), experiment_id=payload.experiment_id, sensor_id=payload.sensor_id)
            for r in payload.records
        ]

    METRICS["total_predictions"] += len(preds)
    directive = SAFETY_CTRL.evaluate(preds, certified_hardware_alarm=payload.certified_hardware_alarm)
    return {"predictions": [p.model_dump() for p in preds], "safety_directive": directive.model_dump(), "timestamp_warnings": ts_warn}


# Serve compiled AGNI MAP React dashboard if built
_DASHBOARD_DIST = BASE_DIR / "dashboard" / "dist"
if _DASHBOARD_DIST.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(_DASHBOARD_DIST), html=True), name="agni-map-dashboard")

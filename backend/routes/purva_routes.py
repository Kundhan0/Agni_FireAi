"""
AGNI-PURVA FastAPI Router (/api/v1/purva/*).
Operates independently without importing AGNI-NETRA.
"""

from typing import Any
from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.services.purva_service import PurvaService

router = APIRouter(prefix="/api/v1/purva", tags=["agni-purva"])
_SERVICE: PurvaService | None = None


def get_purva_service() -> PurvaService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = PurvaService()
    return _SERVICE


class PurvaPredictRequest(BaseModel):
    model_id: str = "pipeline_B_chemical_fire_ds05"
    location_id: str = "zone_a"
    sensor_id: str = "sensor_01"
    timestamp: str | None = None
    readings: dict[str, Any] = Field(default_factory=dict)


@router.get("/health")
def purva_health():
    svc = get_purva_service()
    return {
        "subsystem": "AGNI-PURVA",
        "status": "healthy" if not svc.errors else "degraded",
        "loaded_models": list(svc.models.keys()),
        "failed_models": svc.errors,
    }


@router.get("/models")
def purva_models():
    return {"models": [m.model_dump() for m in get_purva_service().list_models()]}


@router.post("/ingest")
def purva_ingest(req: PurvaPredictRequest):
    ev = get_purva_service().predict(req.model_id, req.readings, req.location_id, req.sensor_id, req.timestamp)
    return {"ingested": True, "event": ev.model_dump()}


@router.post("/predict/fire-risk")
def purva_predict_fire_risk(req: PurvaPredictRequest):
    ev = get_purva_service().predict("pipeline_B_chemical_fire_ds05", req.readings, req.location_id, req.sensor_id, req.timestamp)
    return ev.model_dump()


@router.post("/predict/anomaly")
def purva_predict_anomaly(req: PurvaPredictRequest):
    ev = get_purva_service().predict("pipeline_A_anomaly_ds14", req.readings, req.location_id, req.sensor_id, req.timestamp)
    return ev.model_dump()


@router.post("/predict/electrical-fault")
def purva_predict_electrical(req: PurvaPredictRequest):
    ev = get_purva_service().predict("pipeline_C_electrical_fault_ds15", req.readings, req.location_id, req.sensor_id, req.timestamp)
    return ev.model_dump()


@router.get("/history")
def purva_history(limit: int = 50):
    hist = get_purva_service().history[-limit:]
    return {"total": len(get_purva_service().history), "events": list(reversed(hist))}

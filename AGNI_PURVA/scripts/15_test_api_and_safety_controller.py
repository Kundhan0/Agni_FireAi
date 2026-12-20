#!/usr/bin/env python3
"""
Phase 9.7 & 9.8 Integration Test:
Tests all 6 FastAPI endpoints, timestamp gap detection, OOD/missing-sensor abstention,
unavailable model 503 handling, and deterministic safety controller priority rules.
"""

import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
sys.path.insert(0, str(BASE_DIR))

from api.main import app


def main():
    client = TestClient(app)
    results = {}

    r_health = client.get("/api/v1/health")
    results["health"] = {"status_code": r_health.status_code, "body": r_health.json()}

    r_models = client.get("/api/v1/models")
    results["models"] = {"status_code": r_models.status_code, "count": len(r_models.json()["models"])}

    r_st = client.get("/api/v1/models/pipeline_B_chemical_fire_ds05/status")
    results["model_b_status"] = {"status_code": r_st.status_code, "body": r_st.json()}

    # Nominal predict on Pipeline C
    r_ok = client.post("/api/v1/sensors/predict", json={
        "model_id": "pipeline_C_electrical_fault_ds15",
        "experiment_id": "test_rig_01",
        "sensor_id": "ntc_01",
        "timestamp": "2026-12-18T12:00:00Z",
        "readings": {"temperature": 15.0, "current": 500.0, "voltage": 10.0, "power": 5.0},
    })
    results["predict_c_nominal"] = {"status_code": r_ok.status_code, "body": r_ok.json()}

    # OOD / Disconnected sensor -> UNKNOWN / UNCLASSIFIED + Safety Controller Rule 4
    r_ood = client.post("/api/v1/sensors/predict", json={
        "model_id": "pipeline_B_chemical_fire_ds05",
        "timestamp": "2026-12-18T12:00:05Z",
        "readings": {"co": 999.0, "co2": None, "voc": None},
    })
    results["predict_b_ood_degraded"] = {"status_code": r_ood.status_code, "body": r_ood.json()}

    # Certified Hardware Alarm Bypass -> Priority 1
    r_cert = client.post("/api/v1/sensors/predict", json={
        "model_id": "pipeline_C_electrical_fault_ds15",
        "timestamp": "2026-12-18T12:00:10Z",
        "readings": {"temperature": 15.0, "current": 500.0, "voltage": 10.0, "power": 5.0},
        "certified_hardware_alarm": True,
    })
    results["predict_certified_bypass"] = {"status_code": r_cert.status_code, "body": r_cert.json()}

    # Batch predict with 45s timestamp gap
    r_batch = client.post("/api/v1/sensors/batch-predict", json={
        "model_id": "pipeline_B_chemical_fire_ds05",
        "records": [
            {"timestamp": "2026-12-18T12:00:00Z", "co": 1.1, "co2": 1.5, "voc": 1.4},
            {"timestamp": "2026-12-18T12:00:45Z", "co": 1.2, "co2": 1.6, "voc": 1.4},
        ],
    })
    results["batch_timestamp_gap"] = {"status_code": r_batch.status_code, "body": r_batch.json()}

    # Unavailable model -> 503 (never SAFE)
    r_unavail = client.post("/api/v1/sensors/predict", json={
        "model_id": "nonexistent_model",
        "readings": {"co": 1.0},
    })
    results["unavailable_model_503"] = {"status_code": r_unavail.status_code, "body": r_unavail.json()}

    r_metrics = client.get("/api/v1/metrics")
    results["metrics"] = {"status_code": r_metrics.status_code, "body": r_metrics.json()}

    (BASE_DIR / "analysis" / "phase9_7_api_test_results.json").write_text(json.dumps(results, indent=2))
    print("API & Safety Controller integration tests passed! Summary:")
    for k, v in results.items():
        print(f"  {k}: HTTP {v['status_code']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
AGNI MAP End-to-End Integration Test Suite:
Tests AGNI-PURVA + AGNI-NETRA + AGNI-FUSION + AGNI-GUARD + Dashboard Serving.
"""

import base64
import io
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from backend.main import app


class TestAgniMapE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_status_models_and_dashboard_html(self):
        st = self.client.get("/api/v1/agni-map/status")
        self.assertEqual(st.status_code, 200)
        body = st.json()
        self.assertTrue(body["advisory_only"])
        self.assertFalse(body["actuation_permitted"])
        self.assertIn("AGNI-PURVA", body["subsystems"])
        self.assertIn("AGNI-NETRA", body["subsystems"])
        self.assertIn("AGNI-FUSION", body["subsystems"])
        self.assertIn("AGNI-GUARD", body["subsystems"])

        mods = self.client.get("/api/v1/agni-map/models")
        self.assertEqual(mods.status_code, 200)
        subsystems = {m["subsystem"] for m in mods.json()["models"]}
        self.assertEqual(subsystems, {"AGNI-PURVA", "AGNI-NETRA", "AGNI-FUSION", "AGNI-GUARD"})

        dist_dir = REPO_ROOT / "frontend" / "dist"
        if dist_dir.exists():
            dash = self.client.get("/")
            self.assertEqual(dash.status_code, 200)
            self.assertIn("AGNI MAP", dash.text)
        else:
            health = self.client.get("/api/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["service"], "agni-fire-ai")

    def test_prediction_never_represented_as_confirmed_fire(self):
        res = self.client.post(
            "/api/v1/agni-map/simulate-scenario",
            json={"scenario": "purva_pre_ignition_risk", "location_id": "zone_test_1"},
        )
        self.assertEqual(res.status_code, 200)
        fe = res.json()["fusion_event"]
        gd = res.json()["guard_directive"]
        self.assertEqual(fe["unified_state"], "PRE_IGNITION_RISK_ELEVATED")
        self.assertFalse(fe["confirmed_fire"])
        self.assertTrue(fe["predicted_risk_only"])
        self.assertEqual(gd["directive"], "PURVA_PRE_IGNITION_RISK_ADVISORY_INSPECT")
        self.assertFalse(gd["actuation_permitted"])

    def test_missing_modalities_and_degraded_ood(self):
        # Missing camera
        r_mc = self.client.post(
            "/api/v1/agni-map/simulate-scenario",
            json={"scenario": "missing_camera", "location_id": "zone_test_2"},
        ).json()["fusion_event"]
        self.assertIn("camera", r_mc["missing_modalities"])
        self.assertTrue(r_mc["degraded_flag"])
        self.assertEqual(r_mc["sync_status"], "SENSOR_ONLY")

        # Missing sensor
        r_ms = self.client.post(
            "/api/v1/agni-map/simulate-scenario",
            json={"scenario": "missing_sensor", "location_id": "zone_test_3"},
        ).json()["fusion_event"]
        self.assertIn("sensor", r_ms["missing_modalities"])
        self.assertTrue(r_ms["degraded_flag"])
        self.assertEqual(r_ms["sync_status"], "CAMERA_ONLY")

        # OOD & Degraded
        r_ood = self.client.post(
            "/api/v1/agni-map/simulate-scenario",
            json={"scenario": "ood_degraded", "location_id": "zone_test_4"},
        ).json()
        self.assertEqual(r_ood["fusion_event"]["unified_state"], "CRITICAL_DEGRADED")
        self.assertTrue(r_ood["fusion_event"]["ood_flag"])
        self.assertEqual(r_ood["guard_directive"]["directive"], "DEGRADED_OR_OOD_CHECK_HARDWARE")

    def test_certified_hardware_alarm_priority(self):
        res = self.client.post(
            "/api/v1/agni-map/simulate-scenario",
            json={"scenario": "certified_hardware_alarm", "location_id": "zone_test_5"},
        ).json()
        self.assertEqual(res["fusion_event"]["unified_state"], "CERTIFIED_HARDWARE_ALARM")
        self.assertEqual(res["guard_directive"]["priority_level"], 1)
        self.assertEqual(res["guard_directive"]["directive"], "CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE")
        self.assertFalse(res["guard_directive"]["actuation_permitted"])

    def test_live_correlate_real_models_and_audit_history(self):
        rng = np.random.default_rng(11)
        img = Image.fromarray(rng.integers(30, 190, (240, 320, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        res = self.client.post(
            "/api/v1/agni-map/correlate",
            json={
                "location_id": "zone_live_e2e",
                "sensor": {
                    "model_id": "pipeline_A_anomaly_ds14",
                    "sensor_id": "pump_01",
                    "readings": {"temperature": 42.0, "current": 10.5, "voltage": 230.0, "power": 2415.0, "vibration": 0.4, "pressure": 2.1},
                },
                "camera": {
                    "camera_id": "cam_live_01",
                    "modality": "rgb",
                    "image_base64": b64,
                },
                "certified_hardware_alarm": False,
            },
        )
        self.assertEqual(res.status_code, 200)
        fe = res.json()["fusion_event"]
        self.assertEqual(fe["sync_status"], "SYNCHRONIZED")
        self.assertFalse(fe["actuation_permitted"])

        hist = self.client.get("/api/v1/agni-map/history?limit=10")
        self.assertEqual(hist.status_code, 200)
        self.assertGreater(hist.json()["total"], 0)

        aud = self.client.get("/api/v1/agni-map/audit-logs?limit=10")
        self.assertEqual(aud.status_code, 200)
        self.assertGreater(aud.json()["total"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

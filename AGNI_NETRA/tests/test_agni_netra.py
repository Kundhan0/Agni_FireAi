#!/usr/bin/env python3
"""
AGNI-NETRA Unit and FastAPI Integration Tests.
"""

import io
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, "/home/kundhan/Documents/data_FirePrediction")
from camera.inference.camera_health import CameraHealthMonitor
from camera.inference.event_tracker import EventTracker
from camera.inference.camera_manager import CameraManager
from api.main import app


CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")


class TestAgniNetra(unittest.TestCase):
    def test_disconnected_camera_is_critical_degraded(self):
        cm = CameraManager()
        res = cm.process_frame(None, camera_id="test_disc", frame_id="0")
        self.assertEqual(res["safety_state"], "CRITICAL_DEGRADED")
        self.assertEqual(res["health"]["status"], "CRITICAL_DEGRADED")
        self.assertEqual(res["health"]["reason"], "camera_disconnected_no_frame")

    def test_blank_frame_is_critical_degraded(self):
        cm = CameraManager()
        blank = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
        res = cm.process_frame(blank, camera_id="test_blank", frame_id="0")
        self.assertEqual(res["safety_state"], "CRITICAL_DEGRADED")
        self.assertEqual(res["health"]["status"], "CRITICAL_DEGRADED")
        self.assertIn("blank_or_constant_frame", res["health"]["warnings"])

    def test_frozen_stream_detected(self):
        hm = CameraHealthMonitor()
        rng = np.random.default_rng(42)
        frame = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
        statuses = [hm.check(frame, "cam_f") for _ in range(3)]
        self.assertEqual(statuses[-1]["status"], "CRITICAL_DEGRADED")
        self.assertIn("frozen_video_frame", statuses[-1]["warnings"])

    def test_event_tracker_persistence(self):
        et = EventTracker(persistence_frames=2, cooldown_s=5.0)
        # Single isolated frame should NOT confirm an event
        r1 = et.update("cam_e", "2026-01-01T00:00:00Z", [{"class_name": "fire", "confidence": 0.85}], "HEALTHY")
        self.assertEqual(len(r1["active_events"]), 0)
        # Reset via NORMAL
        et.update("cam_e", "2026-01-01T00:00:01Z", [], "HEALTHY")
        # Two consecutive frames SHOULD confirm an event
        et.update("cam_e", "2026-01-01T00:00:02Z", [{"class_name": "fire", "confidence": 0.80}], "HEALTHY")
        r2 = et.update("cam_e", "2026-01-01T00:00:03Z", [{"class_name": "fire", "confidence": 0.88}], "HEALTHY")
        self.assertEqual(len(r2["active_events"]), 1)
        self.assertEqual(r2["active_events"][0]["class_name"], "fire")
        self.assertEqual(r2["active_events"][0]["frame_hits"], 2)

    def test_api_endpoints(self):
        client = TestClient(app)

        # Existing sensor health endpoint must remain intact
        h = client.get("/api/v1/health")
        self.assertEqual(h.status_code, 200)

        # AGNI-NETRA status, models, events, metrics
        self.assertEqual(client.get("/api/v1/netra/status").status_code, 200)
        models_resp = client.get("/api/v1/netra/models")
        self.assertEqual(models_resp.status_code, 200)
        model_ids = [m["model_id"] for m in models_resp.json()["models"]]
        self.assertIn("agni_netra_fire_yolo", model_ids)
        self.assertIn("agni_netra_smoke_yolo", model_ids)
        self.assertEqual(client.get("/api/v1/netra/events").status_code, 200)
        self.assertEqual(client.get("/api/v1/netra/metrics").status_code, 200)

        # Image upload detection
        rng = np.random.default_rng(7)
        img = Image.fromarray(rng.integers(20, 200, (240, 320, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        det = client.post(
            "/api/v1/netra/image/detect",
            files={"file": ("test.jpg", buf, "image/jpeg")},
            data={"camera_id": "test_api_cam", "modality": "rgb"},
        )
        self.assertEqual(det.status_code, 200)
        body = det.json()
        self.assertIn(body["safety_state"], {"NORMAL", "FIRE_DETECTED", "SMOKE_DETECTED", "CRITICAL_DEGRADED", "UNKNOWN"})

        # Disconnected live camera frame
        disc = client.post("/api/v1/netra/camera/frame", json={"camera_id": "test_disc_api", "frame_id": "1"})
        self.assertEqual(disc.status_code, 200)
        self.assertEqual(disc.json()["safety_state"], "CRITICAL_DEGRADED")

        # Video upload analysis using a small CAM01 clip if present
        vids = sorted((CAM_DIR / "raw/CAM01_firesense_videos/fire_videos.1406/pos").rglob("*.avi"))
        if vids:
            with open(vids[0], "rb") as f:
                vres = client.post(
                    "/api/v1/netra/video/analyze",
                    files={"file": (vids[0].name, f, "video/x-msvideo")},
                    data={"camera_id": "test_vid_api", "base_fps": "0.5", "max_frames": "5"},
                )
            self.assertEqual(vres.status_code, 200)
            self.assertGreater(vres.json()["frames_sampled"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

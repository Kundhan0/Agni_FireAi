#!/usr/bin/env python3
"""
AGNI MAP Restructuring Verification Suite (12 Required Checks):
1. File-count & manifest verification
2. SHA256 checksum verification of migrated artifacts
3. Dataset integrity checks (DS01-DS20 & CAM01-CAM15)
4. Model weight existence checks
5. Python import checks
6. Dependency & CUDA GPU verification
7. Independent API startup tests (AGNI_MODE=purva, AGNI_MODE=netra)
8. Combined API integration tests (/api/v1/purva/*, /api/v1/netra/*, /api/v1/system/*, /)
9. Model loading tests
10. Inference regression tests (original vs restructured AGNI_MAP)
11. Cross-module dependency isolation checks
12. Raw dataset immutability verification
"""

import csv
import hashlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from fastapi.testclient import TestClient

ORIG_ROOT = Path("/home/kundhan/Documents/data_FirePrediction")
AGNI_MAP = ORIG_ROOT / "AGNI_MAP"
PY = str(ORIG_ROOT / ".venv/bin/python")

if str(AGNI_MAP) not in sys.path:
    sys.path.insert(0, str(AGNI_MAP))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


class TestRestructuredAgniMap(unittest.TestCase):
    def test_01_02_manifest_and_sha256_integrity(self):
        manifest = AGNI_MAP / "documentation/FILE_MIGRATION_MANIFEST.csv"
        self.assertTrue(manifest.exists())
        with open(manifest, encoding="utf-8") as mf:
            rows = list(csv.DictReader(mf))
        self.assertEqual(len(rows), 164267)
        self.assertTrue(all(r["status"] == "VERIFIED" for r in rows))
        # Spot-check 20 model/dataset files directly on disk
        checked = 0
        for r in rows:
            if r["original_path"].endswith((".pt", ".joblib", ".pth")):
                dst = AGNI_MAP / r["new_path"]
                self.assertTrue(dst.exists(), f"Missing {dst}")
                self.assertEqual(sha256(dst), r["sha256"])
                checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_03_04_datasets_and_model_weights_exist(self):
        self.assertTrue((AGNI_MAP / "AGNI_PURVA/datasets/dataset_catalogue.xlsx").exists())
        self.assertTrue((AGNI_MAP / "AGNI_NETRA/datasets/camera_dataset_catalogue.xlsx").exists())
        for p in [
            "AGNI_PURVA/models/pipeline_A_anomaly/model.joblib",
            "AGNI_PURVA/models/pipeline_B_chemical_fire/model.joblib",
            "AGNI_PURVA/models/pipeline_C_electrical_fault/model.joblib",
            "AGNI_PURVA/models/pipeline_D_preignition/model.joblib",
            "AGNI_NETRA/models/yolo_fire_smoke_v2/weights/best.pt",
            "AGNI_NETRA/models/yolo_fire_only/weights/best.pt",
            "AGNI_NETRA/models/yolo_smoke_only/weights/best.pt",
            "AGNI_NETRA/models/thermal_anomaly_resnet18/best_model.pt",
            "AGNI_NETRA/models/temporal_video_gru/best_gru.pt",
        ]:
            self.assertTrue((AGNI_MAP / p).exists(), f"Missing weight: {p}")

    def test_05_06_cuda_preserved_and_cross_module_isolation(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA PyTorch must remain available")
        for py in (AGNI_MAP / "AGNI_PURVA/src").rglob("*.py"):
            txt = py.read_text(encoding="utf-8")
            self.assertNotIn("AGNI_NETRA", txt, f"Cross-import in {py}")
        for py in (AGNI_MAP / "AGNI_NETRA/src").rglob("*.py"):
            txt = py.read_text(encoding="utf-8")
            self.assertNotIn("AGNI_PURVA", txt, f"Cross-import in {py}")

    def test_07_independent_subsystem_startup(self):
        for mode, expected_path, forbidden_path in [
            ("purva", "/api/v1/purva/health", "/api/v1/netra/health"),
            ("netra", "/api/v1/netra/health", "/api/v1/purva/health"),
        ]:
            code = (
                "import os, sys; sys.path.insert(0, '/home/kundhan/Documents/data_FirePrediction/AGNI_MAP'); "
                f"os.environ['AGNI_MODE']='{mode}'; "
                "from fastapi.testclient import TestClient; from backend.main import app; "
                "c=TestClient(app); "
                f"assert c.get('{expected_path}').status_code==200; "
                f"assert c.get('{forbidden_path}').status_code==404"
            )
            res = subprocess.run([PY, "-c", code], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"Mode {mode} failed: {res.stderr}")

    def test_08_09_combined_api_and_models(self):
        from backend.main import app
        c = TestClient(app)
        self.assertEqual(c.get("/api/v1/purva/health").status_code, 200)
        self.assertEqual(c.get("/api/v1/netra/health").status_code, 200)
        self.assertEqual(c.get("/api/v1/system/health").status_code, 200)
        self.assertEqual(c.get("/api/v1/system/models").status_code, 200)
        self.assertEqual(c.get("/").status_code, 200)

        p_res = c.post(
            "/api/v1/purva/predict/anomaly",
            json={"readings": {"temperature": 42.0, "current": 10.5, "voltage": 230.0, "power": 2415.0, "vibration": 0.4, "pressure": 2.1}},
        )
        self.assertEqual(p_res.status_code, 200)

        rng = np.random.default_rng(19)
        img = Image.fromarray(rng.integers(20, 200, (240, 320, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        n_res = c.post("/api/v1/netra/detect/fire-smoke", files={"file": ("t.jpg", buf, "image/jpeg")})
        self.assertEqual(n_res.status_code, 200)

        sys_res = c.post("/api/v1/system/simulate-scenario", json={"scenario": "purva_pre_ignition_risk"})
        self.assertEqual(sys_res.status_code, 200)
        self.assertFalse(sys_res.json()["fusion_event"]["confirmed_fire"])

    def test_10_inference_regression_original_vs_restructured(self):
        # Compare original AnomalyDetectorA vs AGNI_PURVA AnomalyDetectorA
        if str(ORIG_ROOT) not in sys.path:
            sys.path.insert(0, str(ORIG_ROOT))
        from inference.pipeline_A_anomaly import AnomalyDetectorA as OrigA
        from AGNI_PURVA.src.inference.pipeline_A_anomaly import AnomalyDetectorA as NewA

        sample = {"temperature": 42.0, "current": 10.5, "voltage": 230.0, "power": 2415.0, "vibration": 0.4, "pressure": 2.1}
        o_out = OrigA().predict_one(sample, timestamp="2026-12-18T00:00:00Z")
        n_out = NewA().predict_one(sample, timestamp="2026-12-18T00:00:00Z")
        self.assertEqual(o_out.prediction, n_out.prediction)
        self.assertAlmostEqual(o_out.confidence, n_out.confidence, places=4)

        # Compare original ImageDetector vs AGNI_NETRA ImageDetector
        from camera.inference.image_detector import ImageDetector as OrigImg
        from AGNI_NETRA.src.inference.image_detector import ImageDetector as NewImg

        test_img = sorted((AGNI_MAP / "AGNI_NETRA/data/processed/training_data/yolo_fire_smoke_full/test/images").glob("*.jpg"))[0]
        pil = Image.open(test_img).convert("RGB")
        o_img = OrigImg().predict(pil, camera_id="reg", timestamp="2026-12-18T00:00:00Z")
        n_img = NewImg().predict(pil, camera_id="reg", timestamp="2026-12-18T00:00:00Z")
        self.assertEqual(o_img["safety_state"], n_img["safety_state"])
        self.assertEqual(len(o_img["detections"]), len(n_img["detections"]))

    def test_12_raw_datasets_untouched(self):
        # Verify original raw directories still exist and match migrated raw checksums on sample files
        orig_raw = list((ORIG_ROOT / "raw").rglob("*.csv"))[:5]
        self.assertGreater(len(orig_raw), 0)
        for p in orig_raw:
            rel = p.relative_to(ORIG_ROOT / "raw")
            migrated = AGNI_MAP / "AGNI_PURVA/data/raw" / rel
            self.assertTrue(migrated.exists())
            self.assertEqual(sha256(p), sha256(migrated))


if __name__ == "__main__":
    unittest.main(verbosity=2)

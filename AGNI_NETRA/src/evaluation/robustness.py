#!/usr/bin/env python3
"""
AGNI-NETRA Robustness & Safety State Evaluation:
Tests ImageDetector and CameraManager under:
- clean normal image
- low-light (0.25x brightness)
- heavy Gaussian blur
- blank/black frame (CRITICAL_DEGRADED)
- frozen consecutive frames (CRITICAL_DEGRADED)
- disconnected camera (None -> CRITICAL_DEGRADED)
"""

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, "/home/kundhan/Documents/data_FirePrediction")
from AGNI_NETRA.src.inference.camera_manager import CameraManager

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
REPORTS_DIR = CAM_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    test_imgs = sorted((CAM_DIR / "training_data/yolo_fire_smoke_full/test/images").glob("*.jpg"))
    # Pick one positive image where clean detector detects FIRE_DETECTED, and one negative image
    lbl_dir = CAM_DIR / "training_data/yolo_fire_smoke_full/test/labels"
    pos_ip, neg_ip = None, None
    probe_cm = CameraManager()
    for ip in test_imgs:
        lp = lbl_dir / f"{ip.stem}.txt"
        has_gt = bool(lp.exists() and lp.read_text().strip())
        if has_gt and pos_ip is None:
            r_probe = probe_cm.process_frame(Image.open(ip).convert("RGB"), camera_id="probe", frame_id="0")
            if r_probe["safety_state"] == "FIRE_DETECTED":
                pos_ip = ip
        elif not has_gt and neg_ip is None:
            neg_ip = ip
        if pos_ip and neg_ip:
            break

    pos_img = Image.open(pos_ip).convert("RGB")
    neg_img = Image.open(neg_ip).convert("RGB")

    scenarios = []

    # 1. Clean positive
    cm1 = CameraManager()
    r1 = cm1.process_frame(pos_img, camera_id="rob_pos_clean", frame_id="1")
    scenarios.append({"scenario": "clean_positive", "safety_state": r1["safety_state"], "health": r1["health"]["status"]})

    # 2. Low light positive (0.25x)
    cm2 = CameraManager()
    low_light = ImageEnhance.Brightness(pos_img).enhance(0.25)
    r2 = cm2.process_frame(low_light, camera_id="rob_pos_lowlight", frame_id="1")
    scenarios.append({"scenario": "low_light_positive_0.25x", "safety_state": r2["safety_state"], "health": r2["health"]["status"]})

    # 3. Blurred positive
    cm3 = CameraManager()
    blurred = pos_img.filter(ImageFilter.GaussianBlur(radius=4))
    r3 = cm3.process_frame(blurred, camera_id="rob_pos_blur", frame_id="1")
    scenarios.append({"scenario": "gaussian_blur_positive", "safety_state": r3["safety_state"], "health": r3["health"]["status"]})

    # 4. Clean negative
    cm4 = CameraManager()
    r4 = cm4.process_frame(neg_img, camera_id="rob_neg_clean", frame_id="1")
    scenarios.append({"scenario": "clean_negative", "safety_state": r4["safety_state"], "health": r4["health"]["status"]})

    # 5. Blank / black frame
    cm5 = CameraManager()
    blank = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
    r5 = cm5.process_frame(blank, camera_id="rob_blank", frame_id="1")
    scenarios.append({"scenario": "blank_black_frame", "safety_state": r5["safety_state"], "health": r5["health"]["status"]})

    # 6. Frozen frame (4 identical frames)
    cm6 = CameraManager()
    r6 = None
    for i in range(5):
        r6 = cm6.process_frame(neg_img, camera_id="rob_frozen", frame_id=str(i))
    scenarios.append({"scenario": "frozen_stream_5_identical", "safety_state": r6["safety_state"], "health": r6["health"]["status"]})

    # 7. Disconnected camera
    cm7 = CameraManager()
    r7 = cm7.process_frame(None, camera_id="rob_disconnected", frame_id="1")
    scenarios.append({"scenario": "disconnected_camera", "safety_state": r7["safety_state"], "health": r7["health"]["status"]})

    report = {
        "positive_sample": pos_ip.name,
        "negative_sample": neg_ip.name,
        "scenarios": scenarios,
    }
    (REPORTS_DIR / "robustness_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

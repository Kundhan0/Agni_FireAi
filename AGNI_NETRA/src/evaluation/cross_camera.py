#!/usr/bin/env python3
"""
AGNI-NETRA Cross-Camera Generalization Evaluation:
Evaluates D-Fire-trained AGNI-NETRA detectors on unseen camera sources:
CAM01 (FIRESENSE), CAM13 (NIST Battery), CAM14 (NIST Combustion), CAM15 (Thermal Propagation).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/kundhan/Documents/data_FirePrediction")
from AGNI_NETRA.src.inference.video_detector import VideoDetector

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
REPORTS_DIR = CAM_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def eval_source(vd: VideoDetector, label: str, paths: list[Path]) -> dict:
    results = []
    fire_det, smoke_det = 0, 0
    for vp in paths:
        out = vd.analyze(vp, camera_id=f"{label}_{vp.stem}", base_fps=0.5, motion_thresh=4.0, max_frames=20)
        states = [f["safety_state"] for f in out["timeline"]]
        has_fire = "FIRE_DETECTED" in states
        has_smoke = "SMOKE_DETECTED" in states
        if has_fire:
            fire_det += 1
        if has_smoke:
            smoke_det += 1
        results.append({
            "video": vp.name,
            "duration_s": out["duration_s"],
            "sampled_frames": out["frames_sampled"],
            "fire_frames": states.count("FIRE_DETECTED"),
            "smoke_frames": states.count("SMOKE_DETECTED"),
            "confirmed_events": len(out["events"]),
        })
    return {
        "source": label,
        "videos_evaluated": len(paths),
        "videos_with_fire_detection": fire_det,
        "videos_with_smoke_detection": smoke_det,
        "details": results,
    }


def main():
    vd = VideoDetector()
    sources = {
        "CAM01_firesense_pos": sorted([p for p in (CAM_DIR / "raw/CAM01_firesense_videos/fire_videos.1406/pos").rglob("*") if p.suffix.lower() in {".avi", ".mp4"}])[:4],
        "CAM13_nist_battery": sorted([p for p in (CAM_DIR / "raw/CAM13_nist_battery_thermal_runaway/videos").rglob("*.mp4")])[:3],
        "CAM14_nist_combustion": sorted([p for p in (CAM_DIR / "raw/CAM14_nist_transient_combustion_tcc/videos").rglob("*.mp4")])[:3],
        "CAM15_li_ion_propagation": sorted([p for p in (CAM_DIR / "raw/CAM15_mendeley_liion_thermal_prop/videos").rglob("*.mp4")])[:2],
    }
    report = {k: eval_source(vd, k, v) for k, v in sources.items() if v}
    (REPORTS_DIR / "cross_camera_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

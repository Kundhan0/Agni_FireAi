#!/usr/bin/env python3
"""
AGNI-NETRA False Alarm Analysis:
1. Welding spark & industrial hard-negative rejection on CAM09 test images.
2. False detections per hour on unseen CAM01 negative videos (raw frame vs EventTracker).
"""

import json
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, "/home/kundhan/Documents/data_FirePrediction")
from AGNI_NETRA.src.inference.image_detector import ImageDetector
from AGNI_NETRA.src.inference.video_detector import VideoDetector

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
REPORTS_DIR = CAM_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def eval_cam09_sparks() -> dict:
    detector = ImageDetector()
    test_imgs = sorted((CAM_DIR / "training_data/yolo_fire_smoke_full/test/images").glob("cam09_*.jpg"))
    # Fallback to all CAM09 raw images if none in test split
    if not test_imgs:
        test_imgs = sorted((CAM_DIR / "raw/CAM09_welding_sparks").rglob("*.jpg"))[:26]
    fp_fire, fp_smoke, results = 0, 0, []
    for ip in test_imgs:
        res = detector.predict(Image.open(ip).convert("RGB"), camera_id="cam09_eval")
        dets = res.get("detections", [])
        max_fire = max((d["confidence"] for d in dets if d["class_name"] == "fire"), default=0.0)
        max_smoke = max((d["confidence"] for d in dets if d["class_name"] == "smoke"), default=0.0)
        if res["safety_state"] == "FIRE_DETECTED":
            fp_fire += 1
        elif res["safety_state"] == "SMOKE_DETECTED":
            fp_smoke += 1
        results.append({"file": ip.name, "state": res["safety_state"], "fire_conf": max_fire, "smoke_conf": max_smoke})
    n = max(len(test_imgs), 1)
    return {
        "total_welding_spark_images": len(test_imgs),
        "false_fire_count": fp_fire,
        "false_smoke_count": fp_smoke,
        "false_positive_rate": round((fp_fire + fp_smoke) / n, 4),
        "samples": results[:10],
    }


def eval_cam01_negative_videos() -> dict:
    vd = VideoDetector()
    vids = sorted([
        p for sub in [
            CAM_DIR / "raw/CAM01_firesense_videos/fire_videos.1406/neg",
            CAM_DIR / "raw/CAM01_firesense_videos/smoke_videos.1407/neg",
        ]
        for p in sub.rglob("*") if p.suffix.lower() in {".avi", ".mp4"}
    ])[:8]
    total_sec = 0.0
    total_raw_fp_frames = 0
    total_tracked_fp_events = 0
    per_video = []
    for vp in vids:
        out = vd.analyze(vp, camera_id=f"cam01_neg_{vp.stem}", base_fps=1.0, motion_thresh=4.0, max_frames=30)
        dur = out["duration_s"]
        total_sec += dur
        raw_fp = sum(1 for f in out["timeline"] if f["num_detections"] > 0)
        tracked_fp = len(out["events"])
        total_raw_fp_frames += raw_fp
        total_tracked_fp_events += tracked_fp
        per_video.append({
            "video": vp.name,
            "duration_s": dur,
            "sampled_frames": out["frames_sampled"],
            "raw_fp_frames": raw_fp,
            "tracked_fp_events": tracked_fp,
        })
    hours = max(total_sec / 3600.0, 1e-6)
    return {
        "videos_evaluated": len(vids),
        "total_duration_s": round(total_sec, 2),
        "raw_fp_frames": total_raw_fp_frames,
        "tracked_fp_events": total_tracked_fp_events,
        "raw_false_detections_per_hour": round(total_raw_fp_frames / hours, 2),
        "tracked_false_events_per_hour": round(total_tracked_fp_events / hours, 2),
        "per_video": per_video,
    }


def main():
    report = {
        "cam09_welding_sparks": eval_cam09_sparks(),
        "cam01_negative_videos": eval_cam01_negative_videos(),
    }
    (REPORTS_DIR / "false_alarm_analysis.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

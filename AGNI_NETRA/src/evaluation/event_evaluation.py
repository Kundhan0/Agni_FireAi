#!/usr/bin/env python3
"""
AGNI-NETRA Event-Level Video Evaluation on unseen CAM01 fire & negative videos.
Measures event recall, missed events, detection delay (s), and event false alarm rate.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/kundhan/Documents/data_FirePrediction")
from AGNI_NETRA.src.inference.video_detector import VideoDetector

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
REPORTS_DIR = CAM_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    vd = VideoDetector()
    pos_vids = sorted([
        p for sub in [
            CAM_DIR / "raw/CAM01_firesense_videos/fire_videos.1406/pos",
            CAM_DIR / "raw/CAM01_firesense_videos/smoke_videos.1407/pos",
        ]
        for p in sub.rglob("*") if p.suffix.lower() in {".avi", ".mp4"}
    ])[:8]
    neg_vids = sorted([
        p for sub in [
            CAM_DIR / "raw/CAM01_firesense_videos/fire_videos.1406/neg",
            CAM_DIR / "raw/CAM01_firesense_videos/smoke_videos.1407/neg",
        ]
        for p in sub.rglob("*") if p.suffix.lower() in {".avi", ".mp4"}
    ])[:8]

    pos_detected, pos_missed, delays = 0, 0, []
    pos_details = []
    for vp in pos_vids:
        out = vd.analyze(vp, camera_id=f"cam01_pos_{vp.stem}", base_fps=1.0, motion_thresh=4.0, max_frames=30)
        events = out["events"]
        if events:
            pos_detected += 1
            first_t = float(str(events[0]["start_timestamp"]).rstrip("s"))
            delays.append(first_t)
        else:
            pos_missed += 1
            first_t = None
        pos_details.append({"video": vp.name, "duration_s": out["duration_s"], "confirmed_events": len(events), "first_detection_s": first_t})

    neg_fp_events = 0
    neg_dur = 0.0
    for vp in neg_vids:
        out = vd.analyze(vp, camera_id=f"cam01_neg_{vp.stem}", base_fps=1.0, motion_thresh=4.0, max_frames=30)
        neg_dur += out["duration_s"]
        neg_fp_events += len(out["events"])

    n_pos = max(len(pos_vids), 1)
    summary = {
        "positive_videos_tested": len(pos_vids),
        "positive_events_detected": pos_detected,
        "missed_events": pos_missed,
        "event_recall": round(pos_detected / n_pos, 4),
        "mean_detection_delay_s": round(sum(delays) / len(delays), 2) if delays else None,
        "negative_videos_tested": len(neg_vids),
        "negative_duration_s": round(neg_dur, 2),
        "negative_false_events": neg_fp_events,
        "false_events_per_hour": round(neg_fp_events / max(neg_dur / 3600.0, 1e-6), 2),
        "positive_details": pos_details,
    }
    (REPORTS_DIR / "event_evaluation.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

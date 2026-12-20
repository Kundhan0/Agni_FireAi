#!/usr/bin/env python3
"""
Render an annotated AGNI-NETRA demonstration video (camera/visualisations/agni_netra_demo.mp4)
showing bounding boxes, confidence scores, camera health status, and EventTracker safety_state.
"""

import sys
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/kundhan/Documents/data_FirePrediction")
from camera.inference.image_detector import ImageDetector
from camera.inference.event_tracker import EventTracker

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
OUT_MP4 = CAM_DIR / "visualisations" / "agni_netra_demo.mp4"
OUT_MP4.parent.mkdir(parents=True, exist_ok=True)


def main():
    pos_vids = sorted((CAM_DIR / "raw/CAM01_firesense_videos/fire_videos.1406/pos").rglob("*.avi"))
    cam13_vids = sorted((CAM_DIR / "raw/CAM13_nist_battery_thermal_runaway/videos").rglob("*.mp4"))
    clips = []
    if pos_vids:
        clips.append(("CAM01_FIRESENSE", pos_vids[0], 60))
    if cam13_vids:
        clips.append(("CAM13_NIST_BATTERY", cam13_vids[-1], 60))
    if not clips:
        raise FileNotFoundError("No demo source videos found.")

    det = ImageDetector()
    tracker = EventTracker(persistence_frames=2, cooldown_s=10.0)

    out_c = av.open(str(OUT_MP4), mode="w")
    stream = out_c.add_stream("libx264", rate=6)
    stream.width = 640
    stream.height = 360
    stream.pix_fmt = "yuv420p"

    total_written = 0
    for cam_id, vp, max_frames in clips:
        in_c = av.open(str(vp))
        fps = float(in_c.streams.video[0].average_rate or 25.0)
        step = max(1, int(round(fps / 6.0)))
        written = 0
        for idx, frame in enumerate(in_c.decode(video=0)):
            if idx % step != 0:
                continue
            pil = frame.to_image().convert("RGB").resize((640, 360))
            ts_s = round(idx / fps, 2)
            res = det.predict(pil, camera_id=cam_id, frame_id=str(idx), timestamp=f"{ts_s}s")
            tr = tracker.update(cam_id, f"{ts_s}s", res["detections"], res["health"]["status"])

            draw = ImageDraw.Draw(pil)
            # Draw bounding boxes
            sx, sy = 1.0, 1.0
            for d in res["detections"]:
                x1, y1, x2, y2 = d["bounding_box"]
                color = (255, 60, 40) if d["class_name"] == "fire" else (255, 200, 40)
                draw.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=color, width=3)
                draw.text((x1 * sx + 2, max(2, y1 * sy - 14)), f"{d['class_name']} {d['confidence']:.2f}", fill=color)

            # HUD banner
            state = tr["safety_state"]
            banner_col = (180, 20, 20) if state == "FIRE_DETECTED" else ((180, 130, 10) if state == "SMOKE_DETECTED" else (20, 110, 40))
            draw.rectangle([0, 0, 640, 28], fill=banner_col)
            draw.text((8, 7), f"AGNI-NETRA | {cam_id} | t={ts_s:.1f}s | STATE={state} | HEALTH={res['health']['status']}", fill=(255, 255, 255))

            av_frame = av.VideoFrame.from_image(pil)
            for pkt in stream.encode(av_frame):
                out_c.mux(pkt)
            written += 1
            total_written += 1
            if written >= max_frames:
                break
        in_c.close()

    for pkt in stream.encode():
        out_c.mux(pkt)
    out_c.close()
    print(f"Saved AGNI-NETRA demo video to {OUT_MP4} ({total_written} frames)")


if __name__ == "__main__":
    main()

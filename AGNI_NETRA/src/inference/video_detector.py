"""
AGNI-NETRA Video Detector:
Implements configurable frame sampling, motion-aware sampling, scene-change detection,
perceptual dhash deduplication, event persistence tracking, and safety states.
"""

from pathlib import Path
import av
import imagehash
import numpy as np
from AGNI_NETRA.src.inference.image_detector import ImageDetector
from AGNI_NETRA.src.inference.event_tracker import EventTracker


class VideoDetector:
    model_id = "agni_netra_video_detector"
    model_version = "2.0.0"

    def __init__(self, image_detector: ImageDetector | None = None, persistence_frames: int = 2):
        self.img_det = image_detector or ImageDetector()
        self.persistence_frames = persistence_frames

    def analyze(self, video_path: Path, camera_id: str = "cam_01", base_fps: float = 1.0, motion_thresh: float = 8.0, max_frames: int = 40) -> dict:
        tracker = EventTracker(persistence_frames=self.persistence_frames)
        try:
            c = av.open(str(video_path))
            vs = c.streams.video[0]
        except Exception as e:
            return {"camera_id": camera_id, "video": video_path.name, "safety_state": "CRITICAL_DEGRADED", "error": str(e), "events": []}

        fps = float(vs.average_rate) if vs.average_rate else 25.0
        if fps <= 0 or fps > 240:
            fps = 25.0
        dur = float(c.duration / av.time_base) if c.duration else 0.0
        eff_fps = base_fps
        if dur > 0 and dur * eff_fps > max_frames:
            eff_fps = max_frames / dur
        base_step = max(1, int(round(fps / max(eff_fps, 0.1))))
        check_step = base_step

        prev_small = None
        prev_hash = None
        sampled = 0
        frame_results = []
        states_seen = []
        vid_w, vid_h = 0, 0

        for idx, frame in enumerate(c.decode(video=0)):
            if idx % check_step == 0 or idx % base_step == 0:
                pil = frame.to_image()
                vid_w, vid_h = pil.size
                small = np.asarray(pil.resize((160, 90)), dtype=np.float32)
                mad = float(np.mean(np.abs(small - prev_small))) if prev_small is not None else 999.0
                prev_small = small

                is_base = (idx % base_step == 0)
                is_motion = (mad >= motion_thresh)
                if not (is_base or is_motion or idx == 0):
                    continue

                cur_h = imagehash.dhash(pil)
                if prev_hash is not None and not is_motion and (cur_h - prev_hash) < 3:
                    continue
                prev_hash = cur_h

                ts_s = round(idx / fps, 2)
                res = self.img_det.predict(pil, camera_id=camera_id, frame_id=f"{idx}", timestamp=f"{ts_s}s")
                tr_res = tracker.update(camera_id, f"{ts_s}s", res["detections"], res["health"]["status"])
                states_seen.append(tr_res["safety_state"])
                frame_results.append({
                    "frame_index": idx, "timestamp_s": ts_s,
                    "safety_state": tr_res["safety_state"],
                    "num_detections": len(res["detections"]),
                    "detections": res["detections"],
                })
                sampled += 1
                if sampled >= max_frames:
                    break
        c.close()

        # Close any open active events at end of clip
        all_events = list(tracker.event_history) + list(tracker.active_events.values())
        if "FIRE_DETECTED" in states_seen:
            overall = "FIRE_DETECTED"
        elif "SMOKE_DETECTED" in states_seen:
            overall = "SMOKE_DETECTED"
        elif "CRITICAL_DEGRADED" in states_seen:
            overall = "CRITICAL_DEGRADED"
        else:
            overall = "NORMAL"

        return {
            "camera_id": camera_id,
            "video": video_path.name,
            "duration_s": round(dur, 2),
            "video_width": vid_w,
            "video_height": vid_h,
            "frames_sampled": sampled,
            "safety_state": overall,
            "events": all_events,
            "timeline": frame_results,
        }

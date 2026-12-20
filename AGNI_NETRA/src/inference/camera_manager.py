"""AGNI-NETRA Multi-Camera Stream Manager."""

from PIL import Image
from AGNI_NETRA.src.inference.image_detector import ImageDetector
from AGNI_NETRA.src.inference.event_tracker import EventTracker


class CameraManager:
    def __init__(self):
        self.img_detector = ImageDetector()
        self.tracker = EventTracker(persistence_frames=2)
        self.recent_events: list[dict] = []

    def process_frame(self, img: Image.Image | None, camera_id: str, frame_id: str = "0", timestamp: str | None = None) -> dict:
        det_res = self.img_detector.predict(img, camera_id=camera_id, frame_id=frame_id, timestamp=timestamp)
        tr_res = self.tracker.update(camera_id, det_res["timestamp"], det_res["detections"], det_res["health"]["status"])
        out = {
            "camera_id": camera_id,
            "frame_id": frame_id,
            "timestamp": det_res["timestamp"],
            "safety_state": tr_res["safety_state"],
            "health": det_res["health"],
            "detections": det_res["detections"],
            "active_events": tr_res["active_events"],
            "uncertainty": det_res["uncertainty"],
            "advisory_only": True,
        }
        if tr_res["safety_state"] != "NORMAL":
            self.recent_events.append(out)
        return out

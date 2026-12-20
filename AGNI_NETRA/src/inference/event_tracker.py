"""
AGNI-NETRA Event Tracker:
Aggregates frame-level detections across time into persistent Fire/Smoke events
with start/end timestamps, detection persistence, cooldown, and safety states:
  NORMAL | FIRE_DETECTED | SMOKE_DETECTED | CRITICAL_DEGRADED | UNKNOWN
"""

from datetime import datetime, timezone


class EventTracker:
    def __init__(self, persistence_frames: int = 3, cooldown_s: float = 15.0):
        self.persistence_frames = persistence_frames
        self.cooldown_s = cooldown_s
        self.streaks: dict[tuple[str, str], int] = {}
        self.active_events: dict[tuple[str, str], dict] = {}
        self.event_history: list[dict] = []

    def update(self, camera_id: str, timestamp: str, detections: list[dict], health_status: str) -> dict:
        if health_status == "CRITICAL_DEGRADED":
            return {
                "camera_id": camera_id, "timestamp": timestamp,
                "safety_state": "CRITICAL_DEGRADED",
                "active_events": [],
                "advisory_note": "Camera disconnected/frozen/corrupted; never interpret as safe.",
            }

        has_fire = any(d["class_name"] == "fire" for d in detections)
        has_smoke = any(d["class_name"] == "smoke" for d in detections)

        for cls_name, present in [("fire", has_fire), ("smoke", has_smoke)]:
            key = (camera_id, cls_name)
            if present:
                self.streaks[key] = self.streaks.get(key, 0) + 1
                if self.streaks[key] >= self.persistence_frames:
                    if key not in self.active_events:
                        ev = {
                            "event_id": f"{camera_id}_{cls_name}_{len(self.event_history) + 1}",
                            "camera_id": camera_id, "class_name": cls_name,
                            "start_timestamp": timestamp, "end_timestamp": timestamp,
                            "frame_hits": self.streaks[key],
                            "max_confidence": max(d["confidence"] for d in detections if d["class_name"] == cls_name),
                        }
                        self.active_events[key] = ev
                    else:
                        ev = self.active_events[key]
                        ev["end_timestamp"] = timestamp
                        ev["frame_hits"] += 1
                        ev["max_confidence"] = max(ev["max_confidence"], max(d["confidence"] for d in detections if d["class_name"] == cls_name))
            else:
                if key in self.active_events:
                    closed = self.active_events.pop(key)
                    self.event_history.append(closed)
                self.streaks[key] = 0

        fire_active = (camera_id, "fire") in self.active_events
        smoke_active = (camera_id, "smoke") in self.active_events

        if fire_active:
            state = "FIRE_DETECTED"
        elif smoke_active:
            state = "SMOKE_DETECTED"
        elif health_status == "DEGRADED" and not detections:
            state = "UNKNOWN"
        else:
            state = "NORMAL"

        return {
            "camera_id": camera_id,
            "timestamp": timestamp,
            "safety_state": state,
            "active_events": [v for k, v in self.active_events.items() if k[0] == camera_id],
        }

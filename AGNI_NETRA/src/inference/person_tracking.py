"""
Phase 10 — Task 6: Temporary Person Tracking, Occupancy & Restricted-Zone Monitoring.
- Uses IoU-based temporary track IDs (no biometric/identity database).
- Supports Blueprint AI zone polygons/boxes, zone entry/exit events, and max-occupancy warnings.
- Never blocks emergency exits.
"""

from dataclasses import dataclass
from AGNI_NETRA.src.inference.schema import CameraEvent, utc_now_iso


@dataclass
class ZoneConfig:
    zone_id: str
    bbox: list[float]  # [x1, y1, x2, y2] in image coordinates
    restricted: bool = False
    max_occupancy: int = 10
    is_emergency_exit: bool = False  # Emergency exits must never be blocked


def compute_iou(b1: list[float], b2: list[float]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


class PersonZoneTracker:
    model_id = "person_iou_tracker"
    model_version = "1.0.0"

    def __init__(self, zones: list[ZoneConfig] | None = None, iou_thresh: float = 0.3):
        self.zones = zones or []
        self.iou_thresh = iou_thresh
        self.next_track_id = 1
        self.active_tracks: dict[int, list[float]] = {}
        self.track_zones: dict[int, set[str]] = {}

    def update(self, person_events: list[CameraEvent], camera_id: str = "cam_01", frame_id: str = "0", timestamp: str | None = None) -> dict:
        ts = timestamp or utc_now_iso()
        det_boxes = [e.bounding_box for e in person_events if e.bounding_box and e.class_name == "person"]
        new_tracks: dict[int, list[float]] = {}
        assigned_events: list[CameraEvent] = []

        used_prev = set()
        for box in det_boxes:
            best_tid, best_iou = None, 0.0
            for tid, pbox in self.active_tracks.items():
                if tid in used_prev:
                    continue
                iou = compute_iou(box, pbox)
                if iou >= self.iou_thresh and iou > best_iou:
                    best_tid, best_iou = tid, iou
            if best_tid is None:
                best_tid = self.next_track_id
                self.next_track_id += 1
            else:
                used_prev.add(best_tid)
            new_tracks[best_tid] = box

            # Check zone membership
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            cur_zones = set()
            for z in self.zones:
                if z.bbox[0] <= cx <= z.bbox[2] and z.bbox[1] <= cy <= z.bbox[3]:
                    cur_zones.add(z.zone_id)

            prev_zones = self.track_zones.get(best_tid, set())
            entered = cur_zones - prev_zones
            exited = prev_zones - cur_zones
            self.track_zones[best_tid] = cur_zones

            evt_type = "person_tracked"
            for zid in entered:
                z_obj = next((z for z in self.zones if z.zone_id == zid), None)
                if z_obj and z_obj.restricted:
                    evt_type = "restricted_zone_entry"
                elif z_obj and z_obj.is_emergency_exit:
                    evt_type = "emergency_exit_occupancy"  # Monitor only, never block

            assigned_events.append(CameraEvent(
                camera_id=camera_id, timestamp=ts, frame_id=frame_id,
                model_id=self.model_id, model_version=self.model_version,
                class_name="person", confidence=1.0, bounding_box=box,
                track_id=best_tid, event_type=evt_type,
                zone_id=",".join(sorted(cur_zones)) if cur_zones else None,
                input_quality="GOOD", ood_flag=False,
            ))

        self.active_tracks = new_tracks
        zone_occupancy = {}
        occupancy_warnings = []
        for z in self.zones:
            cnt = sum(1 for tid in new_tracks if z.zone_id in self.track_zones.get(tid, set()))
            zone_occupancy[z.zone_id] = cnt
            if cnt > z.max_occupancy:
                occupancy_warnings.append(f"max_occupancy_exceeded:{z.zone_id}={cnt}>{z.max_occupancy}")

        return {
            "total_occupancy": len(new_tracks),
            "zone_occupancy": zone_occupancy,
            "occupancy_warnings": occupancy_warnings,
            "tracked_events": [e.model_dump() for e in assigned_events],
        }

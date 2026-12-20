"""Phase 10 — Task 7: Common Camera Event Schema & Frame Quality / OOD Checks."""

from datetime import datetime, timezone
from typing import Any
import numpy as np
from PIL import Image
from pydantic import BaseModel


class CameraEvent(BaseModel):
    camera_id: str
    timestamp: str
    frame_id: str
    model_id: str
    model_version: str
    class_name: str
    confidence: float
    bounding_box: list[float] | None = None  # [x1, y1, x2, y2] pixels
    track_id: int | None = None
    event_type: str
    zone_id: str | None = None
    input_quality: str
    ood_flag: bool


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_frame_quality(img: Image.Image, prev_arr: np.ndarray | None = None) -> tuple[str, bool, list[str], np.ndarray]:
    """
    Detect disconnected/blank, frozen, or severely low-light/noisy frames.
    Returns (input_quality, ood_flag, warnings, small_gray_arr).
    """
    arr = np.asarray(img.convert("RGB").resize((160, 120)), dtype=np.float32)
    gray = arr.mean(axis=2)
    warnings = []
    ood = False

    if float(gray.std()) < 1.5:
        warnings.append("blank_or_constant_frame")
        ood = True
    elif float(gray.mean()) < 12.0:
        warnings.append("severe_low_light")
    elif float(gray.mean()) > 245.0:
        warnings.append("overexposed_glare_or_reflection")

    if prev_arr is not None:
        mad = float(np.mean(np.abs(gray - prev_arr)))
        if mad < 0.15:
            warnings.append("frozen_video_frame")
            ood = True

    quality = "CRITICAL_DEGRADED" if ("blank_or_constant_frame" in warnings or "frozen_video_frame" in warnings) else ("DEGRADED" if warnings else "GOOD")
    return quality, ood, warnings, gray

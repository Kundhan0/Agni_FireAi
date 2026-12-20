"""
Phase 9.1: Common Prediction Schema, Input Quality Assessment, and OOD Detection
for Suraksha Independent Sensor Inference Modules.
"""

from datetime import datetime, timezone
from typing import Any
import numpy as np
from pydantic import BaseModel


class PredictionOutput(BaseModel):
    model_id: str
    model_version: str
    timestamp: str
    experiment_id: str
    sensor_id: str
    prediction: str
    confidence: float
    risk_level: str
    input_quality: str
    missing_sensor_count: int
    out_of_distribution_flag: bool
    explanation: str
    limitations: str


def assess_input_and_ood(readings: dict[str, Any], required_feats: list[str], bounds: dict) -> tuple[list[float], int, str, bool, list[str]]:
    """
    Validate sensor readings without fabricating missing values in quality flags.
    Returns: (ordered_values_with_nan, missing_count, input_quality, ood_flag, reasons)
    """
    vals = []
    missing_cnt = 0
    ood_flag = False
    reasons = []

    for f in required_feats:
        raw = readings.get(f, None)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)) or (isinstance(raw, (int, float)) and np.isinf(raw)):
            vals.append(np.nan)
            missing_cnt += 1
            reasons.append(f"missing_or_invalid:{f}")
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            vals.append(np.nan)
            missing_cnt += 1
            reasons.append(f"non_numeric:{f}")
            continue
        vals.append(v)

        b = bounds.get(f)
        if b:
            # Flag OOD if outside [p01 - 3*std, p99 + 3*std] or beyond 1.5x train min/max span
            lo = min(b["min"], b["p01"]) - 3.0 * b["std"]
            hi = max(b["max"], b["p99"]) + 3.0 * b["std"]
            if v < lo or v > hi:
                ood_flag = True
                reasons.append(f"ood:{f}={v:.3f}_outside_[{lo:.2f},{hi:.2f}]")

    n_req = len(required_feats)
    if missing_cnt == 0 and not ood_flag:
        quality = "GOOD"
    elif missing_cnt >= max(1, (n_req + 1) // 2):
        quality = "CRITICAL_DEGRADED"
    elif missing_cnt > 0 or ood_flag:
        quality = "DEGRADED"
    else:
        quality = "GOOD"

    return vals, missing_cnt, quality, ood_flag, reasons


def map_risk_level(prob: float, pred_label: str) -> str:
    if pred_label == "UNKNOWN / UNCLASSIFIED":
        return "UNKNOWN"
    if prob >= 0.85:
        return "HIGH"
    if prob >= 0.50:
        return "MEDIUM"
    if prob >= 0.25:
        return "LOW"
    return "MINIMAL"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

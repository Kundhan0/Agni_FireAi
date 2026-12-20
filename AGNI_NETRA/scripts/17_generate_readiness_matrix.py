#!/usr/bin/env python3
"""Generate camera/reports/agni_netra_readiness_matrix.xlsx from verified evaluation results."""

from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill

OUT = Path("/home/kundhan/Documents/data_FirePrediction/camera/reports/agni_netra_readiness_matrix.xlsx")
OUT.parent.mkdir(parents=True, exist_ok=True)

ROWS = [
    ["Capability", "Model / Module", "Primary Dataset", "Key Verified Metrics", "Readiness Status", "Blocking Gaps / Limitations"],
    ["RGB Fire & Smoke Detection (Combined)", "yolo_fire_smoke_v2 (YOLO11s)", "D-Fire Full + CAM09 (21,527 imgs)", "Test mAP50=0.7277, Image F1=0.9429, PR-AUC=0.9845", "EXPERIMENTAL PROTOTYPE", "Cross-camera domain gap on CAM01/CAM14"],
    ["RGB Fire Detection (Dedicated)", "yolo_fire_only (YOLO11s)", "D-Fire Full + CAM09", "Test mAP50=0.6247, Image F1=0.9472, FPR=0.0162", "EXPERIMENTAL PROTOTYPE", "Requires EventTracker for video streams"],
    ["RGB Smoke Detection (Dedicated)", "yolo_smoke_only (YOLO11s)", "D-Fire Full + CAM09", "Test mAP50=0.7562, Image F1=0.9032, FPR=0.0914", "EXPERIMENTAL PROTOTYPE", "Higher FPR on steam/haze; needs industrial steam negatives"],
    ["Welding Spark Rejection", "ImageDetector + CAM09 Hard Negs", "CAM09 (6 test imgs)", "0/6 false fire, 0/6 false smoke (FPR=0.0)", "RESEARCH VERIFIED (SMALL N)", "Only 26 total CAM09 images; need industrial video clips"],
    ["Video Event Tracking & Health", "VideoDetector + EventTracker + CameraHealthMonitor", "CAM01 (8 pos, 8 neg vids)", "Event recall=0.50, delay=1.61s, FP/hr=69.43 (raw 361.06)", "EXPERIMENTAL PROTOTYPE", "69.43 FP/hr too high for unattended alerting"],
    ["Thermal Hotspot Classification", "thermal_resnet (ResNet18)", "CAM04 FLIR C5", "Synced artifact; colorized JPEG only", "OFFLINE RESEARCH ONLY", "No radiometric °C calibration; small dataset"],
    ["Temporal Fire/Smoke Sequence", "temporal_video (PyTorch GRU)", "CAM01 / CAM13", "Synced artifact; post-ignition sequence only", "OFFLINE RESEARCH ONLY", "Must not claim pre-ignition prediction"],
    ["FastAPI Serving Layer", "camera/api/routes.py (/api/v1/netra/*)", "Unit + TestClient Integration", "5/5 tests passing (all 7 netra + /health)", "PROTOTYPE API READY", "Requires auth, rate-limiting & RTSP worker pool for pilot"],
]

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "AGNI_NETRA_Readiness"
header_fill = PatternFill("solid", fgColor="1F4E78")
header_font = Font(color="FFFFFF", bold=True)

for r_idx, row in enumerate(ROWS, start=1):
    ws.append(row)
    if r_idx == 1:
        for c_idx in range(1, len(row) + 1):
            cell = ws.cell(row=1, column=c_idx)
            cell.fill = header_fill
            cell.font = header_font

for col in ws.columns:
    max_len = max(len(str(c.value or "")) for c in col)
    ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 48)

wb.save(OUT)
print(f"Saved {OUT}")

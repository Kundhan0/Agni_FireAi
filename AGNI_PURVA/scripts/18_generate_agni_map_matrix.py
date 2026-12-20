#!/usr/bin/env python3
"""Generate reports/33_agni_map_final_readiness_matrix.xlsx."""

from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill

OUT = Path("/home/kundhan/Documents/data_FirePrediction/reports/33_agni_map_final_readiness_matrix.xlsx")
OUT.parent.mkdir(parents=True, exist_ok=True)

ROWS = [
    ["Subsystem / Component", "Module / Artifact", "Verification Status", "Readiness Decision", "Key Limitations / Next Steps"],
    ["AGNI-PURVA (Sensor AI)", "inference/pipeline_{A,B,C,D}.py", "Independent API & safety tests passed", "EXPERIMENTAL PROTOTYPE (B,C) / RESEARCH (A,D)", "High FPR on DS14 unseen regimes; DS01 pre-ignition limited"],
    ["AGNI-NETRA (Camera AI)", "camera/inference/* + yolo_fire_smoke_v2", "5/5 unit & API tests passed; D-Fire mAP50=0.7277", "EXPERIMENTAL PROTOTYPE (RGB) / RESEARCH (Thermal/GRU)", "CAM01 event recall 0.50; 69.43 FP/hr on negatives"],
    ["AGNI-FUSION (Correlation)", "agni_map/fusion.py + agni_map/schema.py", "E2E correlation, missing modality, OOD tests passed", "PROTOTYPE INTEGRATION READY", "Requires site-specific zone/camera-to-sensor mapping"],
    ["AGNI-GUARD (Safety Ctrl)", "agni_map/guard.py", "Priority 1 HW bypass & audit log verified", "ADVISORY PROTOTYPE READY", "Actuation permanently disabled; advisory only"],
    ["Unified FastAPI Layer", "api/main.py + agni_map/api_routes.py", "All /api/v1/agni-map/* & legacy routes verified", "PROTOTYPE API READY", "Add auth/TLS/RBAC before network exposure"],
    ["AGNI MAP Dashboard", "dashboard/ (React + Vite + Tailwind v4)", "npm run build passed; served at /", "PROTOTYPE UI READY", "Add live RTSP/WebSocket stream viewer for pilot"],
]

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "AGNI_MAP_Readiness"
fill = PatternFill("solid", fgColor="1F4E78")
font = Font(color="FFFFFF", bold=True)

for idx, row in enumerate(ROWS, start=1):
    ws.append(row)
    if idx == 1:
        for c in range(1, len(row) + 1):
            ws.cell(1, c).fill = fill
            ws.cell(1, c).font = font

for col in ws.columns:
    ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col) + 4, 48)

wb.save(OUT)
print(f"Saved {OUT}")

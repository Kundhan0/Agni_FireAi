#!/usr/bin/env python3
"""
Phases 1, 4, 5, 6, 7:
- Audit CAM13, CAM14, CAM15 videos and paired sensor CSV/XLSX timelines.
- Generate representative grid for expansion datasets (CAM13, CAM14, CAM15).
- Generate updated camera_dataset_catalogue.xlsx (CAM01-CAM15).
- Generate Phase 7 deliverables:
  - reports/05_camera_expansion_report.md
  - reports/06_temporal_video_readiness.md
  - reports/07_preignition_visual_feasibility.md
  - reports/08_thermal_dataset_readiness.md
  - reports/09_camera_model_readiness_matrix.xlsx
"""

import json
from pathlib import Path
import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
RAW_DIR = CAM_DIR / "raw"
REP_DIR = CAM_DIR / "reports"
VIS_DIR = CAM_DIR / "visualisations"
AUDIT_DIR = CAM_DIR / "processed" / "audit"
REP_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)


def audit_expansion_videos_and_sensors():
    rows = []
    for ds_id in ["CAM13_nist_battery_thermal_runaway", "CAM14_nist_transient_combustion_tcc", "CAM15_mendeley_liion_thermal_prop"]:
        vdir = RAW_DIR / ds_id / "videos"
        sdir = RAW_DIR / ds_id / "paired_sensors"
        csvs = sorted(sdir.glob("*.csv")) if sdir.exists() else []
        xlsxs = sorted(sdir.glob("*.xlsx")) if sdir.exists() else []
        for vp in sorted(vdir.glob("*.mp4")):
            c = av.open(str(vp))
            vs = c.streams.video[0]
            fps = float(vs.average_rate) if vs.average_rate else 0.0
            dur = float(c.duration / av.time_base) if c.duration else 0.0
            w, h = vs.codec_context.width, vs.codec_context.height
            codec = vs.codec_context.name
            c.close()

            # Match paired CSV by Unix prefix if NIST
            prefix = vp.stem
            matched_csv = next((p for p in csvs if p.name.startswith(prefix)), None)
            sensor_t_min, sensor_t_max = None, None
            if matched_csv:
                sdf = pd.read_csv(matched_csv, usecols=[0])
                tcol = pd.to_numeric(sdf.iloc[:, 0], errors="coerce")
                sensor_t_min = float(tcol.min())
                sensor_t_max = float(tcol.max())

            rows.append({
                "dataset_id": ds_id,
                "video_file": vp.name,
                "resolution": f"{w}x{h}",
                "fps": round(fps, 2),
                "duration_s": round(dur, 2),
                "codec": codec,
                "paired_sensor_file": matched_csv.name if matched_csv else (f"{len(xlsxs)} XLSX files" if xlsxs else None),
                "sensor_time_min_s": sensor_t_min,
                "sensor_time_max_s": sensor_t_max,
            })
    df_exp = pd.DataFrame(rows)
    df_exp.to_csv(AUDIT_DIR / "expansion_video_sensor_audit.csv", index=False)
    return df_exp


def make_expansion_grid():
    picks = []
    for ds_id, lbl in [
        ("CAM13_nist_battery_thermal_runaway", "CAM13 Battery Runaway"),
        ("CAM14_nist_transient_combustion_tcc", "CAM14 Storage/TCC"),
        ("CAM15_mendeley_liion_thermal_prop", "CAM15 Li-ion Prop"),
    ]:
        frames = sorted((CAM_DIR / "frames" / ds_id).rglob("*.jpg"))
        if frames:
            idxs = np.linspace(0, len(frames) - 1, min(4, len(frames)), dtype=int)
            for i in idxs:
                picks.append((frames[i], f"{lbl}: {frames[i].stem[:18]}"))

    if not picks:
        return
    cols = 4
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.2 * rows))
    axes = np.atleast_2d(axes)
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(picks):
            p, cap = picks[idx]
            ax.imshow(Image.open(p).convert("RGB"))
            ax.set_title(cap, fontsize=8)
    fig.suptitle("Phase 2 Expansion: NIST Battery Runaway, NIST Storage/TCC & Mendeley Li-ion Propagation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "06_expansion_battery_and_storage_grid.png", dpi=150)
    plt.close(fig)


def build_readiness_matrix_xlsx(df_exp: pd.DataFrame):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Camera_Model_Readiness_Matrix"

    headers = [
        "ML Vision / Multimodal Task",
        "Readiness Status",
        "Primary Datasets",
        "Independent Experiments",
        "Unique Videos",
        "Unique Images",
        "Class Balance & Quality Notes",
        "Leakage Risks & Split Status",
        "Missing Data / Next Steps",
    ]
    ws.append(headers)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    fills = {
        "READY": PatternFill("solid", fgColor="C6EFCE"),
        "READY WITH LIMITATIONS": PatternFill("solid", fgColor="FFEB9C"),
        "MORE DATA REQUIRED": PatternFill("solid", fgColor="FCE4D6"),
    }

    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(1, c_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    rows = [
        ("1. Fire image detection", "READY", "CAM03 (D-Fire), CAM01/CAM02/CAM13/CAM14 frames", "61+ experiments/sessions", 67, 3349, "Balanced fire/smoke/negative in CAM03; 377 near-dups flagged", "Low (split by shard/video ID)", "Expand remaining D-Fire shards if full 21k needed"),
        ("2. Smoke image detection", "READY", "CAM03 (D-Fire), CAM01 smoke clips, CAM14 TCC", "55+ experiments/sessions", 61, 3349, "Good smoke + cloud/steam negatives in CAM01/CAM03", "Low (video-disjoint splits)", "Add indoor industrial steam-vs-smoke pairs"),
        ("3. Fire video detection", "READY WITH LIMITATIONS", "CAM01 (FIRESENSE), CAM02 (Cabinets), CAM13 (Battery), CAM14 (TCC), CAM15 (Li-ion)", "69 unique videos", 69, 0, "49 unique CAM01 streams (mirrored folder deduplicated); clip-level labels only in CAM01", "Low (video-disjoint splits)", "Add MIVIA/LFDN & frame-level onset timestamps"),
        ("4. Smoke video detection", "READY WITH LIMITATIONS", "CAM01 (smoke pos/neg), CAM02, CAM13, CAM14", "61 unique videos", 61, 0, "22 unique CAM01 smoke videos + NIST test videos", "Low (video-disjoint splits)", "Need indoor warehouse/factory smoke spread clips"),
        ("5. Electrical incident detection", "READY WITH LIMITATIONS", "CAM02 (Electrical Cabinets), CAM13 (Li-Po Battery), CAM15 (Li-ion), CAM09 (Welding Sparks)", "14 experiments + 26 images", 14, 34, "Sparks (CAM09) strictly separated from fire; CAM02/13/15 cover real cabinet & battery incidents", "Low (experiment-disjoint)", "Collect electrical arcing & panel spark videos"),
        ("6. Thermal anomaly detection", "READY WITH LIMITATIONS", "CAM04 (Induction Motor FLIR C5), CAM05 (Transformer .rar)", "6 motor conditions (+ 9 transformer archived)", 0, 488, "488 clean 640x480 FLIR images (healthy vs corroded bearing); colorized JPEG (no raw radiometry)", "Low (contiguous block per condition)", "Extract CAM05 RAR + collect radiometric thermal CSVs"),
        ("7. Industrial object detection", "READY WITH LIMITATIONS", "CAM07 (PPE), CAM08 (Forklift)", "200 PPE + 425 Forklift images", 0, 625, "High quality YOLO/COCO annotations; 14 forklift images <224px", "Low (upstream train/val/test kept)", "Add electrical_panel, extinguisher, emergency_exit classes"),
        ("8. Pre-ignition visual prediction", "MORE DATA REQUIRED", "CAM04 (Thermal motor overheating), CAM02/CAM13/CAM14 (post-ignition highlights)", "0 continuous pre-ignition RGB videos", 0, 488, "CAM02/13/14 MP4s are post-ignition event highlights; only CAM04 shows pre-fire bearing thermal rise", "High if highlight clips mislabeled as pre-ignition", "Record continuous RGB+Thermal from healthy -> overheating -> ignition"),
        ("9. Multimodal camera-sensor prediction", "READY WITH LIMITATIONS", "CAM02<->DS07 (6 pairs), CAM13 (6 pairs), CAM14 (6 pairs), CAM15 (2 videos + 4 XLSX)", "20 paired experiments", 20, 8, "Genuine NIST & Mendeley hardware pairings; MP4s are shorter highlight windows than full sensor CSVs", "Low (paired by experiment ID)", "Download CAM12 MmodalFire (4.7 GB) for full continuous RGB+sensor streams"),
    ]

    for r in rows:
        ws.append(list(r))

    for r_idx in range(2, ws.max_row + 1):
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(r_idx, c_idx)
            c.border = border
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if c_idx == 2 and c.value in fills:
                c.fill = fills[c.value]

    ws.freeze_panes = "B2"
    for i, w in enumerate([30, 24, 34, 22, 14, 14, 38, 28, 38], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    out_xlsx = REP_DIR / "09_camera_model_readiness_matrix.xlsx"
    wb.save(out_xlsx)
    print("Wrote", out_xlsx)


def update_camera_catalogue(df_exp: pd.DataFrame):
    cat_path = CAM_DIR / "camera_dataset_catalogue.xlsx"
    wb = openpyxl.load_workbook(cat_path)
    ws = wb["Camera_Dataset_Catalogue"]
    # Fix CAM01 unique count note if present and append CAM13-CAM15 if not already added
    existing_names = {str(ws.cell(r, 1).value) for r in range(2, ws.max_row + 1)}
    new_rows = [
        [
            "CAM13: NIST FCD Thermal Runaway of Lithium-Polymer-Cell Batteries",
            "https://www.nist.gov/el/fcd/thermal-runaway-lithium-polymer-cell-batteries",
            "NIST Public Domain / Open License",
            "NIST Fire Calorimetry Database (mds2-2314)",
            12, 6, 0,
            f"{df_exp[df_exp['dataset_id']=='CAM13_nist_battery_thermal_runaway']['duration_s'].sum():.1f} s total (6 clips)",
            "1920x1080", "30.0 FPS",
            "battery_thermal_runaway, fire, smoke",
            "Experiment-level + Paired NIST Calorimetry CSVs",
            "Indoor (NFRL Hood)", "RGB",
            "Yes", "Yes", "No", "No",
            "Partial (Paired CSV has pre-runaway baseline; MP4 shows runaway event)",
            "Yes (6 paired CSVs in raw/CAM13/paired_sensors/)",
            "High (1080p H.264, 0 corrupted)",
            "Battery Thermal Runaway & Multimodal Fusion",
            "6 of 26 available NIST tests downloaded; MP4s are event highlight clips.",
        ],
        [
            "CAM14: NIST FCD Transient Combustion Calorimetry (Boxes, Rags, Cables)",
            "https://www.nist.gov/el/fcd/transient-combustion-calorimetry-tcc",
            "NIST Public Domain / Open License",
            "NIST Fire Calorimetry Database (mds2-2314)",
            12, 6, 0,
            f"{df_exp[df_exp['dataset_id']=='CAM14_nist_transient_combustion_tcc']['duration_s'].sum():.1f} s total (6 clips)",
            "1920x1080", "30.0 FPS",
            "storage_box_fire, smoke, transient_combustibles",
            "Experiment-level + Paired NIST Calorimetry CSVs",
            "Indoor (NFRL Hood)", "RGB",
            "Yes", "Yes", "No", "No",
            "Partial (Paired CSV has baseline; MP4 shows burn)",
            "Yes (6 paired CSVs in raw/CAM14/paired_sensors/)",
            "High (1080p H.264, 0 corrupted)",
            "Warehouse/Storage Combustibles & Multimodal Fusion",
            "6 of 105 available NIST TCC tests downloaded; MP4s are event clips.",
        ],
        [
            "CAM15: Mendeley Li-ion Battery Thermal Propagation & Cycle Performance",
            "https://data.mendeley.com/datasets/z95cb7f9mr",
            "CC BY 4.0",
            "Mendeley Data (10.17632/z95cb7f9mr)",
            14, 2, 8,
            f"{df_exp[df_exp['dataset_id']=='CAM15_mendeley_liion_thermal_prop']['duration_s'].sum():.1f} s total (2 clips)",
            "1920x1080 / 1280x720", "30.0 FPS",
            "li_ion_thermal_propagation, fire, smoke, normal_cell",
            "Experiment-level + 4 Thermocouple XLSX Logs",
            "Indoor (Lab Chamber)", "RGB",
            "Yes", "Yes", "Yes (Before test JPGs)", "No",
            "Partial (4 XLSX thermocouple logs record full pre-propagation heating)",
            "Yes (4 XLSX temperature logs in raw/CAM15/paired_sensors/)",
            "High (0 corrupted)",
            "Battery Thermal Propagation & Sensor-Video Pairing",
            "Downloaded Video 2 & Video 4 (82 MB + 97 MB); skipped 488 MB/796 MB Video 1/3.",
        ],
    ]
    for r in new_rows:
        if r[0] not in existing_names:
            ws.append(r)
    wb.save(cat_path)
    print("Updated", cat_path)


def write_phase7_reports(df_exp: pd.DataFrame):
    # 05: Camera Expansion Report
    (REP_DIR / "05_camera_expansion_report.md").write_text(f"""# Suraksha Camera Expansion Report (Phases 1 & 2)

## 1. Phase 1: Recheck of CAM01–CAM12
- **CAM01 (`FIRESENSE`):** Verified `49` unique `.avi` streams (MD5-checked). The `98` count in `video_audit.csv` resulted from `fire_videos.1406` and `smoke_videos.1407` subfolders being scanned across both `raw/` and `_unpacked/`. **Unique video count = 49**.
- **CAM02 (`NIST Cabinets`):** `6` `1080p` `30 FPS` MP4s paired with `DS07` CSVs via Unix epoch experiment ID.
- **CAM03 (`D-Fire`):** `3,349` YOLO-annotated images extracted; remaining ~18k images accessible in `badsaarow/d-fire` Parquet shards.
- **CAM04 (`Motor Thermal`):** `488` `640x480` FLIR C5 images (`HNL/HML/HFL` healthy vs `CNL/CML/CFL` faulty bearing).
- **CAM05 (`Transformer Thermal`):** `.rar` archives preserved in `thermal/raw/`; host lacks `unrar`/`7z`.
- **CAM06 (`RGB-T Fusion`):** Minimal Zenodo release (`25231488`) contains code/metrics only; full imagery in `FireMan-UAV-RGBT` (`37.5 GB`).
- **CAM07–CAM09:** `200` PPE (`640x640`), `425` Forklift (`COCO`), `26` Welding/Sparks (`256x256`, strictly `fire_label=0`).
- **CAM10–CAM12:** `MIVIA` (registration required), `UFS-Data` (author permission required), `MmodalFire` (`4.70 GB` `.rar` on Figshare, `CC BY 4.0`).

## 2. Phase 2: Newly Collected Industrial Fire & Thermal Expansion (`CAM13`–`CAM15`)
{df_exp.to_markdown(index=False)}

See `visualisations/06_expansion_battery_and_storage_grid.png` for representative extracted frames.
""")

    # 06: Temporal Video Readiness
    (REP_DIR / "06_temporal_video_readiness.md").write_text("""# Suraksha Temporal Video Readiness Report (Phases 3 & 6)

## 1. Adaptive Motion & Scene-Change Sampling Pipeline
Implemented `camera/scripts/07_adaptive_video_sampler.py` supporting:
- Configurable base FPS (`--base-fps`)
- Motion-aware triggers (`--motion-thresh` inter-frame MAD)
- Scene-change detection (`--scene-thresh` 16-bin RGB histogram L1 distance)
- Perceptual `dhash` deduplication (`--dedup-hamming`) while preserving original video IDs and `pts` timestamps.

## 2. Video Inventory Summary (`69` Unique Videos)
- **CAM01 FIRESENSE:** `49` unique `.avi` videos (`320x240` to `1600x1200`, `10–30 FPS`). Clip-level fire/smoke/negative labels only.
- **CAM02 NIST Electrical Cabinets:** `6` `1080p` `30 FPS` `.mp4` videos.
- **CAM13 NIST Battery Thermal Runaway:** `6` `1080p` `30 FPS` `.mp4` videos + paired calorimetry CSVs.
- **CAM14 NIST Transient Combustion (Boxes/Rags/Cables):** `6` `1080p` `30 FPS` `.mp4` videos + paired calorimetry CSVs.
- **CAM15 Mendeley Li-ion Propagation:** `2` `.mp4` videos + `4` thermocouple XLSX logs.
""")

    # 07: Pre-Ignition Visual Feasibility
    (REP_DIR / "07_preignition_visual_feasibility.md").write_text("""# Suraksha Pre-Ignition Visual Feasibility Report (Phase 4)

## 1. Honest Assessment: `MORE DATA REQUIRED`
**Do not claim pre-ignition visual prediction from existing RGB fire videos.**
- **CAM01 (`FIRESENSE`):** Clips start with fire/smoke already visible or are negative controls.
- **CAM02, CAM13, CAM14 (`NIST FCD`):** Although the paired sensor CSVs (`DS07`, `CAM13/paired_sensors`, `CAM14/paired_sensors`) begin at `Time = -175s` to `-180s` before ignition, the public `.mp4` videos are `10–30s` **post-ignition highlight clips** showing active burning.
- **CAM15 (`Mendeley Li-ion`):** `4` `.xlsx` thermocouple logs capture the full temperature ramp, while `Video 2` and `Video 4` show propagation tests.
- **CAM04 (`Thermal Motor`):** Captures **pre-fire equipment overheating** (corroded/faulty bearing hotspots vs healthy motor) — suitable for **thermal anomaly / overheating risk**, not direct flame prediction.
""")

    # 08: Thermal Dataset Readiness
    (REP_DIR / "08_thermal_dataset_readiness.md").write_text("""# Suraksha Thermal Dataset Readiness Report (Phase 5)

## 1. Separation & Calibration Rules
- All thermal data is isolated under `camera/thermal/` and never mixed with RGB datasets.
- **CAM04 (`488` `640x480` FLIR C5 JPEGs):** Colorized FLIR palette images (`HNL/HML/HFL` healthy vs `CNL/CML/CFL` faulty bearing). Suitable for **CNN/ViT thermal hotspot classification**, **NOT** calibrated absolute temperature regression (no radiometric raw matrix).
- **CAM05 (`Transformer Thermal`):** `IR_trans_bmp.rar` and `Ground-truth-Transformer.rar` preserved in `camera/thermal/raw/`; requires `unrar`/`7z` installation to unpack BMPs and segmentation masks.
""")


def main():
    df_exp = audit_expansion_videos_and_sensors()
    make_expansion_grid()
    build_readiness_matrix_xlsx(df_exp)
    update_camera_catalogue(df_exp)
    write_phase7_reports(df_exp)
    print("Phase 6 & 7 deliverables complete!")


if __name__ == "__main__":
    main()

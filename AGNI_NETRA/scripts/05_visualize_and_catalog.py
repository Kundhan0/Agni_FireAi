#!/usr/bin/env python3
"""
Phases 10, 11, 12:
- Generate representative image grids (RGB Fire/Smoke, Thermal Motor, PPE/Forklift/Welding, NIST Cabinet Video Frames)
- Generate class distribution & video metadata summary plots
- Build camera_dataset_catalogue.xlsx with all 23 required columns + Splits & Video Summary sheets
- Generate comprehensive Phase 12 Markdown reports in camera/reports/
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from PIL import Image
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
UNPACK_DIR = CAM_DIR / "processed" / "_unpacked"
AUDIT_DIR = CAM_DIR / "processed" / "audit"
VIS_DIR = CAM_DIR / "visualisations"
REP_DIR = CAM_DIR / "reports"
VIS_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

va = pd.read_csv(AUDIT_DIR / "video_audit.csv")
ia = pd.read_csv(AUDIT_DIR / "image_audit_summary.csv")
splits_df = pd.read_csv(CAM_DIR / "processed" / "camera_splits_master.csv")
sync_df = pd.read_csv(CAM_DIR / "processed" / "camera_sensor_sync_manifest.csv")
pre_df = pd.read_csv(CAM_DIR / "processed" / "pre_ignition_audit.csv")
lbl1 = pd.read_csv(CAM_DIR / "annotations" / "classification" / "CAM01_firesense_video_labels.csv")
lbl4 = pd.read_csv(CAM_DIR / "thermal" / "annotations" / "CAM04_motor_thermal_labels.csv")


def save_image_grid(img_paths_and_titles: list[tuple[Path, str]], out_path: Path, title: str, cols: int = 4):
    n = len(img_paths_and_titles)
    if n == 0:
        return
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows))
    axes = np.atleast_2d(axes)
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < n:
            p, cap = img_paths_and_titles[idx]
            try:
                im = Image.open(p).convert("RGB")
                ax.imshow(im)
                ax.set_title(cap, fontsize=9)
            except Exception as e:
                ax.set_title(f"ERR: {p.name}", fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_visualisations():
    # 1. Representative Grid: CAM01 FIRESENSE Extracted Frames + CAM02 NIST Cabinet Fire Frames
    fs_frames = sorted((CAM_DIR / "frames" / "CAM01_firesense_videos").rglob("*.jpg"))
    pos_fire = [p for p in fs_frames if "posVideo" in p.name][:4]
    neg_ctrl = [p for p in fs_frames if "negsVideo" in p.name][:4]
    nist_frames = sorted((CAM_DIR / "frames" / "CAM02_nist_nrc_cabinet_videos").rglob("*.jpg"))
    # Pick 4 evenly spaced from NIST frames
    nist_pick = [nist_frames[i] for i in np.linspace(0, len(nist_frames) - 1, min(4, len(nist_frames)), dtype=int)] if nist_frames else []
    grid1 = [(p, f"FIRESENSE Fire: {p.stem[:18]}") for p in pos_fire] + \
            [(p, f"FIRESENSE Neg: {p.stem[:18]}") for p in neg_ctrl] + \
            [(p, f"NIST Cabinet: {p.stem[:18]}") for p in nist_pick]
    save_image_grid(grid1, VIS_DIR / "01_video_extracted_frames_grid.png", "Representative Video Frames: FIRESENSE & NIST Electrical Cabinet Fires", cols=4)

    # 2. Representative Grid: CAM03 D-Fire + CAM07 PPE + CAM08 Forklift + CAM09 Welding Sparks
    dfire_imgs = sorted((UNPACK_DIR / "CAM03_dfire_dataset" / "images").glob("*.jpg"))[:4]
    ppe_imgs = sorted((CAM_DIR / "raw" / "CAM07_ppe_detection").rglob("*.jpg"))[:4]
    fork_imgs = sorted((UNPACK_DIR / "CAM08_forklift_detection").rglob("*.jpg"))[:2]
    weld_imgs = sorted((CAM_DIR / "raw" / "CAM09_welding_sparks").rglob("*.jpg"))[:2]
    grid2 = [(p, f"D-Fire: {p.stem[:18]}") for p in dfire_imgs] + \
            [(p, f"PPE: {p.stem[:18]}") for p in ppe_imgs] + \
            [(p, f"Forklift: {p.stem[:16]}") for p in fork_imgs] + \
            [(p, f"Welding Sparks: {p.stem[:14]}") for p in weld_imgs]
    save_image_grid(grid2, VIS_DIR / "02_rgb_detection_samples_grid.png", "Representative RGB Images: Fire/Smoke (D-Fire), PPE, Forklift & Welding Sparks", cols=4)

    # 3. Representative Grid: CAM04 Induction Motor Thermal Images (Healthy vs Corroded Bearing)
    m_root = UNPACK_DIR / "CAM04_motor_thermal_images"
    grid3 = []
    for code, desc in [("HNL", "Healthy No-Load"), ("HFL", "Healthy Full-Load"), ("CNL", "Faulty Bearing No-Load"), ("CFL", "Faulty Bearing Full-Load")]:
        matches = sorted(m_root.rglob(f"{code}/*.jpg"))[:2]
        for p in matches:
            grid3.append((p, f"{code}: {desc}"))
    save_image_grid(grid3, VIS_DIR / "03_thermal_motor_samples_grid.png", "Thermal Camera (FLIR C5): Healthy vs Faulty-Bearing Motor Hotspots", cols=4)

    # 4. Class Distribution & Split Imbalance Chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    lbl1["suraksha_category"].value_counts().plot(kind="bar", ax=axes[0], color=["#d62728", "#2ca02c", "#7f7f7f"])
    axes[0].set_title("CAM01 FIRESENSE Video Classes")
    axes[0].tick_params(axis="x", rotation=20)

    lbl4["condition_code"].value_counts().plot(kind="bar", ax=axes[1], color="#ff7f0e")
    axes[1].set_title("CAM04 Thermal Motor Conditions")

    sp_piv = splits_df.groupby(["dataset_id", "split"]).size().unstack(fill_value=0)
    sp_piv.plot(kind="barh", stacked=True, ax=axes[2])
    axes[2].set_title("Train / Val / Test Split Sizes")
    fig.suptitle("Suraksha Camera Collection: Class Distributions & Leakage-Free Splits", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "04_camera_class_and_split_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Video Duration, FPS, and Resolution Summary
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.histplot(data=va, x="duration_s", hue="dataset_id", bins=20, ax=axes[0])
    axes[0].set_title("Video Duration (s)")
    sns.countplot(data=va, x="codec", hue="dataset_id", ax=axes[1])
    axes[1].set_title("Video Codecs")
    va["fps_round"] = va["fps"].round(1)
    sns.countplot(data=va, y="resolution", hue="dataset_id", ax=axes[2])
    axes[2].set_title("Video Resolutions")
    fig.suptitle("Video Quality Audit: Duration, Codecs & Resolutions (104 Videos)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "05_video_metadata_summary.png", dpi=150)
    plt.close(fig)


CATALOGUE_ROWS = [
    {
        "name": "CAM01: FIRESENSE Database of Videos for Flame and Smoke Detection",
        "url": "https://zenodo.org/record/836749",
        "lic": "CC BY 4.0",
        "src": "Zenodo (FP7-ENV-244088 FIRESENSE)",
        "files": 98, "vids": 98, "imgs": 0,
        "dur": f"{va[va['dataset_id']=='CAM01_firesense_videos']['duration_s'].sum():.1f} s total (1.9s - 189.6s)",
        "res": "320x240 to 1600x1200",
        "fps": "10.0 - 30.0 FPS",
        "cls": "fire, smoke, negative (normal/nuisance)",
        "ann": "Clip-level folder labels + Suraksha temporal CSV",
        "io": "Mixed (Outdoor & Indoor)",
        "mod": "RGB",
        "fire_ex": "Yes (posVideo flame clips)",
        "smoke_ex": "Yes (pos smoke clips)",
        "neg_ex": "Yes (neg flame & smoke clips)",
        "nuis_ex": "Yes (clouds, moving objects, bright lights in neg)",
        "pre_ign": "No (clips begin with event or negative)",
        "sync": "No",
        "qual": "High (0 corrupted; rawvideo/mjpeg/mpeg4)",
        "suit": "Primary Video Classification & Frame Extraction Baseline",
        "lim": "Clip-level labels only (no frame-level onset timestamps or bounding boxes); zip contains duplicate copies of 49 unique videos.",
    },
    {
        "name": "CAM02: NIST FCD NRC Electrical Cabinet Fire Videos (Paired with DS07)",
        "url": "https://www.nist.gov/el/fcd/nrc-electrical-cabinet-experiments",
        "lic": "NIST Public Domain / Open License",
        "src": "NIST Fire Calorimetry Database (mds2-2314)",
        "files": 6, "vids": 6, "imgs": 0,
        "dur": f"{va[va['dataset_id']=='CAM02_nist_nrc_cabinet_videos']['duration_s'].sum():.1f} s total (10s - 30s highlights)",
        "res": "1920x1080 (Full HD)",
        "fps": "30.0 FPS",
        "cls": "electrical_cabinet_fire (fire, smoke, electrical_panel)",
        "ann": "Experiment-level + Paired DS07 Calorimetry CSV",
        "io": "Indoor (NFRL Hood Calorimeter)",
        "mod": "RGB",
        "fire_ex": "Yes (6 electrical cabinet fires)",
        "smoke_ex": "Yes",
        "neg_ex": "No",
        "nuis_ex": "No",
        "pre_ign": "Partial (Paired DS07 CSV has -175s..0s; MP4 shows burn window)",
        "sync": "Yes (Paired with DS07 via Experiment Unix ID)",
        "qual": "High (1080p H.264, 0 corrupted)",
        "suit": "Electrical Cabinet Fire Multimodal Pairing & High-Res Testing",
        "lim": "MP4s are 10-30s highlight clips rather than full 2000s raw video; 6 of 68 tests downloaded.",
    },
    {
        "name": "CAM03: D-Fire Dataset (HuggingFace Subset Shards)",
        "url": "https://github.com/gaia-solutions-on-demand/DFireDataset",
        "lic": "MIT / Open Research",
        "src": "HuggingFace (badsaarow/d-fire; orig. GAIA)",
        "files": 3349, "vids": 0, "imgs": 3349,
        "dur": "N/A (Images)",
        "res": "640x360, 1280x720 (3 <224px)",
        "fps": "N/A",
        "cls": "fire, smoke, negative",
        "ann": "YOLO + COCO JSON (converted)",
        "io": "Mixed (Surveillance Indoor/Outdoor)",
        "mod": "RGB",
        "fire_ex": "Yes",
        "smoke_ex": "Yes",
        "neg_ex": "Yes",
        "nuis_ex": "Yes (clouds, sunlight, red objects)",
        "pre_ign": "No (static frames)",
        "sync": "No",
        "qual": "High (0 corrupted; 377 near-duplicate dhash frames flagged)",
        "suit": "Primary Object Detection (YOLO / RT-DETR) for Fire & Smoke",
        "lim": "Collected 2 representative shards (3,349 of ~21k images) due to 3.2 GB full size; 377 near-duplicates.",
    },
    {
        "name": "CAM04: Induction Motor Thermal Images (FLIR C5)",
        "url": "https://data.mendeley.com/datasets/pymtdhfzbj/1",
        "lic": "CC BY 4.0",
        "src": "Mendeley Data (Kulkarni et al.)",
        "files": 488, "vids": 0, "imgs": 488,
        "dur": "N/A (Images)",
        "res": "640x480",
        "fps": "N/A",
        "cls": "normal (HNL/HML/HFL), thermal_fault_bearing (CNL/CML/CFL)",
        "ann": "Classification CSV (camera/thermal/annotations/)",
        "io": "Indoor (Motor Test Bench)",
        "mod": "Thermal",
        "fire_ex": "No",
        "smoke_ex": "No",
        "neg_ex": "Yes (240+ healthy motor images)",
        "nuis_ex": "No",
        "pre_ign": "Yes (Equipment overheating/bearing fault BEFORE fire)",
        "sync": "No",
        "qual": "High (0 corrupted, 640x480, 7 near-dups)",
        "suit": "Primary Thermal Hotspot & Bearing Overheating Detection",
        "lim": "Static thermal images only (no radiometric raw temp matrix CSV, JPEG palette).",
    },
    {
        "name": "CAM05: Transformer Thermal Images & Ground-Truth Masks",
        "url": "https://data.mendeley.com/datasets/8mg8mkc7k5/1",
        "lic": "CC BY 4.0",
        "src": "Mendeley Data (Najafi et al.)",
        "files": 3, "vids": 0, "imgs": 0,
        "dur": "N/A (RAR archive)",
        "res": "Unpacked pending unrar",
        "fps": "N/A",
        "cls": "normal, winding_short_circuit_hotspot + ROI masks",
        "ann": "Segmentation Masks (inside RAR)",
        "io": "Indoor (Electrical Lab)",
        "mod": "Thermal",
        "fire_ex": "No",
        "smoke_ex": "No",
        "neg_ex": "Yes",
        "nuis_ex": "No",
        "pre_ign": "Yes (Transformer winding overheating)",
        "sync": "No",
        "qual": "Archived (.rar preserved in thermal/raw/; unrar/7z not installed on host)",
        "suit": "Electrical Equipment Thermal Segmentation (after unrar)",
        "lim": "Requires unrar/7z utility to extract BMP images & masks from RAR.",
    },
    {
        "name": "CAM06: RGB-Thermal Fusion Fire Benchmark Metadata",
        "url": "https://zenodo.org/record/25231488",
        "lic": "CC BY 4.0",
        "src": "Zenodo",
        "files": 2075, "vids": 0, "imgs": 0,
        "dur": "N/A (Code/CSV/JSON)",
        "res": "N/A",
        "fps": "N/A",
        "cls": "RGB-Thermal fusion evaluation metrics",
        "ann": "JSON / CSV",
        "io": "Outdoor",
        "mod": "Thermal",
        "fire_ex": "Metadata only",
        "smoke_ex": "No",
        "neg_ex": "Metadata only",
        "nuis_ex": "No",
        "pre_ign": "No",
        "sync": "No",
        "qual": "High (checksummed code & evaluation tables; no raw images)",
        "suit": "Reference Benchmark for RGB-T Fusion Evaluation",
        "lim": "Minimal release contains scripts/CSVs without raw RGB-T imagery (full dataset is FireMan-UAV-RGBT 37.5 GB).",
    },
    {
        "name": "CAM07: Industrial PPE Detection Dataset",
        "url": "https://huggingface.co/datasets/Chapian/PPE_detection",
        "lic": "CC BY 4.0 / Open HuggingFace",
        "src": "HuggingFace (Chapian/PPE_detection)",
        "files": 401, "vids": 0, "imgs": 200,
        "dur": "N/A (Images)",
        "res": "640x640",
        "fps": "N/A",
        "cls": "person, helmet, vest, PPE classes",
        "ann": "YOLO (.txt + data.yaml)",
        "io": "Indoor & Outdoor Industrial",
        "mod": "RGB",
        "fire_ex": "No",
        "smoke_ex": "No",
        "neg_ex": "Yes (Normal industrial human activity)",
        "nuis_ex": "No",
        "pre_ign": "No",
        "sync": "No",
        "qual": "High (0 corrupted, 1 exact dup, uniform 640x640)",
        "suit": "Category F (Human Activity, Workers & PPE Compliance)",
        "lim": "200-image subset; no evacuation/falling labels.",
    },
    {
        "name": "CAM08: Industrial Forklift Detection Dataset",
        "url": "https://huggingface.co/datasets/keremberke/forklift-object-detection",
        "lic": "Open HuggingFace Dataset",
        "src": "HuggingFace (keremberke)",
        "files": 432, "vids": 0, "imgs": 425,
        "dur": "N/A (Images)",
        "res": "500x375 to 640x480 (14 <224px)",
        "fps": "N/A",
        "cls": "forklift (warehouse machinery)",
        "ann": "COCO JSON (train/valid/test)",
        "io": "Indoor Warehouse",
        "mod": "RGB",
        "fire_ex": "No",
        "smoke_ex": "No",
        "neg_ex": "Yes (Normal warehouse forklift operation)",
        "nuis_ex": "No",
        "pre_ign": "No",
        "sync": "No",
        "qual": "High (0 corrupted, 3 exact dups)",
        "suit": "Category C/F (Normal Warehouse & Forklift Detection)",
        "lim": "14 images below 224px; warehouse vehicles only.",
    },
    {
        "name": "CAM09: Industrial Welding & Sparks Dataset",
        "url": "https://huggingface.co/datasets/maytaez/welding",
        "lic": "Open HuggingFace Dataset",
        "src": "HuggingFace (maytaez/welding)",
        "files": 28, "vids": 0, "imgs": 26,
        "dur": "N/A (Images)",
        "res": "256x256",
        "fps": "N/A",
        "cls": "sparks (welding normal vs anomaly; fire_label=0)",
        "ann": "Classification CSV + folder labels",
        "io": "Indoor Industrial",
        "mod": "RGB",
        "fire_ex": "No (sparks != fire)",
        "smoke_ex": "No",
        "neg_ex": "Yes (Nuisance/spark lookalike)",
        "nuis_ex": "Yes (Welding sparks & bright arc)",
        "pre_ign": "No",
        "sync": "No",
        "qual": "Moderate (0 corrupted, small 26-image sample)",
        "suit": "Category D/E (Sparks vs Fire False-Alarm Rejection)",
        "lim": "Very small sample count (26 images); supplement with larger welding datasets.",
    },
    {
        "name": "CAM10 (Gated Ref): MIVIA Fire, Smoke & LFDN Datasets",
        "url": "https://mivia.unisa.it/datasets/video-analysis-datasets/fire-detection-dataset/",
        "lic": "MIVIA Research Agreement (Registration Required)",
        "src": "University of Salerno (MIVIA Lab)",
        "files": 0, "vids": 0, "imgs": 0,
        "dur": "N/A (Portal Request)",
        "res": "N/A",
        "fps": "N/A",
        "cls": "fire, smoke, negative",
        "ann": "Video-level",
        "io": "Mixed",
        "mod": "RGB",
        "fire_ex": "Yes (when approved)",
        "smoke_ex": "Yes (when approved)",
        "neg_ex": "Yes (LFDN negatives)",
        "nuis_ex": "Yes",
        "pre_ign": "No",
        "sync": "No",
        "qual": "Access-Gated (No public direct download link on page)",
        "suit": "Future External Benchmark upon MIVIA Portal Approval",
        "lim": "Requires institutional request/registration.",
    },
    {
        "name": "CAM11 (Gated Ref): UFS-Data (UFS-Net)",
        "url": "https://github.com/alihosseinice/UFS-Net",
        "lic": "Author Authorization Required (No Redistribution)",
        "src": "GitHub / Google Drive (Hosseini et al.)",
        "files": 0, "vids": 0, "imgs": 0,
        "dur": "N/A (GDrive + Auth)",
        "res": "N/A",
        "fps": "N/A",
        "cls": "flame, smoke (real + artificial)",
        "ann": "Multi-label",
        "io": "Mixed",
        "mod": "RGB",
        "fire_ex": "Yes (when authorized)",
        "smoke_ex": "Yes (when authorized)",
        "neg_ex": "Yes",
        "nuis_ex": "Yes",
        "pre_ign": "No",
        "sync": "No",
        "qual": "Restricted (README requires author permission + Google Drive)",
        "suit": "Future Benchmark upon Author Authorization",
        "lim": "Contains artificial/synthetic images alongside real; requires author approval.",
    },
    {
        "name": "CAM12 (Large Ref): MmodalFire (Scientific Data 2026)",
        "url": "https://doi.org/10.6084/m9.figshare.28804448",
        "lic": "CC BY 4.0",
        "src": "Figshare (MmodalFire.rar - 4.70 GB)",
        "files": 0, "vids": 0, "imgs": 0,
        "dur": "N/A (4.70 GB RAR)",
        "res": "N/A",
        "fps": "N/A",
        "cls": "indoor fire video + paired physical sensors",
        "ann": "Multimodal Paired",
        "io": "Indoor",
        "mod": "RGB",
        "fire_ex": "Yes (when downloaded)",
        "smoke_ex": "Yes (when downloaded)",
        "neg_ex": "Yes",
        "nuis_ex": "Unknown until unpacked",
        "pre_ign": "Investigate upon unpack",
        "sync": "Yes (Paired video + physical sensors)",
        "qual": "Pending 4.70 GB RAR download & unrar provisioning",
        "suit": "Primary Multimodal Video+Sensor Fusion (Future Download)",
        "lim": "4.70 GB .rar archive; requires unrar utility and extra storage.",
    },
]


def build_excel_catalogue():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Camera_Dataset_Catalogue"

    headers = [
        "Dataset name", "Download URL", "Licence", "Source", "File count", "Video count", "Image count",
        "Duration", "Resolution", "FPS", "Classes", "Annotation format", "Indoor/outdoor", "RGB/thermal",
        "Fire examples", "Smoke examples", "Negative examples", "Nuisance examples",
        "Pre-ignition availability", "Paired sensor availability", "Quality assessment", "Suitability", "Limitations",
    ]
    ws.append(headers)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(1, c_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    for r in CATALOGUE_ROWS:
        ws.append([
            r["name"], r["url"], r["lic"], r["src"], r["files"], r["vids"], r["imgs"],
            r["dur"], r["res"], r["fps"], r["cls"], r["ann"], r["io"], r["mod"],
            r["fire_ex"], r["smoke_ex"], r["neg_ex"], r["nuis_ex"],
            r["pre_ign"], r["sync"], r["qual"], r["suit"], r["lim"],
        ])

    for row_idx in range(2, ws.max_row + 1):
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(row_idx, c_idx)
            c.alignment = Alignment(vertical="top", wrap_text=True)
            c.border = border

    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    for i, w in enumerate([36, 40, 24, 30, 12, 12, 12, 22, 22, 14, 28, 26, 20, 12, 20, 20, 20, 24, 26, 24, 30, 32, 40], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # Sheet 2: Video Audit Summary
    ws2 = wb.create_sheet("Video_Audit_Summary")
    ws2.append(list(va.columns))
    for r in va.itertuples(index=False):
        ws2.append(list(r))

    # Sheet 3: Split Manifest Summary
    ws3 = wb.create_sheet("Split_Summary")
    sp_sum = splits_df.groupby(["dataset_id", "modality", "split", "split_method"]).size().reset_index(name="count")
    ws3.append(list(sp_sum.columns))
    for r in sp_sum.itertuples(index=False):
        ws3.append(list(r))

    out_xlsx = CAM_DIR / "camera_dataset_catalogue.xlsx"
    wb.save(out_xlsx)
    print("Wrote", out_xlsx)


def write_reports():
    # 1. Existing Camera Audit + Collection + Licence Report
    (REP_DIR / "01_existing_camera_audit_and_licences.md").write_text(f"""# Suraksha Camera Data — Existing Audit, Collection & Licence Report

## 1. Phase 1: Existing Camera Data Audit
- Audited `/home/kundhan/Documents/data_FirePrediction` prior to collection: **0 existing camera videos, fire/smoke images, thermal images, or YOLO/COCO annotations** were present (only tabular sensor plots in `visualisations/` and library sample PNGs in `.venv/`).

## 2. Phase 2: Collected Camera Datasets & Licences
| ID | Dataset | Modality | Videos | Images | Licence | Status |
|---|---|---|---|---|---|---|
| CAM01 | FIRESENSE Flame & Smoke Videos (`zenodo.836749`) | RGB | 98 | 0 | CC BY 4.0 | Downloaded & Verified |
| CAM02 | NIST FCD NRC Electrical Cabinet Videos (`mds2-2314`) | RGB | 6 | 0 | NIST Public Domain | Downloaded & Verified |
| CAM03 | D-Fire (`badsaarow/d-fire` shards) | RGB | 0 | 3,349 | MIT / Open Research | Downloaded & Verified |
| CAM04 | Induction Motor Thermal Images (`pymtdhfzbj`) | Thermal | 0 | 488 | CC BY 4.0 | Downloaded & Verified |
| CAM05 | Transformer Thermal Images (`8mg8mkc7k5`) | Thermal | 0 | Archive | CC BY 4.0 | Downloaded (.rar needs unrar) |
| CAM06 | RGB-T Fusion Benchmark (`zenodo.25231488`) | Thermal Meta | 0 | 0 | CC BY 4.0 | Downloaded (code/CSV only) |
| CAM07 | PPE Detection (`Chapian/PPE_detection`) | RGB | 0 | 200 | CC BY 4.0 / Open HF | Downloaded & Verified |
| CAM08 | Forklift Detection (`keremberke/forklift-object-detection`) | RGB | 0 | 425 | Open HuggingFace | Downloaded & Verified |
| CAM09 | Welding & Sparks (`maytaez/welding`) | RGB | 0 | 26 | Open HuggingFace | Downloaded & Verified |
| CAM10 | MIVIA Fire, Smoke & LFDN | RGB | - | - | MIVIA Agreement | Access Request Required |
| CAM11 | UFS-Data (`UFS-Net`) | RGB | - | - | Author Permission | Access Request Required |
| CAM12 | MmodalFire (`figshare.28804448`) | RGB+Sensor | - | - | CC BY 4.0 | Pending 4.7 GB RAR + unrar |
""")

    # 2. Data Quality & Visualisation Report
    (REP_DIR / "02_camera_data_quality_and_visualisation_report.md").write_text(f"""# Suraksha Camera Data — Quality & Visualisation Report

## 1. Video Quality Summary (`104` Videos Audited)
- **Corrupted Videos:** `0 / 104` (`CAM01`: 98 `.avi`, `CAM02`: 6 `.mp4`).
- **Duplicate Archive Note:** `CAM01` ZIPs (`fire_videos.1406.zip` & `smoke_videos.1407.zip`) contain 49 unique video stems mirrored across subfolders; frame extraction processed the 49 unique streams (`381` deduplicated frames at `0.5 FPS`).
- **Resolutions & Codecs:** `CAM01` spans `320x240` to `1600x1200` (`mjpeg`, `rawvideo`, `mpeg4`, `10–30 FPS`); `CAM02` is uniform `1920x1080` `H.264` at `30 FPS`.

## 2. Image Quality Summary (`4,488` Images Audited)
{ia.to_markdown(index=False)}

## 3. Visualisation Index
- `visualisations/01_video_extracted_frames_grid.png`
- `visualisations/02_rgb_detection_samples_grid.png`
- `visualisations/03_thermal_motor_samples_grid.png`
- `visualisations/04_camera_class_and_split_distribution.png`
- `visualisations/05_video_metadata_summary.png`
""")

    # 3. Camera-Sensor Sync & Pre-Ignition Report
    (REP_DIR / "03_camera_sensor_sync_and_pre_ignition_report.md").write_text(f"""# Suraksha Camera Data — Synchronization & Pre-Ignition Investigation

## 1. Camera & Sensor Synchronization (`CAM02` <-> `DS07`)
Only **1 dataset pair** in the downloaded collection has genuine, experimentally verified camera-sensor pairing:
{sync_df.to_markdown(index=False)}

> **Integrity Note:** `CAM02` MP4s are 10–30s NIST event-window clips, whereas `DS07` CSVs span `-175s` to `+2000s`. Unrelated camera and sensor datasets are **never** artificially paired.

## 2. Pre-Ignition Data Availability Investigation
{pre_df.to_markdown(index=False)}
""")

    # 4. Splits & Missing Data Report
    sp_sum = splits_df.groupby(["dataset_id", "modality", "split", "split_method"]).size().reset_index(name="count")
    (REP_DIR / "04_splits_and_missing_camera_data_report.md").write_text(f"""# Suraksha Camera Data — Splits & Missing Data Report

## 1. Leakage-Free Train / Validation / Test Splits
All splits are performed at the **original video, experiment, or condition-block level** (never random frame shuffling). RGB and Thermal modalities are stored separately (`camera/frames/` vs `camera/thermal/`).

{sp_sum.to_markdown(index=False)}

## 2. Missing Camera Data & Next Collection Priorities
1. **Unpack `CAM05` & Download `CAM12` (`MmodalFire`):** Install `unrar`/`7z` to extract `CAM05` transformer thermal masks and download `MmodalFire.rar` (4.70 GB) for full indoor continuous pre-ignition RGB + sensor streams.
2. **Industrial Nuisance Video Clips:** Dedicated industrial steam-pipe leaks, grinding sparks, and warehouse dust clouds (supplementing `CAM01` negatives and `CAM09` 26-image welding sample).
3. **Human Evacuation / Restricted-Area Video:** Currently have static PPE (`CAM07`) and Forklift (`CAM08`), but lack people falling, emergency exit crowding, and electrical arcing videos.
4. **Access Requests:** Submit portal requests for **MIVIA** (Fire/Smoke/LFDN) and **UFS-Data**.
""")


def main():
    make_visualisations()
    build_excel_catalogue()
    write_reports()
    print("All camera visualisations, Excel catalogue, and Phase 12 reports generated!")


if __name__ == "__main__":
    main()

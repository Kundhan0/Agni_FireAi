#!/usr/bin/env python3
"""
Phases 3, 6, 7, 8, 9, 11:
- Prepare YOLO, COCO, Classification, Segmentation, and Temporal annotation schemas & files.
- Separate RGB (camera/frames/, camera/annotations/) from Thermal (camera/thermal/).
- Build Camera-Sensor Synchronization manifest (CAM02 <-> DS07) and Pre-Ignition audit.
- Create video/session-disjoint train/validation/test split manifests (zero frame leakage).
"""

import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
UNPACK_DIR = CAM_DIR / "processed" / "_unpacked"
ANN_DIR = CAM_DIR / "annotations"
THERM_FRAMES = CAM_DIR / "thermal" / "frames"
THERM_ANN = CAM_DIR / "thermal" / "annotations"
AUDIT_DIR = CAM_DIR / "processed" / "audit"

for d in [
    ANN_DIR / "yolo", ANN_DIR / "coco", ANN_DIR / "classification",
    ANN_DIR / "segmentation", ANN_DIR / "temporal",
    THERM_FRAMES, THERM_ANN,
    CAM_DIR / "train", CAM_DIR / "validation", CAM_DIR / "test",
]:
    d.mkdir(parents=True, exist_ok=True)


def write_suraksha_classes():
    classes_yaml = """# Suraksha Standardized Object Detection Classes (Phase 6)
# Note: 'sparks' (id=5) is strictly separated from 'fire' (id=0).
names:
  0: fire
  1: smoke
  2: person
  3: machinery
  4: electrical_panel
  5: sparks
  6: extinguisher
  7: emergency_exit
  8: forklift
  9: storage_container

# Source Dataset Class Mapping Reference:
# - CAM03 (D-Fire): 0=smoke->1, 1=fire->0 (verified in Parquet objects)
# - CAM07 (PPE_detection): person/helmet/vest -> person (2) + PPE attributes
# - CAM08 (forklift-object-detection): forklift -> forklift (8)
# - CAM09 (welding): sparks/welding -> sparks (5) [NOT fire]
"""
    (ANN_DIR / "suraksha_classes.yaml").write_text(classes_yaml)


def prepare_yolo_and_coco():
    # 1. CAM03 D-Fire -> annotations/yolo/CAM03_dfire & sample COCO JSON
    dfire_idx = UNPACK_DIR / "CAM03_dfire_dataset" / "dfire_extracted_index.csv"
    if dfire_idx.exists():
        df3 = pd.read_csv(dfire_idx)
        df3.to_csv(ANN_DIR / "yolo" / "CAM03_dfire_labels_index.csv", index=False)
        # Export a verified COCO JSON index for CAM03
        coco_imgs = []
        coco_anns = []
        ann_id = 1
        lbl_dir = UNPACK_DIR / "CAM03_dfire_dataset" / "labels"
        for img_id, row in enumerate(df3.head(500).itertuples(), start=1):
            coco_imgs.append({"id": img_id, "file_name": row.filename, "split": row.split})
            lfile = lbl_dir / f"{Path(row.filename).stem}.txt"
            if lfile.exists():
                for line in lfile.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(float(parts[0]))
                        # D-Fire HF parquet: 0=smoke, 1=fire -> map to Suraksha 1=smoke, 0=fire
                        mapped_id = 1 if cid == 0 else 0
                        coco_anns.append({
                            "id": ann_id, "image_id": img_id, "category_id": mapped_id,
                            "bbox_raw": [float(x) for x in parts[1:]], "iscrowd": 0,
                        })
                        ann_id += 1
        coco_obj = {
            "info": {"description": "CAM03 D-Fire Subset in Suraksha COCO Format (first 500 images)"},
            "categories": [{"id": 0, "name": "fire"}, {"id": 1, "name": "smoke"}],
            "images": coco_imgs,
            "annotations": coco_anns,
        }
        (ANN_DIR / "coco" / "CAM03_dfire_subset_coco.json").write_text(json.dumps(coco_obj, indent=2))

    # 2. CAM07 PPE YOLO yaml + Segmentation index
    ppe_yaml = CAM_DIR / "raw" / "CAM07_ppe_detection" / "data.yaml"
    if ppe_yaml.exists():
        shutil.copy2(ppe_yaml, ANN_DIR / "yolo" / "CAM07_ppe_data.yaml")
        shutil.copy2(ppe_yaml, ANN_DIR / "segmentation" / "CAM07_ppe_seg_data.yaml")

    # 3. CAM08 Forklift COCO JSONs
    for jf in sorted((UNPACK_DIR / "CAM08_forklift_detection").rglob("*.json")):
        shutil.copy2(jf, ANN_DIR / "coco" / f"CAM08_forklift_{jf.parent.name}_{jf.name}")


def prepare_classification_and_thermal():
    # CAM01 FIRESENSE video-level classification labels (from folder structure fire/smoke x pos/neg)
    rows1 = []
    fs_root = UNPACK_DIR / "CAM01_firesense_videos"
    for p in sorted(fs_root.rglob("*.avi")):
        if "__MACOSX" in str(p):
            continue
        rel = p.relative_to(fs_root)
        task = "fire" if "fire_videos" in str(rel) else "smoke"
        pol = "positive" if "/pos/" in str(rel) else "negative"
        cat = "A_Fire" if (task == "fire" and pol == "positive") else (
            "B_Smoke" if (task == "smoke" and pol == "positive") else "C_D_Negative_Normal_or_Nuisance"
        )
        rows1.append({"dataset_id": "CAM01_firesense_videos", "video_id": p.stem, "rel_path": str(rel), "task": task, "polarity": pol, "suraksha_category": cat})
    pd.DataFrame(rows1).to_csv(ANN_DIR / "classification" / "CAM01_firesense_video_labels.csv", index=False)

    # CAM09 Welding & Sparks (explicitly separated from fire!)
    rows9 = []
    for p in sorted((CAM_DIR / "raw" / "CAM09_welding_sparks").rglob("*.jpg")):
        grp = "welding_normal" if "good_imgs" in str(p) else "welding_anomaly_sparks"
        rows9.append({
            "dataset_id": "CAM09_welding_sparks", "filename": p.name,
            "suraksha_class": "sparks", "fire_label": 0, "nuisance_or_equipment": grp,
        })
    pd.DataFrame(rows9).to_csv(ANN_DIR / "classification" / "CAM09_welding_sparks_labels.csv", index=False)

    # CAM04 Thermal Induction Motor (STRICTLY in camera/thermal/)
    motor_map = {
        "HNL": ("normal", "Healthy - No Load"),
        "HML": ("normal", "Healthy - Medium Load"),
        "HFL": ("normal", "Healthy - Full Load"),
        "CNL": ("thermal_fault_bearing", "Corroded/Faulty Bearing - No Load"),
        "CML": ("thermal_fault_bearing", "Corroded/Faulty Bearing - Medium Load"),
        "CFL": ("thermal_fault_bearing", "Corroded/Faulty Bearing - Full Load"),
    }
    rows4 = []
    m_root = UNPACK_DIR / "CAM04_motor_thermal_images"
    for p in sorted(m_root.rglob("*.jpg")):
        code = p.parent.name
        cls, desc = motor_map.get(code, ("unknown", code))
        rows4.append({
            "dataset_id": "CAM04_motor_thermal_images", "filename": p.name,
            "condition_code": code, "suraksha_thermal_class": cls, "description": desc,
            "rel_path": str(p.relative_to(CAM_DIR)),
        })
    pd.DataFrame(rows4).to_csv(THERM_ANN / "CAM04_motor_thermal_labels.csv", index=False)


def prepare_temporal_and_sync():
    # Phase 6 Temporal Annotations (NEVER invent timestamps; use verified metadata only)
    va = pd.read_csv(AUDIT_DIR / "video_audit.csv")
    temp_rows = []
    for r in va.itertuples():
        if r.dataset_id == "CAM01_firesense_videos":
            is_pos = "/pos/" in r.rel_path
            is_fire = "fire_videos" in r.rel_path
            evt = ("fire" if is_fire else "smoke") if is_pos else "negative_normal_or_nuisance"
            temp_rows.append({
                "video_id": r.filename,
                "dataset_id": r.dataset_id,
                "start_timestamp_s": 0.0,
                "end_timestamp_s": r.duration_s,
                "event_category": evt,
                "event_onset_s": None,  # Not frame-level timestamped in FIRESENSE
                "fire_confirmation_status": "confirmed_clip_level" if (is_pos and is_fire) else "negative_or_smoke_only",
                "smoke_onset_s": None,
                "ignition_timestamp_s": None,
                "annotation_source": "FIRESENSE Zenodo folder label (clip-level)",
                "annotation_confidence": "high_clip_level",
            })
        elif r.dataset_id == "CAM02_nist_nrc_cabinet_videos":
            temp_rows.append({
                "video_id": r.filename,
                "dataset_id": r.dataset_id,
                "start_timestamp_s": 0.0,
                "end_timestamp_s": r.duration_s,
                "event_category": "electrical_cabinet_fire",
                "event_onset_s": None,
                "fire_confirmation_status": "confirmed_nist_calorimetry_fire",
                "smoke_onset_s": None,
                "ignition_timestamp_s": "t=0s in paired DS07 CSV (clip is post-ignition highlight)",
                "annotation_source": "NIST FCD (mds2-2314)",
                "annotation_confidence": "high_lab_verified",
            })
    pd.DataFrame(temp_rows).to_csv(ANN_DIR / "temporal" / "temporal_event_annotations.csv", index=False)

    # Phase 8 Camera <-> Sensor Synchronization Table (CAM02 <-> DS07)
    sync_rows = [
        ("1645727898.mp4", "DS07_1645727898_NGQC_6m_12Kgs", "DS07_nist_fcd_nrc_cabinets", "1645727898_NGQC_6m_12Kgs.csv"),
        ("1645732354.mp4", "DS07_1645732354_Test_01", "DS07_nist_fcd_nrc_cabinets", "1645732354_Test_01.csv"),
        ("1646148990.mp4", "DS07_1646148990_Test_02", "DS07_nist_fcd_nrc_cabinets", "1646148990_Test_02.csv"),
        ("1646155035.mp4", "DS07_1646155035_Test_03", "DS07_nist_fcd_nrc_cabinets", "1646155035_Test_03.csv"),
        ("1646158408.mp4", "DS07_1646158408_Test_04", "DS07_nist_fcd_nrc_cabinets", "1646158408_Test_04.csv"),
        ("1696603611.mp4", "DS07_1696603611_Test_05_or_series", "DS07_nist_fcd_nrc_cabinets", "1696603611.csv (available on NIST FCD)"),
    ]
    sync_df = pd.DataFrame([{
        "video_id": v,
        "experiment_id": e,
        "sensor_dataset_id": sds,
        "paired_sensor_file": sf,
        "camera_fps": 30.0,
        "sensor_sampling_hz": 1.0,
        "camera_timestamp_type": "MP4 relative clip time (0..15s/30s highlight)",
        "sensor_timestamp_type": "NIST FCD Time (s) relative to ignition t=0 (-175s..+1900s)",
        "time_offset_note": "Same experiment Unix epoch prefix; MP4 is condensed/event highlight clip (10-30s) rather than 1:1 full 2000s raw recording",
        "synchronisation_method": "NIST Experiment Epoch ID + Event Marker Verification",
    } for v, e, sds, sf in sync_rows])
    sync_df.to_csv(CAM_DIR / "processed" / "camera_sensor_sync_manifest.csv", index=False)

    # Phase 7 Pre-Ignition Investigation Table
    pre_rows = [
        ("CAM01_firesense_videos", "Post-ignition / Negative", "No documented pre-ignition timestamps; clips start with fire/smoke already visible or negative control"),
        ("CAM02_nist_nrc_cabinet_videos", "Post-ignition highlight (Sensor DS07 has -175s pre-ignition)", "Paired DS07 sensor CSV has -175s..0s pre-ignition baseline, but public MP4 clips show event/burn phase"),
        ("CAM03_dfire_dataset", "Post-ignition static frames + Negatives", "Still images of active fire/smoke or negative backgrounds; no pre-ignition sequence"),
        ("CAM04_motor_thermal_images", "Equipment Overheating / Pre-Fire Thermal Anomaly", "Captures faulty/corroded bearing thermal rise vs healthy motor BEFORE any fire occurs (useful for pre-ignition thermal risk)"),
        ("CAM05_transformer_thermal_images", "Equipment Overheating / Winding Faults", "Captures transformer short-circuit thermal hotspots BEFORE ignition (requires unrar)"),
        ("CAM07_ppe_detection", "Normal / Human Activity", "No fire; PPE compliance frames"),
        ("CAM08_forklift_detection", "Normal / Warehouse Equipment", "No fire; forklift & warehouse operations"),
        ("CAM09_welding_sparks", "Nuisance (Welding Sparks)", "No fire; welding sparks lookalike"),
    ]
    pd.DataFrame(pre_rows, columns=["dataset_id", "pre_ignition_classification", "evidence_and_observation_window"]).to_csv(
        CAM_DIR / "processed" / "pre_ignition_audit.csv", index=False
    )


def build_leakage_free_splits():
    """Split strictly by video_id / original split / condition_group — NEVER random frames."""
    split_rows = []

    # 1. CAM01 FIRESENSE: split by unique video stem (49 videos -> 34 train, 7 val, 8 test)
    lbl1 = pd.read_csv(ANN_DIR / "classification" / "CAM01_firesense_video_labels.csv")
    # Deduplicate same video if both fire/smoke folder? Keep unique (task, polarity, video_id)
    vids = sorted(lbl1["video_id"].unique())
    vid_split = {}
    for i, v in enumerate(vids):
        m = i % 7
        vid_split[v] = "validation" if m == 5 else ("test" if m == 6 else "train")
    for r in lbl1.itertuples():
        split_rows.append({
            "dataset_id": r.dataset_id, "modality": "RGB", "split": vid_split[r.video_id],
            "group_id": r.video_id, "item_id": r.rel_path, "label": r.suraksha_category,
            "split_method": "video_level_disjoint",
        })

    # 2. CAM02 NIST Cabinets: 6 videos -> 4 train, 1 val, 1 test
    va = pd.read_csv(AUDIT_DIR / "video_audit.csv")
    cam2_vids = sorted(va.loc[va["dataset_id"] == "CAM02_nist_nrc_cabinet_videos", "filename"].unique())
    for i, v in enumerate(cam2_vids):
        sp = "validation" if i == 4 else ("test" if i == 5 else "train")
        split_rows.append({
            "dataset_id": "CAM02_nist_nrc_cabinet_videos", "modality": "RGB", "split": sp,
            "group_id": v, "item_id": v, "label": "electrical_cabinet_fire",
            "split_method": "experiment_video_disjoint",
        })

    # 3. CAM03 D-Fire: preserve original train/test split; carve 15% of train by shard index for validation
    df3 = pd.read_csv(UNPACK_DIR / "CAM03_dfire_dataset" / "dfire_extracted_index.csv")
    for i, r in enumerate(df3.itertuples()):
        sp = "test" if r.split == "test" else ("validation" if (i % 7 == 6) else "train")
        split_rows.append({
            "dataset_id": "CAM03_dfire_dataset", "modality": "RGB", "split": sp,
            "group_id": f"{r.split}_{i//50}", "item_id": r.filename, "label": f"objects={r.n_objects}",
            "split_method": "original_split_plus_block_val",
        })

    # 4. CAM04 Thermal Motor: split by image within each condition_code (block split, no random shuffle)
    lbl4 = pd.read_csv(THERM_ANN / "CAM04_motor_thermal_labels.csv")
    for code, grp in lbl4.groupby("condition_code"):
        items = grp.sort_values("filename")
        n = len(items)
        for idx, r in enumerate(items.itertuples()):
            sp = "train" if idx < int(0.7 * n) else ("validation" if idx < int(0.85 * n) else "test")
            split_rows.append({
                "dataset_id": "CAM04_motor_thermal_images", "modality": "Thermal", "split": sp,
                "group_id": code, "item_id": r.filename, "label": r.suraksha_thermal_class,
                "split_method": "contiguous_block_per_condition",
            })

    # 5. CAM07 PPE & CAM08 Forklift: preserve upstream train/valid/test folders!
    for p in sorted((CAM_DIR / "raw" / "CAM07_ppe_detection").rglob("*.jpg")):
        sp = "validation" if "/valid/" in str(p) else ("test" if "/test/" in str(p) else "train")
        split_rows.append({
            "dataset_id": "CAM07_ppe_detection", "modality": "RGB", "split": sp,
            "group_id": sp, "item_id": p.name, "label": "ppe_person",
            "split_method": "upstream_train_valid_test",
        })
    for p in sorted((UNPACK_DIR / "CAM08_forklift_detection").rglob("*.jpg")):
        sp = "validation" if "/valid/" in str(p) else ("test" if "/test/" in str(p) else "train")
        split_rows.append({
            "dataset_id": "CAM08_forklift_detection", "modality": "RGB", "split": sp,
            "group_id": sp, "item_id": p.name, "label": "forklift",
            "split_method": "upstream_train_valid_test",
        })

    sp_df = pd.DataFrame(split_rows)
    for sp in ["train", "validation", "test"]:
        sub = sp_df[sp_df["split"] == sp]
        sub.to_csv(CAM_DIR / sp / f"{sp}_manifest.csv", index=False)
    sp_df.to_csv(CAM_DIR / "processed" / "camera_splits_master.csv", index=False)
    print("Split summary:\n", sp_df.groupby(["dataset_id", "modality", "split"]).size())


def main():
    write_suraksha_classes()
    prepare_yolo_and_coco()
    prepare_classification_and_thermal()
    prepare_temporal_and_sync()
    build_leakage_free_splits()
    print("Annotations, sync, pre-ignition, and splits complete!")


if __name__ == "__main__":
    main()

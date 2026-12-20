#!/usr/bin/env python3
"""Deep schema, label, timestamp, and documentation audit across all 20 datasets."""

import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
RAW_DIR = BASE_DIR / "raw"
WORK_DIR = BASE_DIR / "processed" / "_work_unpacked"
ANALYSIS_DIR = BASE_DIR / "analysis"


def read_docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            xml_bytes = z.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
        return " ".join(texts)
    except Exception as e:
        return f"ERR: {e}"


def audit():
    report = {}

    # DS01
    df1 = pd.read_csv(RAW_DIR / "csv/DS01_industrial_hall_fire/Indoor Fire Dataset with Distributed Multi-Sensor Nodes_Industrial Hall.csv", low_memory=False)
    report["DS01"] = {
        "rows": len(df1), "cols": list(df1.columns),
        "scenario_label": df1["scenario_label"].value_counts(dropna=False).to_dict() if "scenario_label" in df1 else None,
        "anomaly_label": df1["anomaly_label"].value_counts(dropna=False).to_dict() if "anomaly_label" in df1 else None,
        "fire_label": df1["fire_label"].value_counts(dropna=False).to_dict() if "fire_label" in df1 else None,
        "progress_label": df1["progress_label"].value_counts(dropna=False).to_dict() if "progress_label" in df1 else None,
        "sensors": df1["Sensor_ID"].value_counts(dropna=False).to_dict() if "Sensor_ID" in df1 else None,
        "date_range": [str(df1["Date"].min()), str(df1["Date"].max())] if "Date" in df1 else None,
        "missing_by_col": df1.isna().mean().round(4).to_dict(),
    }

    # DS02 (both files)
    ds02_info = {}
    for fname in ["Indoor Fire Dataset with Distributed Multi-Sensor Nodes.csv", "indoor_fire_detection_multisensornodes_dataset.csv"]:
        df = pd.read_csv(RAW_DIR / "csv/DS02_en54_distributed_fire" / fname, low_memory=False)
        info = {"rows": len(df), "cols": list(df.columns), "missing_total_pct": round(float(df.isna().mean().mean() * 100), 4)}
        for col in ["scenario_label", "anomaly_label", "ternary_label", "fire_label", "progress_label", "Sensor_ID"]:
            if col in df.columns:
                info[col] = df[col].value_counts(dropna=False).to_dict()
        if "Date" in df.columns:
            info["date_range"] = [str(df["Date"].min()), str(df["Date"].max())]
        ds02_info[fname] = info
    report["DS02"] = ds02_info

    # DS03
    df3 = pd.read_csv(RAW_DIR / "csv/DS03_small_scale_fire/Laboratory Fire Dataset containing Multi Sensor Data.csv", low_memory=False)
    report["DS03"] = {
        "rows": len(df3), "cols": list(df3.columns),
        "scenario_label": df3["scenario_label"].value_counts(dropna=False).to_dict() if "scenario_label" in df3 else None,
        "intensity_label": df3["intensity_label"].value_counts(dropna=False).to_dict() if "intensity_label" in df3 else None,
        "Sensor_ID": df3["Sensor_ID"].value_counts(dropna=False).to_dict() if "Sensor_ID" in df3 else None,
        "date_range": [str(df3["Date"].min()), str(df3["Date"].max())] if "Date" in df3 else None,
        "missing_by_col": {k: round(v, 4) for k, v in df3.isna().mean().to_dict().items() if v > 0},
    }

    # DS04
    ds04_files = {}
    for p in sorted((RAW_DIR / "csv/DS04_indoor_lab_fire").glob("*.csv")):
        df = pd.read_csv(p)
        ds04_files[p.name] = {
            "rows": len(df), "cols": list(df.columns),
            "Status": df["Status"].value_counts(dropna=False).to_dict() if "Status" in df.columns else None,
            "Detector": df["Detector"].value_counts(dropna=False).to_dict() if "Detector" in df.columns else None,
            "time_sample": df["Time"].head(3).tolist() + df["Time"].tail(2).tolist() if "Time" in df.columns else None,
        }
    report["DS04"] = ds04_files

    # DS05
    ds05_dir = WORK_DIR / "DS05_en5420_chemical_fire_nuisance"
    docx_texts = {p.name: read_docx_text(p)[:1200] for p in sorted(ds05_dir.rglob("*.docx"))}
    csvs5 = sorted(ds05_dir.rglob("*.csv"))
    folders5 = {}
    for p in csvs5:
        folders5[p.parent.name] = folders5.get(p.parent.name, 0) + 1
    sample5 = pd.read_csv(csvs5[0])
    report["DS05"] = {
        "total_csvs": len(csvs5),
        "folders": folders5,
        "sample_cols": list(sample5.columns),
        "sample_head": sample5.head(2).to_dict(orient="records"),
        "docx_previews": docx_texts,
    }

    # DS06 NIST TN 1947
    ds06_dir = WORK_DIR / "DS06_nist_tn1947_smoke_alarm"
    tsvs = sorted(ds06_dir.rglob("*.tsv"))
    tsv_groups = {}
    for p in tsvs:
        key = str(p.relative_to(ds06_dir).parts[0])
        tsv_groups[key] = tsv_groups.get(key, 0) + 1
    sample_tsv_lines = tsvs[0].read_text(errors="replace").splitlines()[:15] if tsvs else []
    xl6 = pd.ExcelFile(RAW_DIR / "excel/DS06_nist_tn1947_smoke_alarm/summary_nistsmokebox_roomresults.xlsx")
    report["DS06"] = {
        "total_tsvs": len(tsvs),
        "tsv_groups": tsv_groups,
        "sample_tsv_name": str(tsvs[0].relative_to(ds06_dir)) if tsvs else None,
        "sample_tsv_lines": sample_tsv_lines,
        "excel_sheets": xl6.sheet_names,
    }

    # DS07 NIST FCD NRC Cabinets
    csvs7 = sorted((RAW_DIR / "csv/DS07_nist_fcd_nrc_cabinets").glob("*.csv"))
    total_rows7 = sum(sum(1 for _ in open(p)) - 1 for p in csvs7)
    s7 = pd.read_csv(csvs7[0])
    report["DS07"] = {
        "total_csvs": len(csvs7),
        "total_rows": total_rows7,
        "cols": list(s7.columns),
        "sample_time_min_max": [float(s7["Time (s)"].min()), float(s7["Time (s)"].max())],
    }

    # DS08 IoT Smoke Detection
    df8 = pd.read_csv(RAW_DIR / "csv/DS08_iot_smoke_detection/smoke_detection_iot.csv")
    report["DS08"] = {
        "rows": len(df8), "cols": list(df8.columns),
        "Fire_Alarm": df8["Fire_Alarm"].value_counts(dropna=False).to_dict(),
        "UTC_range": [int(df8["UTC"].min()), int(df8["UTC"].max())],
        "UTC_iso_range": [str(pd.to_datetime(df8["UTC"].min(), unit="s", utc=True)), str(pd.to_datetime(df8["UTC"].max(), unit="s", utc=True))],
    }

    # DS09 SB112
    ds09_info = {}
    for p in sorted((RAW_DIR / "excel/DS09_sb112_fire_smoke_gas").glob("*.xlsx")):
        xl = pd.ExcelFile(p)
        tot = 0
        sheets = {}
        for sh in xl.sheet_names:
            d = pd.read_excel(p, sheet_name=sh)
            tot += len(d)
            sheets[sh] = {"rows": len(d), "units": d["unit"].unique().tolist() if "unit" in d else None, "min": float(d["data_value"].min()) if "data_value" in d else None, "max": float(d["data_value"].max()) if "data_value" in d else None}
        ds09_info[p.name] = {"total_rows": tot, "sheets": sheets}
    report["DS09"] = ds09_info

    # DS10 IoT IAQ
    df10 = pd.read_excel(RAW_DIR / "excel/DS10_iot_indoor_air_quality/air quality dataset.xlsx")
    report["DS10"] = {
        "rows": len(df10), "cols": list(df10.columns),
        "last_col_counts": df10[df10.columns[-1]].value_counts(dropna=False).to_dict(),
        "ts_range": [str(df10["Timestamp"].min()), str(df10["Timestamp"].max())],
    }

    # DS11 UCI Air Quality
    df11 = pd.read_excel(RAW_DIR / "csv/../other_formats/DS11_uci_air_quality") if False else pd.read_excel(WORK_DIR / "DS11_uci_air_quality/air_quality/AirQualityUCI.xlsx")
    neg200 = {c: int((df11[c] == -200).sum()) for c in df11.select_dtypes(include=[np.number]).columns}
    report["DS11"] = {"rows": len(df11), "cols": list(df11.columns), "sentinel_minus200_counts": neg200}

    # DS12 UCI Appliances Energy
    df12 = pd.read_csv(WORK_DIR / "DS12_uci_appliances_energy/appliances_energy_prediction/energydata_complete.csv")
    report["DS12"] = {"rows": len(df12), "cols": list(df12.columns), "date_range": [str(df12["date"].min()), str(df12["date"].max())]}

    # DS13 UCI Gas Sensor Drift
    batches13 = sorted((WORK_DIR / "DS13_uci_gas_sensor_drift_conc/gas_sensor_drift_conc").glob("*.dat"))
    rows13 = 0
    gases13 = {}
    for b in batches13:
        dfb = pd.read_csv(b, sep=r"\s+", header=None)
        rows13 += len(dfb)
        # col 0 format: "gas_id;conc"
        gas_ids = dfb[0].astype(str).str.split(";").str[0].value_counts().to_dict()
        for k, v in gas_ids.items():
            gases13[k] = gases13.get(k, 0) + v
    report["DS13"] = {"total_rows": rows13, "cols": 129, "batches": len(batches13), "gas_class_counts": gases13}

    # DS14 SKAB
    skab_root = WORK_DIR / "DS14_skab_industrial_anomaly/SKAB-master/SKAB-master/data"
    skab_groups = {}
    for grp in ["anomaly-free", "valve1", "valve2", "other"]:
        files = sorted((skab_root / grp).glob("*.csv"))
        r_cnt = 0
        anom_cnt = 0
        for f in files:
            d = pd.read_csv(f, sep=";")
            r_cnt += len(d)
            if "anomaly" in d.columns:
                anom_cnt += int((d["anomaly"] == 1).sum())
        skab_groups[grp] = {"files": len(files), "rows": r_cnt, "anomaly_rows": anom_cnt}
    report["DS14"] = skab_groups

    # DS15 PMSM Inverter Fault
    pmsm_dir = WORK_DIR / "DS15_pmsm_inverter_fault/PMSM-inverter-fault-diagnosis-1.0.0/PMSM-inverter-fault-diagnosis-1.0.0"
    df15 = pd.read_csv(pmsm_dir / "processed_data/converted_dataset-2.csv")
    readme15 = (pmsm_dir / "README.md").read_text(errors="replace")[:1500] if (pmsm_dir / "README.md").exists() else ""
    report["DS15"] = {
        "rows": len(df15), "cols": list(df15.columns),
        "FDD_counts": df15["FDD"].value_counts(dropna=False).to_dict(),
        "readme_preview": readme15,
    }

    # DS16 Ball Bearing Vibration
    df16 = pd.read_csv(RAW_DIR / "csv/DS16_ball_bearing_vibration/Machines_Data.csv")
    report["DS16"] = {
        "rows": len(df16), "cols": list(df16.columns),
        "last_cols_sample": {c: df16[c].value_counts(dropna=False).head(10).to_dict() for c in df16.columns[-4:]},
    }

    # DS17 AI4I 2020
    df17 = pd.read_csv(WORK_DIR / "DS17_uci_ai4i_2020_maintenance/ai4i_2020/ai4i2020.csv")
    report["DS17"] = {
        "rows": len(df17), "cols": list(df17.columns),
        "Machine_failure": df17["Machine failure"].value_counts().to_dict(),
        "failure_subtypes": {c: int(df17[c].sum()) for c in ["TWF", "HDF", "PWF", "OSF", "RNF"]},
    }

    # DS18 Electrical Grid Faults
    df18a = pd.read_csv(RAW_DIR / "csv/DS18_electrical_grid_faults/classData.csv")
    df18b = pd.read_csv(RAW_DIR / "csv/DS18_electrical_grid_faults/detect_dataset.csv")
    report["DS18"] = {
        "classData_rows": len(df18a),
        "classData_fault_tuples": df18a[["G", "C", "B", "A"]].value_counts().to_dict(),
        "detect_rows": len(df18b),
        "detect_Output": df18b["Output (S)"].value_counts().to_dict(),
    }

    # DS19 LoRa Gas Leakage
    xl19 = pd.ExcelFile(RAW_DIR / "excel/DS19_lora_gas_leakage/DataPaperLoRaWAN.xlsx")
    report["DS19"] = {"sheets": xl19.sheet_names}

    # DS20 Resisto
    df20 = pd.read_csv(RAW_DIR / "csv/DS20_resisto_fire_sensors/indendios_timerseries_zenodo_202411151103.csv")
    report["DS20"] = {
        "rows": len(df20), "cols": list(df20.columns),
        "fire_alert_status": df20["fire_alert_status"].value_counts(dropna=False).to_dict(),
        "sites": df20["site_id"].nunique(), "sensors": df20["sensor_ns_id"].nunique(),
        "time_range": [str(df20["time"].min()), str(df20["time"].max())],
    }

    # Convert tuple keys to strings for json
    def sanitize(o):
        if isinstance(o, dict):
            return {str(k): sanitize(v) for k, v in o.items()}
        if isinstance(o, list):
            return [sanitize(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return o

    out = ANALYSIS_DIR / "deep_schema_audit.json"
    out.write_text(json.dumps(sanitize(report), indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    audit()

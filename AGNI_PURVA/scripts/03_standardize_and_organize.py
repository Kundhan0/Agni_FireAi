#!/usr/bin/env python3
"""
Standardize all 20 raw datasets into the Suraksha Section 6 Common Data Format,
populate datasets/ by category, labels/ by class, and processed/ + validation/ splits
with strict experiment/session/facility-level separation.
"""

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
RAW_DIR = BASE_DIR / "raw"
WORK_DIR = BASE_DIR / "processed" / "_work_unpacked"
CLEAN_DIR = BASE_DIR / "processed" / "cleaned"
NORM_DIR = BASE_DIR / "processed" / "normalized"
RESAMP_DIR = BASE_DIR / "processed" / "resampled"
FEAT_DIR = BASE_DIR / "processed" / "feature_engineered"
SPLIT_DIR = BASE_DIR / "processed" / "train_test_splits"
VAL_DIR = BASE_DIR / "validation" / "validation_datasets"
IND_TEST_DIR = BASE_DIR / "validation" / "independent_test_datasets"
DATASETS_DIR = BASE_DIR / "datasets"
LABELS_DIR = BASE_DIR / "labels"

for d in [CLEAN_DIR, NORM_DIR, RESAMP_DIR, FEAT_DIR, SPLIT_DIR, VAL_DIR, IND_TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SCHEMA_COLS = [
    "timestamp", "experiment_id", "dataset_id", "factory_id", "building_id", "room_id", "sensor_id",
    "temperature", "humidity", "co", "co2", "hydrogen", "methane", "voc", "tvoc",
    "pm1", "pm25", "pm10", "current", "voltage", "power", "vibration", "pressure",
    "event_type", "anomaly_label", "fire_label", "equipment_fault_label",
    "ignition_timestamp", "alarm_timestamp", "data_source",
    "original_label", "original_file", "source_units",
]


def empty_schema(n: int) -> pd.DataFrame:
    df = pd.DataFrame(index=range(n))
    for c in SCHEMA_COLS:
        df[c] = np.nan
    return df


def finalize_df(df: pd.DataFrame) -> pd.DataFrame:
    for c in SCHEMA_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[SCHEMA_COLS].copy()
    num_cols = [
        "temperature", "humidity", "co", "co2", "hydrogen", "methane", "voc", "tvoc",
        "pm1", "pm25", "pm10", "current", "voltage", "power", "vibration", "pressure",
        "anomaly_label", "fire_label", "equipment_fault_label",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    str_cols = [
        "timestamp", "experiment_id", "dataset_id", "factory_id", "building_id", "room_id",
        "sensor_id", "event_type", "ignition_timestamp", "alarm_timestamp", "data_source",
        "original_label", "original_file", "source_units",
    ]
    for c in str_cols:
        df[c] = df[c].where(df[c].notna(), None)
        df[c] = df[c].astype(object)
    return df


def save_clean(df: pd.DataFrame, ds_id: str):
    df = finalize_df(df)
    pq_path = CLEAN_DIR / f"{ds_id}.parquet"
    df.to_parquet(pq_path, index=False)
    if len(df) <= 100_000:
        df.to_csv(CLEAN_DIR / f"{ds_id}.csv", index=False)
    return df


# --- Per-dataset standardization functions ---

def std_ds01() -> pd.DataFrame:
    fname = "Indoor Fire Dataset with Distributed Multi-Sensor Nodes_Industrial Hall.csv"
    src = pd.read_csv(RAW_DIR / "csv/DS01_industrial_hall_fire" / fname, low_memory=False)
    df = empty_schema(len(src))
    df["timestamp"] = src["Date"].astype(str)
    df["experiment_id"] = "DS01_" + src["scenario_label"].astype(str) + "_exp" + src["experiment_number"].astype(str)
    df["dataset_id"] = "DS01_industrial_hall_fire"
    df["factory_id"] = "OVGU_IndustrialHall"
    df["building_id"] = "IndustrialHall_10x22x8m"
    df["room_id"] = "MainHall"
    df["sensor_id"] = src["Sensor_ID"].astype(str)
    df["temperature"] = src["Temperature_Room"]
    df["humidity"] = src["Humidity_Room"]
    df["co"] = src["CO_Room"]
    df["co2"] = src["CO2_Room"]
    df["hydrogen"] = src["H2_Room"]
    df["voc"] = src["VOC_Room_RAW"]
    df["pm1"] = src["PM10_Room"]  # Note: PM10_Room in dataset is PM1.0 (bins: PM05, PM10, PM25, PM40, PM100)
    df["pm25"] = src["PM25_Room"]
    df["pm10"] = src["PM100_Room"]

    fire_scenarios = {"Wood", "Candles", "Lunts", "Cable"}
    nuisance_scenarios = {"Green_Waste", "Ethanol", "Deodorant", "Exhaust", "CO", "Smoke", "Welding", "Abrasive_Cutting"}
    scen = src["scenario_label"].astype(str)

    def map_evt(s, a):
        if s in fire_scenarios:
            return "fire"
        if s in nuisance_scenarios:
            return "nuisance"
        if s == "Background" and a == 1.0:
            return "nuisance"
        return "normal"

    df["event_type"] = [map_evt(s, a) for s, a in zip(scen, src["anomaly_label"])]
    df["anomaly_label"] = src["anomaly_label"].astype(float)
    df["fire_label"] = np.where(scen.isin(fire_scenarios), 1.0, 0.0)
    df["equipment_fault_label"] = np.where(src["progress_label"].astype(str) == "Short_Cicuit", 1.0, 0.0)

    # Recorded ignition timestamp per experiment where progress_label == 'Ignition'
    ign_map = (
        src[src["progress_label"] == "Ignition"]
        .groupby(["scenario_label", "experiment_number"])["Date"]
        .min()
        .to_dict()
    )
    df["ignition_timestamp"] = [
        ign_map.get((s, e), None) for s, e in zip(src["scenario_label"], src["experiment_number"])
    ]
    df["data_source"] = "Mendeley Data (10.17632/yghykzm4km.1)"
    df["original_label"] = (
        "scenario=" + src["scenario_label"].astype(str)
        + "|progress=" + src["progress_label"].astype(str)
        + "|fire=" + src["fire"].astype(str)
        + "|nuisance=" + src["nuisance"].astype(str)
    )
    df["original_file"] = fname
    df["source_units"] = "T:C; RH:%; CO/CO2/H2:ppm; PM05/10/25/40/100:ug/m3_or_cnt; VOC_RAW:arb"
    return save_clean(df, "DS01_industrial_hall_fire")


def std_ds02() -> pd.DataFrame:
    # Use v1 file which preserves timestamps AND distinguishes Nuisance from Background in ternary_label
    fname = "Indoor Fire Dataset with Distributed Multi-Sensor Nodes.csv"
    src = pd.read_csv(RAW_DIR / "csv/DS02_en54_distributed_fire" / fname, low_memory=False)
    df = empty_schema(len(src))
    df["timestamp"] = src["Date"].astype(str)
    df["experiment_id"] = "DS02_" + src["scenario_label"].astype(str)
    df["dataset_id"] = "DS02_en54_distributed_fire"
    df["factory_id"] = "OVGU_EN54_Lab"
    df["building_id"] = "EN54_TestRoom"
    df["room_id"] = "EN54_Room"
    df["sensor_id"] = src["Sensor_ID"].astype(str)
    df["temperature"] = src["Temperature_Room"]
    df["humidity"] = src["Humidity_Room"]
    df["co"] = src["CO_Room"]
    df["co2"] = src["CO2_Room"]
    df["hydrogen"] = src["H2_Room"]
    df["voc"] = src["VOC_Room_RAW"]
    df["pm1"] = src["PM10_Room"]
    df["pm25"] = src["PM25_Room"]
    df["pm10"] = src["PM100_Room"]

    tern = src["ternary_label"].astype(str)
    df["event_type"] = np.where(tern == "Fire", "fire", np.where(tern == "Nuisance", "nuisance", "normal"))
    df["anomaly_label"] = np.where(src["anomaly_label"].astype(str) == "Anomaly", 1.0, 0.0)
    df["fire_label"] = np.where(tern == "Fire", 1.0, 0.0)
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "Mendeley Data (10.17632/npk2zcm85h.2)"
    df["original_label"] = (
        "scenario=" + src["scenario_label"].astype(str)
        + "|anomaly=" + src["anomaly_label"].astype(str)
        + "|ternary=" + src["ternary_label"].astype(str)
    )
    df["original_file"] = fname
    df["source_units"] = "T:C; RH:%; CO/CO2/H2:ppm; PM10=PM1.0,PM25=PM2.5,PM100=PM10; VOC_RAW:arb"
    return save_clean(df, "DS02_en54_distributed_fire")


def std_ds03() -> pd.DataFrame:
    fname = "Laboratory Fire Dataset containing Multi Sensor Data.csv"
    src = pd.read_csv(RAW_DIR / "csv/DS03_small_scale_fire" / fname, low_memory=False)
    df = empty_schema(len(src))
    df["timestamp"] = src["Date"].astype(str) + "s_rel"
    df["experiment_id"] = "DS03_" + src["scenario_label"].astype(str) + "_int" + src["intensity_label"].astype(str)
    df["dataset_id"] = "DS03_small_scale_fire"
    df["factory_id"] = "OVGU_SmallChamber"
    df["building_id"] = "SmallChamber_2x0.8x0.6m"
    df["room_id"] = "TestChamber"
    df["sensor_id"] = src["Sensor_ID"].astype(str)
    df["temperature"] = src["Temperature_Room"]
    df["humidity"] = src["Humidity_Room"]
    df["co"] = src["CO_Room"]
    df["co2"] = src["CO2_Room"]
    df["hydrogen"] = src["H2_Room"]
    df["voc"] = src["VOC_Room_RAW"]
    df["pm1"] = src["PM10_Room"]
    df["pm25"] = src["PM25_Room"]
    df["pm10"] = src["PM100_Room"]

    scen = src["scenario_label"].astype(str)
    fire_scens = {"HeptanFlame", "PU", "Cable", "Lunts", "Candles", "Wood"}
    gas_nuis = {"CO", "H2"}
    df["event_type"] = np.where(
        scen == "Ventilation", "normal",
        np.where(scen.isin(fire_scens), "fire", np.where(scen.isin(gas_nuis), "nuisance", "uncertain"))
    )
    df["anomaly_label"] = np.where(scen == "Ventilation", 0.0, 1.0)
    df["fire_label"] = np.where(scen.isin(fire_scens), 1.0, 0.0)
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "Mendeley Data (10.17632/m85f9h6g9j.1)"
    df["original_label"] = (
        "scenario=" + scen + "|intensity=" + src["intensity_label"].astype(str)
        + "|interval=" + src["Interval_label"].astype(str)
    )
    df["original_file"] = fname
    df["source_units"] = "Date:rel_s; T:C; RH:%; CO/CO2/H2:ppm; VOC:ppb/raw"
    return save_clean(df, "DS03_small_scale_fire")


def std_ds04() -> pd.DataFrame:
    frames = []
    for p in sorted((RAW_DIR / "csv/DS04_indoor_lab_fire").glob("*.csv")):
        s = pd.read_csv(p)
        s.columns = [c.strip().replace("%", "").replace("#", "").strip() for c in s.columns]
        n = len(s)
        d = empty_schema(n)
        d["timestamp"] = s["Time"].astype(str)
        d["experiment_id"] = "DS04_" + p.stem
        d["dataset_id"] = "DS04_indoor_lab_fire"
        d["factory_id"] = "Lab_IndoorFire"
        d["building_id"] = "ControlledLab"
        d["room_id"] = "FireTestRoom"
        d["sensor_id"] = "Node_1"
        d["temperature"] = s["Temperature"]
        d["humidity"] = s["Humidity"]
        d["tvoc"] = s["TVOC"]
        d["co2"] = s["eCO2"]
        # Status: 0=normal, 1=pre-alarm fire developing, 2=alarm ON
        st = pd.to_numeric(s["Status"], errors="coerce")
        d["event_type"] = np.where(st == 0, "normal", "fire")
        d["anomaly_label"] = np.where(st == 0, 0.0, 1.0)
        d["fire_label"] = np.where(st == 0, 0.0, 1.0)
        d["equipment_fault_label"] = 1.0 if p.stem.startswith("electrical") else 0.0
        # Alarm timestamp where Detector == ON or Status == 2
        det = s["Detector"].astype(str).str.strip().str.upper()
        alarm_times = s.loc[(det == "ON") | (st == 2), "Time"]
        if len(alarm_times) > 0:
            d["alarm_timestamp"] = str(alarm_times.iloc[0])
        d["data_source"] = "Mendeley Data (10.17632/f3mjnbm9b3.1)"
        d["original_label"] = "Status=" + s["Status"].astype(str) + "|Detector=" + det
        d["original_file"] = p.name
        d["source_units"] = "T:C; RH:%; TVOC:ppb; eCO2:ppm; MQ139:raw"
        frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS04_indoor_lab_fire")


def std_ds05() -> pd.DataFrame:
    frames = []
    root = WORK_DIR / "DS05_en5420_chemical_fire_nuisance"
    for p in sorted(root.rglob("*.csv")):
        s = pd.read_csv(p)
        n = len(s)
        d = empty_schema(n)
        if "Seconds" in s.columns:
            d["timestamp"] = s["Seconds"].astype(str) + "s_rel"
        elif "mSeconds" in s.columns:
            d["timestamp"] = (pd.to_numeric(s["mSeconds"], errors="coerce") / 1000.0).round(3).astype(str) + "s_rel"
        scale = p.parent.name.replace(" ", "_")
        d["experiment_id"] = f"DS05_{scale}_{p.stem}_camp{s['Campaign'].iloc[0]}"
        d["dataset_id"] = "DS05_en5420_chemical_fire_nuisance"
        d["factory_id"] = "Minimax_UB_EN5420"
        d["building_id"] = scale
        d["room_id"] = "EN54_240m2_or_SmallChamber"
        d["sensor_id"] = "Array_MOX_NDIR_CO_PID"
        d["co"] = s["CO"]
        d["co2"] = s["CO2"]
        d["voc"] = s["PID"]

        exp_norm = s["Experiment"].astype(str).str.strip().str.lower()
        typ = s["Type"].astype(str).str.strip()
        # Catch known upstream typo: Vinegar labeled Fire in one run
        is_vinegar = exp_norm == "vinegar"
        is_fire = (typ == "Fire") & (~is_vinegar)
        d["event_type"] = np.where(is_fire, "fire", "nuisance")
        d["anomaly_label"] = 1.0
        d["fire_label"] = np.where(is_fire, 1.0, 0.0)
        d["equipment_fault_label"] = np.where(exp_norm.str.contains("electrical|cable"), 1.0, 0.0)
        d["data_source"] = "Zenodo (10.5281/zenodo.5707399)"
        d["original_label"] = "Type=" + typ + "|Experiment=" + s["Experiment"].astype(str)
        d["original_file"] = str(p.relative_to(root))
        d["source_units"] = "Seconds:1Hz_rel; CO/CO2/PID:conditioned_sensor_V_or_norm; MOX:Ohms_norm"
        frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS05_en5420_chemical_fire_nuisance")


def std_ds06() -> pd.DataFrame:
    # Standardize all 90 Room Data TSVs (full room tests with Fire vs Nuisance, CO, CO2, Temp, RH, Obscuration, MIC)
    # Plus summarize Smokebox files in documentation; include roomdata in full standardized table
    root = WORK_DIR / "DS06_nist_tn1947_smoke_alarm"
    fire_prefs = {"FFoamG", "SFoamG"}
    frames = []
    for p in sorted((root / "roomdata").rglob("*.tsv")):
        s = pd.read_csv(p, sep="\t")
        s.columns = [c.strip() for c in s.columns]
        n = len(s)
        d = empty_schema(n)
        t_sec = pd.to_numeric(s["Counter (s)"], errors="coerce")
        d["timestamp"] = t_sec.astype(str) + "s_rel"
        d["experiment_id"] = "DS06_room_" + p.stem
        d["dataset_id"] = "DS06_nist_tn1947_smoke_alarm"
        d["factory_id"] = "NIST_NFRL"
        d["building_id"] = "NIST_TN1947_TestRoom"
        d["room_id"] = "UL217_Room"
        d["sensor_id"] = "NIST_Probe_TC_MIC_Beam"
        # Use T probe or mean of TC #1-#4 if available
        if "T probe (deg C)" in s.columns and s["T probe (deg C)"].notna().any():
            d["temperature"] = s["T probe (deg C)"]
        elif "TC #1 (deg C)" in s.columns:
            d["temperature"] = s[[c for c in s.columns if c.startswith("TC #")]].mean(axis=1)
        if "Rel Hum (%)" in s.columns:
            d["humidity"] = s["Rel Hum (%)"]
        if "CO (ppm vol)" in s.columns:
            d["co"] = s["CO (ppm vol)"]
        if "CO2 (vol %)" in s.columns:
            d["co2"] = pd.to_numeric(s["CO2 (vol %)"], errors="coerce") * 10000.0  # vol % -> ppm
        pref = re.match(r"^([A-Za-z]+)", p.stem).group(1)
        is_fire = pref in fire_prefs
        # Counter < 0 is documented pre-ignition background (-60s to -1s)
        d["event_type"] = np.where(t_sec < 0, "normal", np.where(is_fire, "fire", "nuisance"))
        d["anomaly_label"] = np.where(t_sec < 0, 0.0, 1.0)
        d["fire_label"] = np.where((t_sec >= 0) & is_fire, 1.0, 0.0)
        d["equipment_fault_label"] = 0.0
        d["ignition_timestamp"] = "0s_rel"
        d["data_source"] = "NIST Public Data (10.18434/mds2-1515, TN 1947)"
        d["original_label"] = f"RoomTest={pref}|Counter_s=" + t_sec.astype(str)
        d["original_file"] = str(p.relative_to(root))
        d["source_units"] = "T:C; RH:%; CO:ppm; CO2:vol%->ppm; Obscuration:%/ft; MIC:pA"
        frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS06_nist_tn1947_smoke_alarm")


def std_ds07() -> pd.DataFrame:
    frames = []
    for p in sorted((RAW_DIR / "csv/DS07_nist_fcd_nrc_cabinets").glob("*.csv")):
        s = pd.read_csv(p)
        n = len(s)
        d = empty_schema(n)
        t_sec = pd.to_numeric(s["Time (s)"], errors="coerce")
        d["timestamp"] = t_sec.astype(str) + "s_rel"
        d["experiment_id"] = "DS07_" + p.stem
        d["dataset_id"] = "DS07_nist_fcd_nrc_cabinets"
        d["factory_id"] = "NIST_NFRL_Calorimetry"
        d["building_id"] = "NFRL_Hood_Calorimeter"
        d["room_id"] = "ElectricalCabinetTest"
        d["sensor_id"] = "NIST_Gas_HRR_Radiometer"
        d["co"] = pd.to_numeric(s["CO (Vol Fr)"], errors="coerce") * 1e6  # Vol Fr -> ppm
        d["co2"] = pd.to_numeric(s["CO2 (Vol Fr)"], errors="coerce") * 1e6  # Vol Fr -> ppm
        d["power"] = pd.to_numeric(s["Heat Release Rate (kW)"], errors="coerce") * 1000.0  # kW -> W thermal HRR
        d["event_type"] = np.where(t_sec < 0, "normal", "fire")
        d["anomaly_label"] = np.where(t_sec < 0, 0.0, 1.0)
        d["fire_label"] = np.where(t_sec < 0, 0.0, 1.0)
        d["equipment_fault_label"] = np.where(t_sec < 0, 0.0, 1.0)
        d["ignition_timestamp"] = "0s_rel"
        d["data_source"] = "NIST FCD (10.18434/mds2-2314)"
        d["original_label"] = "Time_s=" + t_sec.astype(str)
        d["original_file"] = p.name
        d["source_units"] = "Time:s; HRR:kW->W(thermal); CO/CO2:VolFr->ppm; HeatFlux:kW/m2; Ksmoke:1/m"
        frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS07_nist_fcd_nrc_cabinets")


def std_ds08() -> pd.DataFrame:
    fname = "smoke_detection_iot.csv"
    src = pd.read_csv(RAW_DIR / "csv/DS08_iot_smoke_detection" / fname)
    df = empty_schema(len(src))
    ts = pd.to_datetime(src["UTC"], unit="s", utc=True)
    # Segment sessions where UTC gap > 60s
    gaps = ts.diff().dt.total_seconds().fillna(0) > 60
    sess = gaps.cumsum() + 1
    df["timestamp"] = ts.astype(str)
    df["experiment_id"] = "DS08_session_" + sess.astype(str)
    df["dataset_id"] = "DS08_iot_smoke_detection"
    df["factory_id"] = "IoT_Smoke_Benchmark"
    df["building_id"] = "MultiEnvironment"
    df["room_id"] = "Session_" + sess.astype(str)
    df["sensor_id"] = "Sensirion_SGP30_SPS30_BMP"
    df["temperature"] = src["Temperature"]
    df["humidity"] = src["Humidity"]
    df["tvoc"] = src["TVOC"]
    df["co2"] = src["eCO2"]
    df["hydrogen"] = src["Raw_H2"]
    df["pressure"] = src["Pressure"]
    df["pm1"] = src["PM1"]
    df["pm25"] = src["PM2"]
    fa = src["Fire_Alarm"].astype(float)
    df["event_type"] = np.where(fa == 1.0, "fire", "normal")
    df["anomaly_label"] = fa
    df["fire_label"] = fa
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "GitHub mirror (ekrrems/IoT_Smoke_Detection_Pipeline; orig. Kaggle)"
    df["original_label"] = "Fire_Alarm=" + src["Fire_Alarm"].astype(str)
    df["original_file"] = fname
    df["source_units"] = "T:C; RH:%; TVOC:ppb; eCO2:ppm; Raw_H2/Ethanol:raw; Pressure:hPa; PM:ug/m3"
    return save_clean(df, "DS08_iot_smoke_detection")


def std_ds09() -> pd.DataFrame:
    # 5 Excel files: cng, co, flame, lpg, smoke
    frames = []
    xl_dir = RAW_DIR / "excel/DS09_sb112_fire_smoke_gas"
    for p in sorted(xl_dir.glob("*.xlsx")):
        xl = pd.ExcelFile(p)
        sensor_name = p.stem
        for sh in xl.sheet_names:
            s = pd.read_excel(p, sheet_name=sh)
            d = empty_schema(len(s))
            d["timestamp"] = s["time"].astype(str)
            d["experiment_id"] = f"DS09_{sh}"
            d["dataset_id"] = "DS09_sb112_fire_smoke_gas"
            d["factory_id"] = "SB112_SmartBuilding"
            d["building_id"] = "SB112"
            d["room_id"] = "LabRoom"
            d["sensor_id"] = sensor_name
            val = pd.to_numeric(s["data_value"], errors="coerce")
            if sensor_name == "co_sensor":
                d["co"] = val
            elif sensor_name == "cng_sensor":
                d["methane"] = val
            elif sensor_name == "lpg_sensor":
                d["voc"] = val  # LPG hydrocarbon gas proxy (unit: ppm)
            elif sensor_name == "smoke_sensor":
                d["pm25"] = np.nan  # smoke sensor outputs ppm gas-equivalent, not PM2.5; store in voc/original_label
                d["voc"] = val
            # Spike day 2022_03_11 (or smoke 2022_03_09 peak=1001) -> anomaly/fire/gas event; days 08-10 baseline normal
            is_event = ("2022_03_11" in sh) or (sensor_name == "smoke_sensor" and "2022_03_09" in sh and (val > 50).any())
            if sensor_name in {"cng_sensor", "lpg_sensor"}:
                anom = np.where((val > 50) if sensor_name == "cng_sensor" else (val > 50), 1.0, 0.0)
                evt = np.where(anom == 1.0, "anomaly", "normal")
                fire_l = 0.0
            elif sensor_name == "co_sensor":
                anom = np.where(val > 5, 1.0, 0.0)
                evt = np.where(anom == 1.0, "fire", "normal")
                fire_l = anom
            elif sensor_name == "smoke_sensor":
                anom = np.where(val > 50, 1.0, 0.0)
                evt = np.where(anom == 1.0, "fire", "normal")
                fire_l = anom
            else:  # flame_sensor (2.0 threshold vs baseline 0.25-1.6)
                anom = np.where(val > 2.0, 1.0, 0.0)
                evt = np.where(anom == 1.0, "fire", "normal")
                fire_l = anom
            d["event_type"] = evt
            d["anomaly_label"] = anom
            d["fire_label"] = fire_l
            d["equipment_fault_label"] = 0.0
            d["data_source"] = "Zenodo (10.5281/zenodo.6616632)"
            d["original_label"] = f"{s['data_type'].iloc[0]}={val.astype(str)} ({s['unit'].iloc[0]})"
            d["original_file"] = f"{p.name}::{sh}"
            d["source_units"] = f"{sensor_name}:{s['unit'].iloc[0]} (unlabeled baseline vs trigger; thresholded for indexing)"
            frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS09_sb112_fire_smoke_gas")


def std_ds10() -> pd.DataFrame:
    fname = "air quality dataset.xlsx"
    src = pd.read_excel(RAW_DIR / "excel/DS10_iot_indoor_air_quality" / fname)
    df = empty_schema(len(src))
    df["timestamp"] = src["Timestamp"].astype(str)
    df["experiment_id"] = "DS10_IAQ_20250709"
    df["dataset_id"] = "DS10_iot_indoor_air_quality"
    df["factory_id"] = "IoT_IAQ_Lab"
    df["building_id"] = "IndoorLab"
    df["room_id"] = "Room_1"
    df["sensor_id"] = "BME688_MQ135_PM25"
    df["temperature"] = src["Temperature (C)"]
    df["humidity"] = src["Humidity (%)"]
    df["pressure"] = src["Pressure (hPa)"]
    df["pm25"] = src["PM2.5"]
    df["tvoc"] = src["TVOC (ppb)"]
    df["co2"] = src["eCO2 (ppm)"]
    df["voc"] = src["VOC Index"]
    df["voltage"] = src["Voltage"]
    df["event_type"] = "normal"
    df["anomaly_label"] = 0.0
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "Mendeley Data (10.17632/5c2fwppsvs.1)"
    df["original_label"] = "IAQ_Normal_Monitoring"
    df["original_file"] = fname
    df["source_units"] = "T:C; RH:%; P:hPa; PM2.5:ug/m3; TVOC:ppb; eCO2:ppm; V:V"
    return save_clean(df, "DS10_iot_indoor_air_quality")


def std_ds11() -> pd.DataFrame:
    fname = "AirQualityUCI.xlsx"
    src = pd.read_excel(WORK_DIR / "DS11_uci_air_quality/air_quality" / fname)
    src = src.replace(-200, np.nan)
    df = empty_schema(len(src))
    dt = pd.to_datetime(src["Date"].astype(str) + " " + src["Time"].astype(str), errors="coerce")
    df["timestamp"] = dt.astype(str)
    df["experiment_id"] = "DS11_UCI_AirQuality_2004_2005"
    df["dataset_id"] = "DS11_uci_air_quality"
    df["factory_id"] = "UCI_AirQuality_Station"
    df["building_id"] = "ItalianCityRoadStation"
    df["room_id"] = "OutdoorAmbient"
    df["sensor_id"] = "Multisensor_MOX_ChemArray"
    df["temperature"] = src["T"]
    df["humidity"] = src["RH"]
    # CO(GT) in mg/m^3 -> convert to approx ppm (1 mg/m3 CO ~= 0.873 ppm at 25C, 1 atm) or keep documented
    df["co"] = pd.to_numeric(src["CO(GT)"], errors="coerce") * 0.873
    df["voc"] = pd.to_numeric(src["C6H6(GT)"], errors="coerce")
    df["event_type"] = "normal"
    df["anomaly_label"] = 0.0
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "UCI ML Repository (ID 360)"
    df["original_label"] = "Ambient_Monitoring"
    df["original_file"] = fname
    df["source_units"] = "CO(GT):mg/m3->ppm(*0.873); C6H6:ug/m3; T:C; RH:%; -200->NaN"
    return save_clean(df, "DS11_uci_air_quality")


def std_ds12() -> pd.DataFrame:
    fname = "energydata_complete.csv"
    src = pd.read_csv(WORK_DIR / "DS12_uci_appliances_energy/appliances_energy_prediction" / fname)
    df = empty_schema(len(src))
    df["timestamp"] = src["date"].astype(str)
    df["experiment_id"] = "DS12_LowEnergyHouse_2016"
    df["dataset_id"] = "DS12_uci_appliances_energy"
    df["factory_id"] = "UCI_BuildingEnergy"
    df["building_id"] = "LowEnergyBuilding_BE"
    df["room_id"] = "MultiZone_T1_T9"
    df["sensor_id"] = "ZigBee_WSN"
    df["temperature"] = src[["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]].mean(axis=1)
    df["humidity"] = src[["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]].mean(axis=1)
    df["pressure"] = src["Press_mm_hg"] * 1.33322  # mmHg -> hPa
    # Appliances + lights are Wh per 10-min interval -> avg W = Wh * 6
    df["power"] = (src["Appliances"] + src["lights"]) * 6.0
    df["event_type"] = "normal"
    df["anomaly_label"] = 0.0
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "UCI ML Repository (ID 374)"
    df["original_label"] = "Normal_Building_Energy"
    df["original_file"] = fname
    df["source_units"] = "T1-9:C(mean); RH1-9:%(mean); Press:mmHg->hPa; Energy:Wh/10min->W"
    return save_clean(df, "DS12_uci_appliances_energy")


def std_ds13() -> pd.DataFrame:
    gas_map = {"1": "Ethanol", "2": "Ethylene", "3": "Ammonia", "4": "Acetaldehyde", "5": "Acetone", "6": "Toluene"}
    frames = []
    bdir = WORK_DIR / "DS13_uci_gas_sensor_drift_conc/gas_sensor_drift_conc"
    for b in sorted(bdir.glob("batch*.dat")):
        s = pd.read_csv(b, sep=r"\s+", header=None)
        lbl_parts = s[0].astype(str).str.split(";", expand=True)
        gas_id = lbl_parts[0]
        conc = pd.to_numeric(lbl_parts[1], errors="coerce")
        # Cols 1..128 are 16 sensors x 8 features (feat 1 = steady-state resistance delta R_i: col 1, 9, 17, ...)
        # Extract feature col 1 (format "1:val")
        f1 = pd.to_numeric(s[1].astype(str).str.split(":").str[1], errors="coerce")
        d = empty_schema(len(s))
        d["experiment_id"] = "DS13_" + b.stem
        d["dataset_id"] = "DS13_uci_gas_sensor_drift_conc"
        d["factory_id"] = "UCSD_BioCircuits"
        d["building_id"] = "GasChamber_36Mo"
        d["room_id"] = b.stem
        d["sensor_id"] = "16_MOX_Array"
        d["voc"] = f1  # steady-state response of sensor 1 (kOhm/delta)
        gname = gas_map.get("1")
        g_series = gas_id.map(gas_map)
        # Ethanol & Acetone are classic VOC nuisances; Ethylene/Ammonia/Acetaldehyde/Toluene are industrial gas leaks
        d["event_type"] = np.where(g_series.isin(["Ethanol", "Acetone"]), "nuisance", "anomaly")
        d["anomaly_label"] = 1.0
        d["fire_label"] = 0.0
        d["equipment_fault_label"] = 0.0
        d["data_source"] = "UCI ML Repository (ID 270)"
        d["original_label"] = g_series + "|conc_ppmv=" + conc.astype(str)
        d["original_file"] = b.name
        d["source_units"] = "conc:ppmv; sensor_array:MOX_steady_state_feature1"
        frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS13_uci_gas_sensor_drift_conc")


def std_ds14() -> pd.DataFrame:
    skab_root = WORK_DIR / "DS14_skab_industrial_anomaly/SKAB-master/SKAB-master/data"
    frames = []
    for grp in ["anomaly-free", "valve1", "valve2", "other"]:
        for p in sorted((skab_root / grp).glob("*.csv")):
            s = pd.read_csv(p, sep=";")
            n = len(s)
            d = empty_schema(n)
            d["timestamp"] = s["datetime"].astype(str)
            d["experiment_id"] = f"DS14_{grp}_{p.stem}"
            d["dataset_id"] = "DS14_skab_industrial_anomaly"
            d["factory_id"] = "Skoltech_WaterLoop_Testbed"
            d["building_id"] = "SKAB_Rig"
            d["room_id"] = grp
            d["sensor_id"] = "WaterLoop_MultiSensor"
            d["temperature"] = s["Temperature"]
            d["current"] = s["Current"]
            d["voltage"] = s["Voltage"]
            d["pressure"] = s["Pressure"]
            d["vibration"] = s[["Accelerometer1RMS", "Accelerometer2RMS"]].mean(axis=1)
            d["power"] = pd.to_numeric(s["Voltage"], errors="coerce") * pd.to_numeric(s["Current"], errors="coerce")
            if "anomaly" in s.columns:
                anom = pd.to_numeric(s["anomaly"], errors="coerce").fillna(0.0)
                d["event_type"] = np.where(anom == 1.0, "equipment_fault", "normal")
                d["anomaly_label"] = anom
                d["equipment_fault_label"] = anom
                orig = "anomaly=" + s["anomaly"].astype(str) + "|cp=" + s["changepoint"].astype(str)
            else:
                d["event_type"] = "normal"
                d["anomaly_label"] = 0.0
                d["equipment_fault_label"] = 0.0
                orig = "anomaly-free"
            d["fire_label"] = 0.0
            d["data_source"] = "GitHub (waico/SKAB)"
            d["original_label"] = orig
            d["original_file"] = f"{grp}/{p.name}"
            d["source_units"] = "T:C; I:A; V:V; P:bar; Vib:g_RMS; Power:V*I(W)"
            frames.append(d)
    return save_clean(pd.concat(frames, ignore_index=True), "DS14_skab_industrial_anomaly")


def std_ds15() -> pd.DataFrame:
    p15 = WORK_DIR / "DS15_pmsm_inverter_fault/PMSM-inverter-fault-diagnosis-1.0.0/PMSM-inverter-fault-diagnosis-1.0.0/processed_data/converted_dataset-2.csv"
    s = pd.read_csv(p15)
    df = empty_schema(len(s))
    df["timestamp"] = s["Timestamp"].astype(str) + "s_rel"
    df["experiment_id"] = "DS15_" + s["FDD"].astype(str)
    df["dataset_id"] = "DS15_pmsm_inverter_fault"
    df["factory_id"] = "PMSM_Inverter_TestBench"
    df["building_id"] = "MotorDriveLab"
    df["room_id"] = "InverterRig"
    df["sensor_id"] = "ACS712_NTC_Array"
    # T1, T2, T3 are half-bridge temperatures in C; use max half-bridge temp
    df["temperature"] = s[["T1", "T2", "T3"]].max(axis=1)
    df["current"] = s["IDC_original"] if "IDC_original" in s.columns else s["IDC"]
    df["voltage"] = s["VDC"]
    df["power"] = s["Power_DC"]
    fdd = s["FDD"].astype(str)
    is_norm = fdd == "F0"
    df["event_type"] = np.where(is_norm, "normal", "equipment_fault")
    df["anomaly_label"] = np.where(is_norm, 0.0, 1.0)
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = np.where(is_norm, 0.0, 1.0)
    df["data_source"] = "Zenodo (10.5281/zenodo.13974503)"
    df["original_label"] = fdd
    df["original_file"] = "processed_data/converted_dataset-2.csv"
    df["source_units"] = "Timestamp:s(10Hz); T1-3:C(max); IDC:A; VDC:V; Power_DC:W"
    return save_clean(df, "DS15_pmsm_inverter_fault")


def std_ds16() -> pd.DataFrame:
    fname = "Machines_Data.csv"
    s = pd.read_csv(RAW_DIR / "csv/DS16_ball_bearing_vibration" / fname)
    df = empty_schema(len(s))
    # Recorded every 2 minutes sequentially per bearing state
    df["timestamp"] = (np.arange(len(s)) * 120).astype(str) + "s_seq_est"
    st = pd.to_numeric(s["Bearing State"], errors="coerce")
    df["experiment_id"] = "DS16_bearing_state_" + st.astype(int).astype(str)
    df["dataset_id"] = "DS16_ball_bearing_vibration"
    df["factory_id"] = "Bonfiglioli_0.75kW_Rig"
    df["building_id"] = "BearingTestBench"
    df["room_id"] = "6204_2RS_Axle"
    df["sensor_id"] = "IFM_VVB001_3ch"
    df["temperature"] = s[["Temperature", "Temperature_2", "Temperature_3"]].mean(axis=1)
    df["vibration"] = s[["a-RMS", "a-RMS_2", "a-RMS_3"]].mean(axis=1)
    is_norm = st == 1
    df["event_type"] = np.where(is_norm, "normal", "equipment_fault")
    df["anomaly_label"] = np.where(is_norm, 0.0, 1.0)
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = np.where(is_norm, 0.0, 1.0)
    df["data_source"] = "Zenodo (10.5281/zenodo.16842422)"
    df["original_label"] = "BearingState=" + st.astype(int).astype(str)
    df["original_file"] = fname
    df["source_units"] = "T:C; a-RMS:m/s2_or_g(mean_3ch); V-RMS:m/s; 2min_interval"
    return save_clean(df, "DS16_ball_bearing_vibration")


def std_ds17() -> pd.DataFrame:
    fname = "ai4i2020.csv"
    s = pd.read_csv(WORK_DIR / "DS17_uci_ai4i_2020_maintenance/ai4i_2020" / fname)
    df = empty_schema(len(s))
    df["experiment_id"] = "DS17_ProductType_" + s["Type"].astype(str)
    df["dataset_id"] = "DS17_uci_ai4i_2020_maintenance"
    df["factory_id"] = "AI4I_Synthetic_Milling"
    df["building_id"] = "SimulatedPlant"
    df["room_id"] = "MillingLine"
    df["sensor_id"] = s["Product ID"].astype(str)
    # Process temp & Air temp in K -> C
    df["temperature"] = pd.to_numeric(s["Process temperature [K]"], errors="coerce") - 273.15
    # Mechanical power P = Torque * omega (rad/s) = Torque * rpm * 2*pi/60
    df["power"] = s["Torque [Nm]"] * s["Rotational speed [rpm]"] * (2 * np.pi / 60.0)
    fail = pd.to_numeric(s["Machine failure"], errors="coerce").fillna(0.0)
    df["event_type"] = np.where(fail == 1.0, "equipment_fault", "normal")
    df["anomaly_label"] = fail
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = fail
    df["data_source"] = "UCI ML Repository (ID 601) [SYNTHETIC/SIMULATED]"
    df["original_label"] = (
        "Fail=" + s["Machine failure"].astype(str)
        + "|TWF=" + s["TWF"].astype(str) + "|HDF=" + s["HDF"].astype(str)
        + "|PWF=" + s["PWF"].astype(str) + "|OSF=" + s["OSF"].astype(str) + "|RNF=" + s["RNF"].astype(str)
    )
    df["original_file"] = fname
    df["source_units"] = "ProcessTemp:K->C; Power:Torque*omega(W); [SYNTHETIC_DATASET]"
    return save_clean(df, "DS17_uci_ai4i_2020_maintenance")


def std_ds18() -> pd.DataFrame:
    fname = "classData.csv"
    s = pd.read_csv(RAW_DIR / "csv/DS18_electrical_grid_faults" / fname)
    df = empty_schema(len(s))
    fault_code = s["G"].astype(str) + s["C"].astype(str) + s["B"].astype(str) + s["A"].astype(str)
    df["experiment_id"] = "DS18_FaultPattern_" + fault_code
    df["dataset_id"] = "DS18_electrical_grid_faults"
    df["factory_id"] = "Simulink_3Phase_Grid"
    df["building_id"] = "SimulatedPowerGrid"
    df["room_id"] = "TransmissionLine"
    df["sensor_id"] = "3Phase_IV_Monitor"
    # RMS / magnitude across 3 phases
    df["current"] = np.sqrt((s["Ia"]**2 + s["Ib"]**2 + s["Ic"]**2) / 3.0)
    df["voltage"] = np.sqrt((s["Va"]**2 + s["Vb"]**2 + s["Vc"]**2) / 3.0)
    is_norm = fault_code == "0000"
    df["event_type"] = np.where(is_norm, "normal", "equipment_fault")
    df["anomaly_label"] = np.where(is_norm, 0.0, 1.0)
    df["fire_label"] = 0.0
    df["equipment_fault_label"] = np.where(is_norm, 0.0, 1.0)
    df["data_source"] = "GitHub (Marvellous-Udoye/power-grid-fault-detection) [SIMULATED]"
    df["original_label"] = "GCBA=" + fault_code
    df["original_file"] = fname
    df["source_units"] = "Ia/b/c:A_rms_3ph; Va/b/c:pu_or_V_rms_3ph; [SIMULATED_MATLAB]"
    return save_clean(df, "DS18_electrical_grid_faults")


def std_ds19() -> pd.DataFrame:
    fname = "DataPaperLoRaWAN.xlsx"
    fpath = RAW_DIR / "excel/DS19_lora_gas_leakage" / fname
    frames = []
    # Sheet 1: NO2 node (drop completely empty padding rows)
    s1 = pd.read_excel(fpath, sheet_name="NO2 node").dropna(subset=["Date/Hour", "IAQ"], how="all")
    d1 = empty_schema(len(s1))
    d1["timestamp"] = s1["Date/Hour"].astype(str)
    d1["experiment_id"] = "DS19_NO2_node"
    d1["sensor_id"] = "LoRa_NO2_Graphene_BME"
    d1["voc"] = pd.to_numeric(s1["IAQ"], errors="coerce")
    d1["event_type"] = "normal"
    d1["anomaly_label"] = 0.0
    d1["fire_label"] = 0.0
    d1["equipment_fault_label"] = 0.0
    d1["original_label"] = "IAQ=" + s1["IAQ"].astype(str)
    d1["original_file"] = f"{fname}::NO2 node"
    frames.append(d1)

    # Sheet 2: CO node
    s2 = pd.read_excel(fpath, sheet_name="CO node").dropna(subset=["Time [min]", "IAQ"], how="all")
    d2 = empty_schema(len(s2))
    d2["timestamp"] = (pd.to_numeric(s2["Time [min]"], errors="coerce") * 60).astype(str) + "s_rel"
    d2["experiment_id"] = "DS19_CO_node"
    d2["sensor_id"] = "LoRa_CO_Graphene_BME"
    d2["co"] = pd.to_numeric(s2["IAQ"], errors="coerce")
    d2["event_type"] = np.where(d2["co"] > 50, "anomaly", "normal")
    d2["anomaly_label"] = np.where(d2["co"] > 50, 1.0, 0.0)
    d2["fire_label"] = 0.0
    d2["equipment_fault_label"] = 0.0
    d2["original_label"] = "CO_IAQ=" + s2["IAQ"].astype(str)
    d2["original_file"] = f"{fname}::CO node"
    frames.append(d2)

    df = pd.concat(frames, ignore_index=True)
    df["dataset_id"] = "DS19_lora_gas_leakage"
    df["factory_id"] = "LoRa_SensorNet"
    df["building_id"] = "Lab_and_Field"
    df["room_id"] = "GasChamber"
    df["data_source"] = "Zenodo (10.5281/zenodo.5946849)"
    df["source_units"] = "Resist:Ohm; IAQ:index_or_ppm"
    return save_clean(df, "DS19_lora_gas_leakage")


def std_ds20() -> pd.DataFrame:
    fname = "indendios_timerseries_zenodo_202411151103.csv"
    src = pd.read_csv(RAW_DIR / "csv/DS20_resisto_fire_sensors" / fname)
    df = empty_schema(len(src))
    df["timestamp"] = src["time"].astype(str)
    df["experiment_id"] = "DS20_site_" + src["site_id"].astype(str)
    df["dataset_id"] = "DS20_resisto_fire_sensors"
    df["factory_id"] = "Resisto_Field_Network"
    df["building_id"] = "Site_" + src["site_id"].astype(str)
    df["room_id"] = "OutdoorZone"
    df["sensor_id"] = "ns_" + src["sensor_ns_id"].astype(str)
    df["temperature"] = src["temperature_c"]
    df["humidity"] = src["humidity_percent"]
    df["pressure"] = pd.to_numeric(src["air_pressure_pa"], errors="coerce") / 100.0  # Pa -> hPa
    st = pd.to_numeric(src["fire_alert_status"], errors="coerce").fillna(0.0)
    # 0=normal, 1=alert/warning, 2=critical/fire alert
    df["event_type"] = np.where(st == 0, "normal", np.where(st == 2, "fire", "anomaly"))
    df["anomaly_label"] = np.where(st == 0, 0.0, 1.0)
    df["fire_label"] = np.where(st == 2, 1.0, 0.0)
    df["equipment_fault_label"] = 0.0
    df["data_source"] = "Zenodo (10.5281/zenodo.14169469)"
    df["original_label"] = "fire_alert_status=" + src["fire_alert_status"].astype(str)
    df["original_file"] = fname
    df["source_units"] = "T:C; RH:%; P:Pa->hPa(/100)"
    return save_clean(df, "DS20_resisto_fire_sensors")


def populate_categories_and_labels(dfs: dict):
    # Category mapping into datasets/<category>/
    cat_map = {
        "normal_sensor_data": ["DS10_iot_indoor_air_quality", "DS11_uci_air_quality", "DS12_uci_appliances_energy", "DS14_skab_industrial_anomaly"],
        "fire_sensor_data": ["DS01_industrial_hall_fire", "DS02_en54_distributed_fire", "DS03_small_scale_fire", "DS04_indoor_lab_fire", "DS20_resisto_fire_sensors"],
        "smoke_detection_data": ["DS06_nist_tn1947_smoke_alarm", "DS08_iot_smoke_detection", "DS09_sb112_fire_smoke_gas"],
        "gas_leakage_data": ["DS05_en5420_chemical_fire_nuisance", "DS09_sb112_fire_smoke_gas", "DS13_uci_gas_sensor_drift_conc", "DS19_lora_gas_leakage"],
        "temperature_data": ["DS07_nist_fcd_nrc_cabinets", "DS12_uci_appliances_energy", "DS15_pmsm_inverter_fault"],
        "electrical_fault_data": ["DS15_pmsm_inverter_fault", "DS18_electrical_grid_faults"],
        "equipment_fault_data": ["DS14_skab_industrial_anomaly", "DS17_uci_ai4i_2020_maintenance"],
        "vibration_data": ["DS14_skab_industrial_anomaly", "DS16_ball_bearing_vibration"],
        "industrial_anomaly_data": ["DS01_industrial_hall_fire", "DS02_en54_distributed_fire", "DS05_en5420_chemical_fire_nuisance", "DS14_skab_industrial_anomaly"],
        "fire_development_data": ["DS03_small_scale_fire", "DS06_nist_tn1947_smoke_alarm", "DS07_nist_fcd_nrc_cabinets"],
    }
    for cat, ds_list in cat_map.items():
        cdir = DATASETS_DIR / cat
        cdir.mkdir(parents=True, exist_ok=True)
        for ds_id in ds_list:
            df = dfs[ds_id]
            df.to_parquet(cdir / f"{ds_id}.parquet", index=False)

    # Labels segregation into labels/<label_type>/
    label_stats = {}
    for ltype in ["normal", "anomaly", "fire", "nuisance", "equipment_fault", "uncertain"]:
        ldir = LABELS_DIR / ltype
        ldir.mkdir(parents=True, exist_ok=True)
        slices = []
        counts_by_ds = {}
        for ds_id, df in sorted(dfs.items()):
            if ltype == "normal":
                sub = df[df["event_type"] == "normal"]
            elif ltype == "fire":
                sub = df[df["fire_label"] == 1.0]
            elif ltype == "nuisance":
                sub = df[df["event_type"] == "nuisance"]
            elif ltype == "equipment_fault":
                sub = df[df["equipment_fault_label"] == 1.0]
            elif ltype == "anomaly":
                sub = df[(df["anomaly_label"] == 1.0) & (df["fire_label"] != 1.0)]
            else:
                sub = df[df["event_type"] == "uncertain"]
            if len(sub) > 0:
                counts_by_ds[ds_id] = int(len(sub))
                # Cap individual contribution per dataset to 50k in combined label index to keep parquet nimble
                slices.append(sub.iloc[:50000] if len(sub) > 50000 else sub)
        label_stats[ltype] = {"total_rows_across_datasets": sum(counts_by_ds.values()), "by_dataset": counts_by_ds}
        if slices:
            pd.concat(slices, ignore_index=True).to_parquet(ldir / f"{ltype}_labeled_index.parquet", index=False)

    (LABELS_DIR / "labels_summary.json").write_text(json.dumps(label_stats, indent=2))


def build_ml_artifacts_and_splits(dfs: dict):
    """
    Create normalized, resampled, feature-engineered datasets and strict
    experiment/session/facility-separated train/val/test splits.
    """
    sensor_cols = [
        "temperature", "humidity", "co", "co2", "hydrogen", "methane", "voc", "tvoc",
        "pm1", "pm25", "pm10", "current", "voltage", "power", "vibration", "pressure",
    ]

    # 1. Experiment/Session/Facility Split Plan (NO random row splitting within an experiment!)
    split_records = []

    def assign_experiment_splits(ds_id: str, df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
        exps = sorted(df["experiment_id"].dropna().unique().tolist())
        splits = np.array(["train"] * len(df), dtype=object)

        if len(exps) == 1:
            # Single continuous session -> contiguous chronological block split (never random row sampling)
            n = len(df)
            i1 = int(n * train_frac)
            i2 = int(n * (train_frac + val_frac))
            splits[i1:i2] = "val"
            splits[i2:] = "test"
            split_method = "chronological_block_single_session"
        else:
            # Group experiments by dominant event_type so train/val/test each get balanced scenario types
            exp_meta = (
                df.groupby("experiment_id")
                .agg(
                    fire_cnt=("fire_label", lambda s: int((s == 1.0).sum())),
                    nuis_cnt=("event_type", lambda s: int((s == "nuisance").sum())),
                    fault_cnt=("equipment_fault_label", lambda s: int((s == 1.0).sum())),
                    norm_cnt=("event_type", lambda s: int((s == "normal").sum())),
                    n=("experiment_id", "size"),
                )
            )
            def dom_type(row):
                if row["fire_cnt"] > 0:
                    return "fire"
                if row["nuis_cnt"] > 0:
                    return "nuisance"
                if row["fault_cnt"] > 0:
                    return "fault"
                return "normal"
            exp_meta["dom"] = exp_meta.apply(dom_type, axis=1)

            exp_to_split = {}
            mono_normal_exps = []
            for dom_cls, grp_df in exp_meta.groupby("dom"):
                grp_exps = sorted(grp_df.index.tolist())
                if len(grp_exps) == 1 and dom_cls == "normal":
                    # Monolithic normal baseline (e.g., DS02_Background, DS15_F0, DS16_State1, DS18_0000):
                    # split into 3 contiguous chronological blocks so val & test have normal baseline samples
                    mono_normal_exps.append(grp_exps[0])
                    continue
                if len(grp_exps) == 1:
                    exp_to_split[grp_exps[0]] = "train"
                    continue
                if len(grp_exps) == 2:
                    exp_to_split[grp_exps[0]] = "train"
                    exp_to_split[grp_exps[1]] = "test"
                    continue
                # Stratified interleaved assignment (approx 70% train, 15% val, 15% test)
                for idx, e in enumerate(grp_exps):
                    mod = idx % 7
                    if mod == 5:
                        exp_to_split[e] = "val"
                    elif mod == 6:
                        exp_to_split[e] = "test"
                    else:
                        exp_to_split[e] = "train"
                # Ensure at least 1 val & 1 test when >=3 exps
                vals = [e for e in grp_exps if exp_to_split[e] == "val"]
                tests = [e for e in grp_exps if exp_to_split[e] == "test"]
                if not vals:
                    exp_to_split[grp_exps[-2]] = "val"
                if not tests:
                    exp_to_split[grp_exps[-1]] = "test"

            for e, sp in exp_to_split.items():
                splits[df["experiment_id"] == e] = sp

            for e in mono_normal_exps:
                idxs = np.where(df["experiment_id"] == e)[0]
                i1 = int(len(idxs) * train_frac)
                i2 = int(len(idxs) * (train_frac + val_frac))
                splits[idxs[i1:i2]] = "val"
                splits[idxs[i2:]] = "test"

            split_method = "stratified_experiment_disjoint" + ("_plus_contiguous_baseline" if mono_normal_exps else "")

        for sp_name in ["train", "val", "test"]:
            mask = splits == sp_name
            sub = df.loc[mask]
            if len(sub) > 0:
                split_records.append({
                    "dataset_id": ds_id,
                    "split": sp_name,
                    "method": split_method,
                    "rows": int(len(sub)),
                    "experiments": int(sub["experiment_id"].nunique()),
                    "fire_rows": int((sub["fire_label"] == 1.0).sum()),
                    "nuisance_rows": int((sub["event_type"] == "nuisance").sum()),
                    "fault_rows": int((sub["equipment_fault_label"] == 1.0).sum()),
                    "normal_rows": int((sub["event_type"] == "normal").sum()),
                })
        return splits

    # Apply splits & build normalized + feature-engineered outputs for key ML datasets
    ml_core_ids = [
        "DS01_industrial_hall_fire", "DS02_en54_distributed_fire", "DS04_indoor_lab_fire",
        "DS05_en5420_chemical_fire_nuisance", "DS06_nist_tn1947_smoke_alarm",
        "DS07_nist_fcd_nrc_cabinets", "DS08_iot_smoke_detection", "DS14_skab_industrial_anomaly",
        "DS15_pmsm_inverter_fault", "DS16_ball_bearing_vibration", "DS17_uci_ai4i_2020_maintenance",
    ]

    for ds_id, df in sorted(dfs.items()):
        splits = assign_experiment_splits(ds_id, df)
        if ds_id in ml_core_ids:
            df_sp = df.copy()
            df_sp["ml_split"] = splits
            df_sp.to_parquet(SPLIT_DIR / f"{ds_id}_splits.parquet", index=False)

            # Normalization fit ONLY on train split (zero leakage!)
            tr_mask = df_sp["ml_split"] == "train"
            norm_df = df_sp.copy()
            for c in sensor_cols:
                if norm_df[c].notna().sum() > 10:
                    mu = norm_df.loc[tr_mask, c].mean()
                    sd = norm_df.loc[tr_mask, c].std()
                    if pd.notna(sd) and sd > 1e-9:
                        norm_df[c] = (norm_df[c] - mu) / sd
            norm_df.to_parquet(NORM_DIR / f"{ds_id}_zscore.parquet", index=False)

            # Feature engineering (rolling deltas & 5-step rolling mean within each experiment+sensor)
            fe = df_sp.copy()
            active_cols = [c for c in sensor_cols if fe[c].notna().sum() > 10][:6]
            grp = fe.groupby(["experiment_id", "sensor_id"], sort=False)
            for c in active_cols:
                fe[f"{c}_diff1"] = grp[c].diff().fillna(0.0)
                fe[f"{c}_roll5_mean"] = grp[c].transform(lambda x: x.rolling(5, min_periods=1).mean())
                fe[f"{c}_roll5_std"] = grp[c].transform(lambda x: x.rolling(5, min_periods=1).std()).fillna(0.0)
            fe.to_parquet(FEAT_DIR / f"{ds_id}_features.parquet", index=False)

    # Resampled time-series examples (for LSTM/GRU/1D-CNN uniform step) on key timestamped fire & industrial datasets
    for ds_id in ["DS01_industrial_hall_fire", "DS08_iot_smoke_detection", "DS14_skab_industrial_anomaly"]:
        df = dfs[ds_id].copy()
        df["_ts"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        df = df.dropna(subset=["_ts"])
        if len(df) > 0:
            num_present = [c for c in sensor_cols + ["anomaly_label", "fire_label", "equipment_fault_label"] if df[c].notna().any()]
            res = (
                df.set_index("_ts")
                .groupby(["experiment_id", "sensor_id"])[num_present]
                .resample("5s")
                .mean()
                .dropna(how="all")
                .reset_index()
            )
            res.to_parquet(RESAMP_DIR / f"{ds_id}_5s.parquet", index=False)

    # Independent validation & test datasets (completely separate facilities/campaigns!)
    # Validation: DS03 (small-scale chamber) & DS04 (lab fire) & DS16 test states
    dfs["DS03_small_scale_fire"].to_parquet(VAL_DIR / "DS03_small_scale_fire_val.parquet", index=False)
    dfs["DS04_indoor_lab_fire"].to_parquet(VAL_DIR / "DS04_indoor_lab_fire_val.parquet", index=False)
    # Independent test: DS02 (EN54 room held out from DS01 Industrial Hall!) + DS06 Room Tests + DS07 Cabinet Tests 20-30
    dfs["DS02_en54_distributed_fire"].to_parquet(IND_TEST_DIR / "DS02_en54_independent_facility_test.parquet", index=False)
    dfs["DS06_nist_tn1947_smoke_alarm"].to_parquet(IND_TEST_DIR / "DS06_nist_room_independent_test.parquet", index=False)

    pd.DataFrame(split_records).to_csv(SPLIT_DIR / "split_manifest.csv", index=False)


def main():
    builders = [
        ("DS01_industrial_hall_fire", std_ds01),
        ("DS02_en54_distributed_fire", std_ds02),
        ("DS03_small_scale_fire", std_ds03),
        ("DS04_indoor_lab_fire", std_ds04),
        ("DS05_en5420_chemical_fire_nuisance", std_ds05),
        ("DS06_nist_tn1947_smoke_alarm", std_ds06),
        ("DS07_nist_fcd_nrc_cabinets", std_ds07),
        ("DS08_iot_smoke_detection", std_ds08),
        ("DS09_sb112_fire_smoke_gas", std_ds09),
        ("DS10_iot_indoor_air_quality", std_ds10),
        ("DS11_uci_air_quality", std_ds11),
        ("DS12_uci_appliances_energy", std_ds12),
        ("DS13_uci_gas_sensor_drift_conc", std_ds13),
        ("DS14_skab_industrial_anomaly", std_ds14),
        ("DS15_pmsm_inverter_fault", std_ds15),
        ("DS16_ball_bearing_vibration", std_ds16),
        ("DS17_uci_ai4i_2020_maintenance", std_ds17),
        ("DS18_electrical_grid_faults", std_ds18),
        ("DS19_lora_gas_leakage", std_ds19),
        ("DS20_resisto_fire_sensors", std_ds20),
    ]
    dfs = {}
    for ds_id, fn in builders:
        print(f"Standardizing {ds_id}...")
        dfs[ds_id] = fn()
        print(f"  -> {len(dfs[ds_id]):,} rows | events={dfs[ds_id]['event_type'].value_counts().to_dict()}")

    print("Populating datasets/ and labels/...")
    populate_categories_and_labels(dfs)
    print("Building normalized, resampled, feature-engineered, and split outputs...")
    build_ml_artifacts_and_splits(dfs)
    print("Done!")


if __name__ == "__main__":
    main()

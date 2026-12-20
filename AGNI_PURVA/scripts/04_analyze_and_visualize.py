#!/usr/bin/env python3
"""
Compute detailed quality metrics, timestamp consistency, class distributions,
and generate visualisations inside analysis/ and visualisations/.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
CLEAN_DIR = BASE_DIR / "processed" / "cleaned"
ANALYSIS_DIR = BASE_DIR / "analysis"
VIS_DIR = BASE_DIR / "visualisations"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {
    "normal": "#2ca02c",
    "fire": "#d62728",
    "nuisance": "#ff7f0e",
    "equipment_fault": "#9467bd",
    "anomaly": "#1f77b4",
    "uncertain": "#7f7f7f",
}

SENSOR_COLS = [
    "temperature", "humidity", "co", "co2", "hydrogen", "methane", "voc", "tvoc",
    "pm1", "pm25", "pm10", "current", "voltage", "power", "vibration", "pressure",
]


def load_clean(ds_id: str) -> pd.DataFrame:
    return pd.read_parquet(CLEAN_DIR / f"{ds_id}.parquet")


def check_timestamps(df: pd.DataFrame) -> dict:
    ts_raw = df["timestamp"].dropna()
    if len(ts_raw) == 0:
        return {"has_timestamps": False, "timestamp_type": "none", "monotonic_note": "No timestamp column in source"}
    sample = str(ts_raw.iloc[0])
    if sample.endswith("s_rel") or sample.endswith("s_seq_est"):
        vals = pd.to_numeric(ts_raw.str.replace("s_rel", "", regex=False).str.replace("s_seq_est", "", regex=False), errors="coerce")
        diffs = vals.diff().dropna()
        pos_diffs = diffs[diffs > 0]
        return {
            "has_timestamps": True,
            "timestamp_type": "relative_seconds",
            "min": float(vals.min()),
            "max": float(vals.max()),
            "median_step_s": float(pos_diffs.median()) if len(pos_diffs) else None,
            "negative_jumps": int((diffs < 0).sum()),
        }
    dt = pd.to_datetime(ts_raw, errors="coerce", utc=True)
    valid = dt.dropna()
    if len(valid) == 0:
        return {"has_timestamps": True, "timestamp_type": "time_of_day_or_mixed", "parseable_pct": 0.0}
    diffs = valid.diff().dt.total_seconds().dropna()
    pos_diffs = diffs[diffs > 0]
    return {
        "has_timestamps": True,
        "timestamp_type": "datetime",
        "parseable_pct": round(100.0 * len(valid) / len(ts_raw), 2),
        "min": str(valid.min()),
        "max": str(valid.max()),
        "median_step_s": float(pos_diffs.median()) if len(pos_diffs) else None,
        "negative_jumps": int((diffs < 0).sum()),
    }


def compute_quality_metrics() -> dict:
    metrics = {}
    rows_csv = []
    for p in sorted(CLEAN_DIR.glob("*.parquet")):
        ds_id = p.stem
        df = pd.read_parquet(p)
        n = len(df)
        sensor_cov = {c: round(100.0 * float(df[c].notna().mean()), 2) for c in SENSOR_COLS}
        active_sensors = [c for c, pct in sensor_cov.items() if pct > 0]
        # Missingness among active sensor columns (plus timestamp)
        check_cols = active_sensors + (["timestamp"] if df["timestamp"].notna().any() else [])
        active_missing_pct = round(100.0 * float(df[check_cols].isna().mean().mean()), 4) if check_cols else 0.0
        dups = int(df.duplicated(subset=[c for c in ["timestamp", "experiment_id", "sensor_id"] + active_sensors]).sum())
        evt_counts = df["event_type"].value_counts().to_dict()
        ts_info = check_timestamps(df)
        ranges = {}
        for c in active_sensors:
            s = df[c].dropna()
            if len(s) > 0:
                ranges[c] = {"min": round(float(s.min()), 4), "median": round(float(s.median()), 4), "max": round(float(s.max()), 4)}
        metrics[ds_id] = {
            "rows": int(n),
            "experiments": int(df["experiment_id"].nunique()),
            "sensors": int(df["sensor_id"].nunique()),
            "active_sensor_columns": active_sensors,
            "active_sensor_coverage_pct": {c: sensor_cov[c] for c in active_sensors},
            "active_columns_missing_pct": active_missing_pct,
            "duplicate_sensor_records": dups,
            "event_type_counts": {str(k): int(v) for k, v in evt_counts.items()},
            "has_ignition_timestamp": bool(df["ignition_timestamp"].notna().any()),
            "has_alarm_timestamp": bool(df["alarm_timestamp"].notna().any()),
            "timestamp_check": ts_info,
            "sensor_ranges": ranges,
        }
        rows_csv.append({
            "dataset_id": ds_id,
            "rows": int(n),
            "experiments": int(df["experiment_id"].nunique()),
            "active_sensors": ", ".join(active_sensors),
            "active_missing_pct": active_missing_pct,
            "duplicate_records": dups,
            "normal_rows": evt_counts.get("normal", 0),
            "fire_rows": evt_counts.get("fire", 0),
            "nuisance_rows": evt_counts.get("nuisance", 0),
            "equipment_fault_rows": evt_counts.get("equipment_fault", 0),
            "anomaly_rows": evt_counts.get("anomaly", 0),
        })
    (ANALYSIS_DIR / "data_quality_metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(rows_csv).to_csv(ANALYSIS_DIR / "data_quality_summary.csv", index=False)
    return metrics


def make_plots(metrics: dict):
    # 1. DS01 Industrial Hall: Fire vs Nuisance vs Normal
    df1 = load_clean("DS01_industrial_hall_fire")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    sub1 = df1[df1["sensor_id"] == "sensornode0006"].copy()
    sub1["ts"] = pd.to_datetime(sub1["timestamp"], utc=True)
    sub1 = sub1.sort_values("ts")
    for ax, col, title in [
        (axes[0, 0], "temperature", "Temperature (C)"),
        (axes[0, 1], "co", "CO (ppm)"),
        (axes[1, 0], "pm25", "PM2.5"),
        (axes[1, 1], "voc", "VOC (Raw)"),
    ]:
        for evt in ["normal", "nuisance", "fire"]:
            m = sub1["event_type"] == evt
            ax.scatter(sub1.loc[m, "ts"], sub1.loc[m, col], s=4, alpha=0.6, label=evt, color=PALETTE[evt])
        ax.set_title(f"DS01 Node0006: {title}")
        ax.legend(markerscale=3, fontsize=8)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("DS01 Industrial Hall: Fire vs Nuisance vs Normal Over Time", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "01_ds01_industrial_hall_fire_vs_nuisance.png", dpi=150)
    plt.close(fig)

    # 2. DS02 EN54 Distributed: Normal vs Fire vs Nuisance comparison + time series
    df2 = load_clean("DS02_en54_distributed_fire")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    samp2 = df2.sample(min(30000, len(df2)), random_state=42)
    for ax, col, title in [
        (axes[0, 0], "temperature", "Temperature (C)"),
        (axes[0, 1], "co", "CO (ppm)"),
        (axes[1, 0], "hydrogen", "Hydrogen H2 (ppm)"),
        (axes[1, 1], "pm25", "PM2.5"),
    ]:
        sns.boxplot(data=samp2, x="event_type", y=col, hue="event_type", palette=PALETTE, legend=False, ax=ax, showfliers=False)
        ax.set_title(f"DS02 EN54 Distribution by Class: {title}")
    fig.suptitle("DS02 EN54 Distributed Multi-Sensor: Normal vs Fire vs Nuisance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "02_ds02_en54_fire_vs_nuisance_dist.png", dpi=150)
    plt.close(fig)

    # 3. DS03 Small-Scale Chamber
    df3 = load_clean("DS03_small_scale_fire")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    df3["scen"] = df3["original_label"].str.extract(r"scenario=([^|]+)")
    for ax, col, title in [(axes[0], "temperature", "Temperature (C)"), (axes[1], "co", "CO (ppm)"), (axes[2], "co2", "CO2 (ppm)")]:
        sns.boxplot(data=df3, x="scen", y=col, ax=ax, showfliers=False)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40)
    fig.suptitle("DS03 Small-Scale Chamber: Sensor Response Across Materials & Gases", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "03_ds03_small_scale_materials.png", dpi=150)
    plt.close(fig)

    # 4. DS04 Indoor Lab Fire (Pre-alarm vs Alarm)
    df4 = load_clean("DS04_indoor_lab_fire")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, exp_name, title in [
        (axes[0, 0], "DS04_electrical_1", "Electrical Fire 1"),
        (axes[0, 1], "DS04_electrical_4", "Electrical Fire 4"),
        (axes[1, 0], "DS04_carton_1", "Carton Fire 1"),
        (axes[1, 1], "DS04_clothing_1", "Clothing Fire 1"),
    ]:
        sub = df4[df4["experiment_id"] == exp_name].reset_index(drop=True)
        ax2 = ax.twinx()
        ax.plot(sub.index, sub["tvoc"], color="#ff7f0e", label="TVOC (ppb)")
        ax2.plot(sub.index, sub["temperature"], color="#d62728", alpha=0.8, label="Temp (C)")
        alarm_idx = sub.index[sub["original_label"].str.contains("Detector=ON")]
        if len(alarm_idx) > 0:
            ax.axvline(alarm_idx[0], color="black", linestyle="--", label=f"Alarm @ step {alarm_idx[0]}")
        ax.set_title(title)
        ax.set_xlabel("Sample Step")
        ax.set_ylabel("TVOC (ppb)", color="#ff7f0e")
        ax2.set_ylabel("Temp (C)", color="#d62728")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("DS04 Indoor Lab Fire: Pre-Alarm Gas/Thermal Progression to Alarm Trigger", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "04_ds04_lab_fire_progression.png", dpi=150)
    plt.close(fig)

    # 5. DS05 EN-5420 Chemical Sensors Fire vs Nuisance
    df5 = load_clean("DS05_en5420_chemical_fire_nuisance")
    samp5 = df5.sample(min(40000, len(df5)), random_state=42)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col, title in [(axes[0], "co", "CO Sensor Signal"), (axes[1], "co2", "CO2 Sensor Signal"), (axes[2], "voc", "PID (VOC) Signal")]:
        sns.boxplot(data=samp5, x="event_type", y=col, hue="event_type", palette=PALETTE, legend=False, ax=ax, showfliers=False)
        ax.set_title(title)
    fig.suptitle("DS05 EN-5420 Chemical Sensors: Smoldering Fires vs Nuisances", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "05_ds05_en5420_fire_vs_nuisance.png", dpi=150)
    plt.close(fig)

    # 6. DS06 NIST TN 1947 Room Fire vs Nuisance
    df6 = load_clean("DS06_nist_tn1947_smoke_alarm")
    df6["t_sec"] = pd.to_numeric(df6["timestamp"].str.replace("s_rel", "", regex=False), errors="coerce")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, exp_id, title in [
        (axes[0, 0], "DS06_room_FFoamG1T1", "Flaming Foam Fire (FFoamG1T1)"),
        (axes[0, 1], "DS06_room_SFoamG1T1", "Smoldering Foam Fire (SFoamG1T1)"),
        (axes[1, 0], "DS06_room_BHBG1T1", "Nuisance: Broiling Hamburger (BHBG1T1)"),
        (axes[1, 1], "DS06_room_ToastG1T1", "Nuisance: Toasting Bread (ToastG1T1)"),
    ]:
        sub = df6[df6["experiment_id"] == exp_id].sort_values("t_sec")
        ax2 = ax.twinx()
        ax.plot(sub["t_sec"], sub["co"], color="#1f77b4", label="CO (ppm)")
        ax2.plot(sub["t_sec"], sub["temperature"], color="#d62728", label="Temp (C)")
        ax.axvline(0, color="black", linestyle="--", label="t=0 Start/Ignition")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("CO (ppm)", color="#1f77b4")
        ax2.set_ylabel("Temp (C)", color="#d62728")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("DS06 NIST TN 1947 Room Tests: Pre-Ignition (-60s..0s) & Fire vs Nuisance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "06_ds06_nist_room_fire_vs_nuisance.png", dpi=150)
    plt.close(fig)

    # 7. DS07 NIST FCD NRC Electrical Cabinet Fires (HRR + Gases)
    df7 = load_clean("DS07_nist_fcd_nrc_cabinets")
    df7["t_sec"] = pd.to_numeric(df7["timestamp"].str.replace("s_rel", "", regex=False), errors="coerce")
    exps7 = sorted(df7["experiment_id"].unique())[:4]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for e in exps7:
        sub = df7[df7["experiment_id"] == e].sort_values("t_sec")
        axes[0].plot(sub["t_sec"], sub["power"] / 1000.0, label=e.replace("DS07_", ""))
        axes[1].plot(sub["t_sec"], sub["co"], label=e.replace("DS07_", ""))
    for ax, yl, t in [(axes[0], "Heat Release Rate (kW)", "Thermal HRR Over Time"), (axes[1], "CO (ppm)", "CO Yield Over Time")]:
        ax.axvline(0, color="black", linestyle="--", label="Ignition (t=0)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.legend(fontsize=8)
    fig.suptitle("DS07 NIST FCD NRC Electrical Cabinet Fire Development (Pre-Ignition t<0 to Burnout)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "07_ds07_nist_electrical_cabinet_hrr.png", dpi=150)
    plt.close(fig)

    # 8. DS08 IoT Smoke Detection (Time-series + Data Leakage Warning)
    df8 = load_clean("DS08_iot_smoke_detection")
    df8["ts"] = pd.to_datetime(df8["timestamp"], utc=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col, title in [
        (axes[0, 0], "temperature", "Temperature (C)"),
        (axes[0, 1], "humidity", "Humidity (%)"),
        (axes[1, 0], "tvoc", "TVOC (ppb)"),
        (axes[1, 1], "pm25", "PM2.5 (ug/m3)"),
    ]:
        samp = df8.iloc[::5]
        for evt in ["normal", "fire"]:
            m = samp["event_type"] == evt
            ax.scatter(samp.loc[m, "ts"], samp.loc[m, col], s=3, alpha=0.5, label=evt, color=PALETTE[evt])
        ax.set_title(title)
        ax.legend(markerscale=3, fontsize=8)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("DS08 IoT Smoke Detection: Sensor Readings & Discontinuous Session Jumps", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "08_ds08_iot_smoke_timeseries.png", dpi=150)
    plt.close(fig)

    # 9. DS09 SB112 Gas Leakage & Smoke/Flame Events
    df9 = load_clean("DS09_sb112_fire_smoke_gas")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, sid, col, title in [
        (axes[0, 0], "cng_sensor", "methane", "CNG / Methane (ppm)"),
        (axes[0, 1], "co_sensor", "co", "CO (ppm)"),
        (axes[1, 0], "lpg_sensor", "voc", "LPG (ppm, log scale)"),
        (axes[1, 1], "smoke_sensor", "voc", "Smoke Sensor (ppm)"),
    ]:
        sub = df9[df9["sensor_id"] == sid].reset_index(drop=True)
        ax.plot(sub.index, sub[col], linewidth=0.8, color="#1f77b4")
        if sid == "lpg_sensor":
            ax.set_yscale("log")
        ax.set_title(f"DS09 {title}")
        ax.set_xlabel("Chronological Sample Index (Mar 8-11, 2022)")
    fig.suptitle("DS09 SB112 Smart Building: Baseline Days 1-3 vs Day-4 Gas/Smoke Triggers", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "09_ds09_sb112_gas_leakage.png", dpi=150)
    plt.close(fig)

    # 10. Normal Baselines: DS10 IAQ, DS11 UCI Air Quality, DS12 Appliances Energy
    df10 = load_clean("DS10_iot_indoor_air_quality")
    df11 = load_clean("DS11_uci_air_quality")
    df12 = load_clean("DS12_uci_appliances_energy")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(df10["temperature"], label="Temp (C)", color="#d62728")
    axes[0].plot(df10["humidity"], label="RH (%)", color="#1f77b4")
    axes[0].set_title("DS10 IoT IAQ Normal Baseline")
    axes[0].legend(fontsize=8)
    axes[1].plot(df11["co"], color="#2ca02c", linewidth=0.6)
    axes[1].set_title("DS11 UCI Air Quality CO (ppm, -200 cleaned)")
    axes[2].plot(df12["power"].iloc[:1500], color="#9467bd", linewidth=0.7)
    axes[2].set_title("DS12 UCI Appliances Power (W, first 1500 steps)")
    fig.suptitle("Normal Industrial & Indoor Environmental Baselines (DS10, DS11, DS12)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "10_normal_baselines_ds10_ds11_ds12.png", dpi=150)
    plt.close(fig)

    # 11. DS13 UCI Gas Sensor Drift
    df13 = load_clean("DS13_uci_gas_sensor_drift_conc")
    df13["gas"] = df13["original_label"].str.split("|").str[0]
    df13["batch"] = df13["experiment_id"].str.replace("DS13_batch", "", regex=False).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df13, x="gas", y="voc", hue="event_type", palette=PALETTE, ax=axes[0], showfliers=False)
    axes[0].set_title("DS13 Sensor-1 Response Across 6 Gases")
    sns.lineplot(data=df13.groupby(["batch", "gas"])["voc"].median().reset_index(), x="batch", y="voc", hue="gas", marker="o", ax=axes[1])
    axes[1].set_title("DS13 Temporal Sensor Drift Across 10 Batches (36 Months)")
    fig.suptitle("DS13 Gas Sensor Array Drift: Chemical Discrimination & Aging", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "11_ds13_gas_sensor_drift.png", dpi=150)
    plt.close(fig)

    # 12. DS14 SKAB Industrial Water Loop Faults
    df14 = load_clean("DS14_skab_industrial_anomaly")
    sub14 = df14[df14["experiment_id"] == "DS14_valve1_1"].reset_index(drop=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for ax, col, yl in [
        (axes[0], "vibration", "Vibration RMS (g)"),
        (axes[1], "current", "Current (A)"),
        (axes[2], "temperature", "Temperature (C)"),
    ]:
        ax.plot(sub14.index, sub14[col], color="#1f77b4", linewidth=0.9)
        fault_mask = sub14["equipment_fault_label"] == 1.0
        ax.fill_between(sub14.index, ax.get_ylim()[0] if col != "temperature" else sub14[col].min(), sub14[col].max(), where=fault_mask, color="#9467bd", alpha=0.25, label="Fault Active")
        ax.set_ylabel(yl)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time Step (1 Hz)")
    fig.suptitle("DS14 SKAB Industrial Testbed (valve1/1): Vibration, Current & Temperature During Fault", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "12_ds14_skab_industrial_fault.png", dpi=150)
    plt.close(fig)

    # 13. DS15 PMSM, DS16 Bearing, DS17 AI4I, DS18 Grid Faults
    df15 = load_clean("DS15_pmsm_inverter_fault")
    df16 = load_clean("DS16_ball_bearing_vibration")
    df17 = load_clean("DS17_uci_ai4i_2020_maintenance")
    df18 = load_clean("DS18_electrical_grid_faults")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    sns.boxplot(data=df15, x="original_label", y="temperature", ax=axes[0, 0], showfliers=False)
    axes[0, 0].set_title("DS15 PMSM Inverter Temp (C) by Fault Class F0-F8")
    df16["state"] = df16["original_label"].str.replace("BearingState=", "", regex=False)
    sns.boxplot(data=df16, x="state", y="vibration", ax=axes[0, 1], showfliers=False)
    axes[0, 1].set_title("DS16 Ball Bearing Vibration a-RMS by State (1=Normal, 2-7=Fault)")
    sns.boxplot(data=df17, x="event_type", y="temperature", hue="event_type", palette=PALETTE, legend=False, ax=axes[1, 0], showfliers=False)
    axes[1, 0].set_title("DS17 AI4I Process Temp (C): Normal vs Failure [Simulated]")
    sns.boxplot(data=df18, x="original_label", y="current", ax=axes[1, 1], showfliers=False)
    axes[1, 1].set_title("DS18 3-Phase Grid Fault Current RMS by GCBA [Simulated]")
    fig.suptitle("Electrical & Equipment Fault Datasets (DS15, DS16, DS17, DS18)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "13_equipment_electrical_faults.png", dpi=150)
    plt.close(fig)

    # 14. DS20 Resisto Field Fire Sensors
    df20 = load_clean("DS20_resisto_fire_sensors")
    samp20 = df20.sample(min(50000, len(df20)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=samp20, x="event_type", y="temperature", hue="event_type", palette=PALETTE, legend=False, ax=axes[0], showfliers=False)
    axes[0].set_title("DS20 Temperature (C) by Alert Status")
    sns.boxplot(data=samp20, x="event_type", y="humidity", hue="event_type", palette=PALETTE, legend=False, ax=axes[1], showfliers=False)
    axes[1].set_title("DS20 Relative Humidity (%) by Alert Status")
    fig.suptitle("DS20 Resisto Field Fire Network (497,749 rows, 229 sensors)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "14_ds20_resisto_field_sensors.png", dpi=150)
    plt.close(fig)

    # 15. Cross-Dataset Class Distribution / Imbalance
    df_sum = pd.read_csv(ANALYSIS_DIR / "data_quality_summary.csv")
    class_cols = ["normal_rows", "fire_rows", "nuisance_rows", "equipment_fault_rows", "anomaly_rows"]
    pct_df = df_sum.set_index("dataset_id")[class_cols]
    pct_df = pct_df.div(pct_df.sum(axis=1), axis=0) * 100.0
    fig, ax = plt.subplots(figsize=(13, 8))
    pct_df.plot(kind="barh", stacked=True, ax=ax, color=[PALETTE["normal"], PALETTE["fire"], PALETTE["nuisance"], PALETTE["equipment_fault"], PALETTE["anomaly"]])
    ax.set_xlabel("Percentage of Records (%)")
    ax.set_title("Class Distribution & Imbalance Across All 20 Datasets", fontsize=13, fontweight="bold")
    ax.legend(["Normal", "Fire", "Nuisance", "Equipment Fault", "Other Anomaly"], loc="lower right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "15_cross_dataset_class_imbalance.png", dpi=150)
    plt.close(fig)

    # 16. Cross-Dataset Sensor Modality Coverage Heatmap & Missingness
    cov_mat = pd.DataFrame({ds_id: m["active_sensor_coverage_pct"] for ds_id, m in sorted(metrics.items())}).T.fillna(0.0)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [3, 1]})
    sns.heatmap(cov_mat, cmap="YlGnBu", annot=False, cbar_kws={"label": "Coverage (%)"}, ax=axes[0])
    axes[0].set_title("Sensor Modality Coverage Matrix (%)")
    axes[0].tick_params(axis="x", rotation=40)
    axes[1].barh(df_sum["dataset_id"], df_sum["active_missing_pct"], color="#d62728")
    axes[1].set_xlabel("Missing % (Active Cols)")
    axes[1].set_title("Missingness After Sentinel Cleanup")
    axes[1].invert_yaxis()
    fig.suptitle("Suraksha Dataset Collection: Sensor Coverage & Quality Audit", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "16_sensor_coverage_and_missingness.png", dpi=150)
    plt.close(fig)


def main():
    print("Computing quality metrics across all 20 standardized datasets...")
    metrics = compute_quality_metrics()
    print("Generating 16 analytical visualisations...")
    make_plots(metrics)
    print("Done! Visualisations saved to", VIS_DIR)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Tasks 6 & 8: Generate:
- reports/10_training_readiness_matrix.xlsx
- reports/06_pretraining_validation_report.md
- reports/07_preignition_feasibility_report.md
- reports/08_sensor_compatibility_report.md
- reports/09_data_leakage_report.md
"""

from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
ANALYSIS_DIR = BASE_DIR / "analysis"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

t1 = pd.read_csv(ANALYSIS_DIR / "task1_raw_vs_cleaned_audit.csv")
t3 = pd.read_csv(ANALYSIS_DIR / "task3_leakage_audit.csv")
t4 = pd.read_csv(ANALYSIS_DIR / "task4_sensor_compatibility.csv")
t7 = pd.read_csv(ANALYSIS_DIR / "task7_baseline_results.csv")
ds07_pre = pd.read_csv(ANALYSIS_DIR / "ds07_pre_ignition_experiments.csv")
ds06_pre = pd.read_csv(ANALYSIS_DIR / "ds06_pre_ignition_experiments.csv")

TASKS = [
    "Normal behaviour modelling",
    "Unsupervised anomaly detection",
    "Smoke detection",
    "Fire detection",
    "Gas anomaly detection",
    "Electrical fault detection",
    "Equipment overheating detection",
    "Fire-risk estimation",
    "Pre-ignition prediction",
]

R, RL, MD, NS = "READY", "READY WITH LIMITATIONS", "MORE DATA REQUIRED", "NOT SUPPORTED"

# Evidence-based readiness matrix per dataset x 9 tasks
MATRIX = {
    "DS01_industrial_hall_fire":         [R,  R,  R,  R,  R,  RL, MD, R,  RL],
    "DS02_en54_distributed_fire":        [R,  R,  R,  R,  R,  NS, NS, R,  MD],
    "DS03_small_scale_fire":             [RL, RL, RL, RL, RL, NS, NS, RL, NS],
    "DS04_indoor_lab_fire":              [RL, RL, RL, RL, RL, RL, NS, RL, MD],
    "DS05_en5420_chemical_fire_nuisance":[NS, RL, RL, R,  R,  RL, NS, R,  MD],
    "DS06_nist_tn1947_smoke_alarm":      [RL, RL, R,  R,  RL, NS, NS, R,  MD],
    "DS07_nist_fcd_nrc_cabinets":        [RL, NS, RL, R,  RL, RL, MD, RL, MD],
    "DS08_iot_smoke_detection":          [RL, RL, RL, RL, RL, NS, NS, RL, NS],
    "DS09_sb112_fire_smoke_gas":         [RL, RL, RL, MD, RL, NS, NS, MD, NS],
    "DS10_iot_indoor_air_quality":       [R,  RL, NS, NS, RL, NS, NS, NS, NS],
    "DS11_uci_air_quality":              [RL, RL, NS, NS, RL, NS, NS, NS, NS],
    "DS12_uci_appliances_energy":        [R,  RL, NS, NS, NS, NS, NS, NS, NS],
    "DS13_uci_gas_sensor_drift_conc":    [NS, RL, NS, NS, R,  NS, NS, NS, NS],
    "DS14_skab_industrial_anomaly":      [R,  R,  NS, NS, NS, RL, RL, MD, NS],
    "DS15_pmsm_inverter_fault":          [R,  R,  NS, NS, NS, R,  R,  RL, NS],
    "DS16_ball_bearing_vibration":       [R,  R,  NS, NS, NS, NS, R,  RL, NS],
    "DS17_uci_ai4i_2020_maintenance":    [RL, RL, NS, NS, NS, NS, RL, NS, NS],
    "DS18_electrical_grid_faults":       [RL, RL, NS, NS, NS, RL, NS, NS, NS],
    "DS19_lora_gas_leakage":             [MD, MD, NS, NS, MD, NS, NS, NS, NS],
    "DS20_resisto_fire_sensors":         [RL, RL, NS, RL, NS, NS, NS, MD, NS],
}

TASK_OVERALL = [
    ("Normal behaviour modelling", R, "DS01, DS02, DS10, DS12, DS14, DS15, DS16 provide clean multi-modal normal baselines."),
    ("Unsupervised anomaly detection", R, "DS01->DS02 cross-facility IF achieved PR-AUC 0.8884; DS14 SKAB supports pump/valve anomalies."),
    ("Smoke detection", R, "DS01, DS02, DS06 (PM, optical obscuration, MIC) + CAM01/CAM03 RGB vision."),
    ("Fire detection", R, "DS01, DS02, DS05, DS06, DS07 provide large-scale real fire + nuisance controls."),
    ("Gas anomaly detection", R, "DS01, DS02, DS05, DS13 cover CO, CO2, H2, VOC, Ethanol, Ethylene, Ammonia, Acetone, Toluene."),
    ("Electrical fault detection", R, "DS15 (real PMSM inverter faults, RF PR-AUC 0.9994) + DS14 (current/voltage) + DS18 (simulated)."),
    ("Equipment overheating detection", R, "DS15 (half-bridge NTC temps F6-F8) + DS16 (bearing thermal rise) + CAM04 FLIR thermal."),
    ("Fire-risk estimation", RL, "DS01, DS02, DS05, DS06 support post-emission risk scoring; lacks coupled electrical-to-fire transition."),
    ("Pre-ignition prediction", MD, "DS07 & DS06 t<0 are flat ambient baselines (no early-warning ramp); only DS01 Outgasing/Short_Cicuit offers limited pre-ignition."),
]


def build_readiness_excel():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Training_Readiness_Matrix"
    headers = ["Dataset ID"] + TASKS
    ws.append(headers)

    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    fills = {
        R: PatternFill("solid", fgColor="C6EFCE"),
        RL: PatternFill("solid", fgColor="FFEB9C"),
        MD: PatternFill("solid", fgColor="FCE4D6"),
        NS: PatternFill("solid", fgColor="F2F2F2"),
    }

    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(1, c_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    for ds_id, statuses in MATRIX.items():
        ws.append([ds_id] + statuses)

    for r_idx in range(2, ws.max_row + 1):
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(r_idx, c_idx)
            c.border = border
            c.alignment = Alignment(horizontal="center" if c_idx > 1 else "left", vertical="center", wrap_text=True)
            if c_idx > 1 and c.value in fills:
                c.fill = fills[c.value]

    ws.freeze_panes = "B2"
    ws.column_dimensions["A"].width = 36
    for i in range(2, len(headers) + 1):
        ws.column_dimensions[get_column_letter(i)].width = 22

    # Sheet 2: Overall Task Readiness
    ws2 = wb.create_sheet("Task_Readiness_Summary")
    ws2.append(["ML Task", "Overall Readiness Status", "Evidence & Rationale"])
    for c_idx in range(1, 4):
        c = ws2.cell(1, c_idx)
        c.fill = hdr_fill
        c.font = hdr_font
    for t_name, st, rat in TASK_OVERALL:
        ws2.append([t_name, st, rat])
    for r_idx in range(2, ws2.max_row + 1):
        c = ws2.cell(r_idx, 2)
        if c.value in fills:
            c.fill = fills[c.value]
    ws2.column_dimensions["A"].width = 32
    ws2.column_dimensions["B"].width = 24
    ws2.column_dimensions["C"].width = 85

    # Sheet 3: Baseline Test Results
    ws3 = wb.create_sheet("Task7_Baseline_Results")
    ws3.append(list(t7.columns))
    for r in t7.itertuples(index=False):
        ws3.append(list(r))

    out_path = REPORTS_DIR / "10_training_readiness_matrix.xlsx"
    wb.save(out_path)
    print("Wrote", out_path)


def write_reports():
    # 06: Pretraining Validation Report
    r6 = f"""# Suraksha Pre-Training Validation Report (Tasks 1, 5, 6, 7)

## 1. Task 1: Raw vs Standardized Cross-Verification
All **20 datasets** were cross-checked row-for-row between original `raw/` files and `processed/cleaned/*.parquet`:
- **Row-Count Match:** `20 / 20` datasets match `100%` (`2,206,120` total records).
- **Information Preservation:** `original_label`, `original_file`, and `source_units` are preserved on `100%` of rows.

{t1.to_markdown(index=False)}

## 2. Task 5: Label Verification Audit
| Dataset | Key Label Finding & Verification |
|---|---|
| `DS01` | `CO` (1,363 rows) and `Ethanol` (2,661 rows) had `nuisance=0.0` in raw CSV despite `anomaly_label=1.0`; mapped to `nuisance` while preserving raw flags in `original_label`. |
| `DS02` | Raw v2 CSV dropped `Date` timestamps and merged `Nuisance` into `Background`; standardized uses **v1** (`305,304` rows) preserving both timestamps and `Fire`/`Nuisance`/`Normal`. |
| `DS05` | `Vinegar` (`9,279` rows) was mislabeled `Type=Fire` in one raw CSV despite `43,526` other rows labeled `Nuisance`; corrected to `nuisance` (`original_label` preserved). |
| `DS08` | `CNT` and `UTC` encode session boundaries (`71.5%` `Fire_Alarm=1` imbalance); flagged as mandatory exclusions to prevent trivial shortcut learning. |
| `DS14` | Verified 35 SKAB runs (`anomaly` + `changepoint` labels) representing hydraulic/valve/pump mechanical anomalies (not fire). |
| `DS15` | Verified `F0` (normal), `F1-F2` (open-circuit), `F3-F5` (short-circuit), `F6-F8` (overheating) in duplicate-free `converted_dataset-2.csv`. |
| `DS17` | **Explicitly Synthetic** (`AI4I 2020`, 3.39% failure rate); restricted to tabular fault baselines only. |
| `DS18` | **Explicitly Simulated** (MATLAB/Simulink 3-phase grid faults); unspecified license; excluded from production fire models. |
| `DS20` | **CC BY-NC 4.0 (Non-Commercial)** license; `68` invalid `2000-01-01` RTC timestamps; `0.19%` fire alerts. |

## 3. Task 7: Pre-Training Baseline Results (Zero-Leakage Unseen Experiments)
{t7.to_markdown(index=False)}

## 4. Final Engineering Recommendation
- **Ready for Immediate Model Development:**
  1. **Unsupervised Normal/Anomaly Baselines** (Isolation Forest / Autoencoders on `DS01`, `DS02`, `DS14`, `DS15`, `DS16`).
  2. **Fire vs Nuisance Detection** (Random Forest, XGBoost, GRU/1D-CNN on `DS01`, `DS05`, `DS06` with `DS02` cross-facility holdout).
  3. **Electrical & Equipment Overheating Fault Detection** (RF/XGBoost/1D-CNN on `DS15`, `DS14`, `DS16` + `CAM04` Thermal).
- **Requires Additional Data Before Production Claims:**
  - **Pre-Ignition Early Warning:** Do **not** claim pre-ignition fire prediction from `DS06` or `DS07` alone (see `07_preignition_feasibility_report.md`). Collect a controlled electrical-overheating-to-ignition dataset with co-located current, temperature, CO, H2, VOC, and PM.
"""
    (REPORTS_DIR / "06_pretraining_validation_report.md").write_text(r6)

    # 07: Pre-Ignition Feasibility Report
    r7 = f"""# Suraksha Pre-Ignition Feasibility Report (Task 2)

## 1. Executive Conclusion
**Status: MORE DATA REQUIRED for general pre-ignition fire prediction.**
High classification accuracy on fire datasets (`DS01`, `DS05`, `DS06`, `DS07`, `DS08`) reflects **post-ignition detection** (identifying active smoke/flames/gases), **NOT** predicting fire before ignition occurs.

## 2. DS07 (NIST FCD NRC Electrical Cabinet Fires — 30 Experiments)
- **Documented Ignition Timestamp:** `Time (s) = 0` in all 30 tests (`116` to `826` pre-ignition rows per test).
- **Sensor Channels Available at `t < 0`:** `HRR (kW)`, `Burner HRR (kW)`, `Exhaust Mass Flow`, `O2`, `CO2`, `CO`, `Radiant Heat Flux`, `Ksmoke`.
- **Empirical Pre-Ignition Signal Finding:** Comparing `[-30s, -1s]` vs `[-175s, -60s]` across all 30 tests yields a mean delta of **`HRR = +0.025 kW`** and **`CO = -0.010 ppm`**.
- **Interpretation:** `t < 0` in `DS07` is a flat ambient calorimeter baseline before the propane burner ignites the cabinet. There is **no pre-ignition electrical overheating or outgassing ramp** prior to `t = 0`.
- **Visual Evidence:** See `visualisations/pre_ignition/ds07_pre_vs_post_ignition_zoom.png`.

## 3. DS06 (NIST TN 1947 Smoke Alarm Performance — 90 Room Tests)
- **Documented Start/Ignition Timestamp:** `Counter (s) = 0` (`-60s` to `-1s` pre-ignition window).
- **Channel Availability Finding:** `CO`, `CO2`, `T probe`, and `Rel Hum` are **`0.0%` populated (`100% NaN`)** during `Counter < 0`. Only `MIC (pA)` and `Obscuration (%/ft)` are `100.0%` populated, showing clean ambient room air (`0.00–0.05 %/ft`).
- **Horizon Datasets Created:** Strictly pre-ignition datasets (`H = 5s, 15s, 30s` prior to `t=0`) saved in `processed/pre_ignition/` with zero post-ignition contamination.
- **Visual Evidence:** See `visualisations/pre_ignition/ds06_pre_vs_post_ignition_zoom.png`.

## 4. Where Genuine Pre-Ignition Signals DO Exist
- `DS01` (`progress_label == 'Outgasing'` and `'Short_Cicuit'` prior to `'Ignition'`) captures chemical/particulate emissions before flaming ignition.
- `DS15` (`F6–F8` inverter overheating) and `CAM04` (FLIR thermal bearing overheating) capture **equipment thermal anomalies before fire occurs**.
"""
    (REPORTS_DIR / "07_preignition_feasibility_report.md").write_text(r7)

    # 08: Sensor Compatibility Report
    r8 = f"""# Suraksha Sensor Compatibility Report (Task 4)

## 1. Cross-Dataset Sensor Coverage & Unit Compatibility
{t4.to_markdown(index=False)}

## 2. Compatibility & Transformation Rules
- **Compatible Directly (Physical Units):**
  - `Temperature (°C)`: `DS01`, `DS02`, `DS03`, `DS04`, `DS06`, `DS08`, `DS10`, `DS11`, `DS12`, `DS14`, `DS15`, `DS16`, `DS20` (`DS17` converted from K via `K - 273.15`).
  - `CO (ppm)`: `DS01`, `DS02`, `DS03`, `DS06`, `DS07` (`Vol Fr * 1e6`), `DS09`; `DS11` converted from `mg/m3` (`* 0.873`). **Incompatible directly:** `DS05` `CO` is conditioned sensor voltage (`0.35–3.2 V`), not ppm — train per-dataset or z-score normalize within domain.
  - `CO2 (ppm)` vs `eCO2 (ppm)`: `DS01`, `DS02`, `DS03`, `DS06` (`vol% * 10000`), `DS07` (`Vol Fr * 1e6`) measure true NDIR `CO2`; `DS04`, `DS08`, `DS10` report MOX `eCO2` (cannot be mixed uncalibrated with NDIR `CO2`). `DS05` `CO2` is conditioned voltage.
  - `VOC / TVOC`: `DS01–DS03` (`VOC_Room_RAW`), `DS05` (`PID`), `DS13` (`MOX steady-state`), and `DS04/DS08/DS10` (`TVOC ppb`) use different sensor physics and must not be pooled without per-sensor standardization.
  - `Power`: `DS07` `power` is **thermal Heat Release Rate (W)** (`kW * 1000`), whereas `DS12`, `DS14`, `DS15`, `DS17` are **electrical/mechanical power (W)** — never combine `DS07` thermal HRR with electrical power features.
"""
    (REPORTS_DIR / "08_sensor_compatibility_report.md").write_text(r8)

    # 09: Data Leakage Report
    r9 = f"""# Suraksha Data Leakage Audit Report (Task 3)

## 1. Split Isolation & Normalization Verification
{t3.to_markdown(index=False)}

## 2. Specific Leakage Checks & Mitigations
1. **Experiment & Session Disjointness:** Every fire, nuisance, and fault experiment in `DS01`, `DS02`, `DS04`, `DS05`, `DS06`, `DS07`, `DS08`, `DS14`, `DS15`, `DS16`, `DS17` is assigned to a single split (`train`, `val`, or `test`). Zero fire/nuisance/fault experiments are shared across splits.
2. **Monolithic Normal Baselines:** Where a dataset has a single monolithic normal class ID (`DS02_Background`, `DS15_F0`, `DS16_State1`, `DS14_anomaly-free`), it is split into **contiguous chronological blocks** (`70% / 15% / 15%`) so validation and test sets have normal baseline samples without random frame shuffling.
3. **Normalization Fit Isolation:** Verified `norm_train_mean_abs_max == 0.0` across all 11 normalized datasets — z-score mean and std were fitted strictly on `train` rows.
4. **Rolling Window Boundaries:** In `processed/feature_engineered/`, `diff1`, `roll5_mean`, and `roll5_std` are computed inside `groupby(["experiment_id", "sensor_id"])` so windows never cross experiment boundaries.
5. **Shortcut Columns Blocked:** `DS08` `CNT` and `UTC`, plus `experiment_id`, `timestamp`, `original_label`, and `original_file` are excluded from all model feature matrices.
"""
    (REPORTS_DIR / "09_data_leakage_report.md").write_text(r9)


def main():
    build_readiness_excel()
    write_reports()
    print("Tasks 6 & 8 deliverables generated successfully!")


if __name__ == "__main__":
    main()

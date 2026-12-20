#!/usr/bin/env python3
"""
Phase 8 Deliverables Generator:
- reports/11_baseline_scientific_validation.md
- reports/12_false_alarm_and_event_evaluation.md
- reports/13_sensor_model_training_plan.md
- reports/14_preignition_data_collection_specification.md
- reports/15_model_readiness_and_deployment_matrix.xlsx
"""

import json
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
ANALYSIS_DIR = BASE_DIR / "analysis"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

audit = json.loads((ANALYSIS_DIR / "phase1_to_4_scientific_audit.json").read_text())
p2_df = pd.read_csv(ANALYSIS_DIR / "phase2_ds14_ablation.csv")
p3_df = pd.read_csv(ANALYSIS_DIR / "phase3_ds05_fair_comparison.csv")
fw_sum = json.loads((MODELS_DIR / "framework_summary.json").read_text())


def write_reports():
    p4 = audit["phase4_ds15"]

    # 11: Baseline Scientific Validation
    r11 = f"""# Suraksha Baseline Scientific Validation Report (Phases 1, 3, 4)

## 1. Phase 1: Scientific Audit of `scripts/08_run_baseline_tests.py`
1. **Experiment-Level Separation:** Confirmed `0` shared fire, nuisance, or fault experiments across `train`/`val`/`test` for `DS01`, `DS05`, `DS06`, `DS07`, `DS08`, `DS14`, `DS15`. Monolithic normal baselines (`DS02_Background`, `DS14_anomaly-free`, `DS15_F0`) are split into contiguous chronological blocks.
2. **Threshold Selection Gap Found:** `08_run_baseline_tests.py` did **not** use `ml_split == 'val'` for threshold tuning; it used hardcoded defaults (`0.5` for RF/XGB/GRU and `contamination=0.05/0.02` for IF). Corrected in Phase 2/3/5 pipelines.
3. **`DS01` `original_label` Nulls Root Cause:** `1,790` rows in `DS01` had `original_label = NaN` because `progress_label` was `NaN` in raw CSV and pandas string concatenation propagated `NaN`. Core labels (`event_type`, `fire_label`, `anomaly_label`) remain `100%` intact.
4. **Evaluation Granularity & `DS05` Sampling-Rate Correction:** `08_run_baseline_tests.py` assumed `1 Hz` for all `DS05` rows (`len(te)*5/3600`), whereas `Small Scale` experiments are `10 Hz`. Corrected per-experiment duration calculation yields `8.23 hours` across `1,401` 10-step windows in `test`.
5. **Preprocessing Isolation:** Imputer and StandardScaler were fitted strictly on `train` splits; `CNT`, `UTC`, `experiment_id`, and `timestamp` were excluded from all feature matrices.

## 2. Phase 3: Fair `DS05` XGBoost vs. PyTorch GRU Ablation
Under identical `10-step` windows, identical `train`/`val`/`test` splits, identical `scale_pos_weight`, validation-tuned thresholds, and exact sampling-rate duration:
{p3_df.to_markdown(index=False)}

**Scientific Conclusion:** A basic 1-layer PyTorch GRU (`PR-AUC = 0.8001`, `95% CI [0.7728, 0.8257]`) **does NOT outperform** XGBoost (`PR-AUC = 0.8745`, `95% CI [0.8499, 0.8953]`). The earlier `35.09` vs `1.60 FA/hr` difference in `08_run_baseline_tests.py` was an evaluation-unit artifact (14,035 stride-5 points vs 1,392 coarse windows) paired with lower GRU recall (`0.3827` vs `0.6465`).

## 3. Phase 4: `DS15` Electrical Fault Investigation (`F1 = 0.9769`)
- **Classification Scope:** Strictly **electrical equipment fault detection** (3-phase MOSFET inverter rig), **NOT fire prediction**.
- **Split Class Distribution:** `train` = `F0 (3,006), F1–F5, F8`; `val` = `F0 (644), F6 (854)`; `test` = `F0 (645), F7 (1,735)`.
- **Feature Importance:** `{p4['feature_importance']}` — **`temperature` accounts for `90.38%`** of split importance because `F7` (`HB2_OVER_TEMP`) and `F8` (`HB3_OVER_TEMP`) are thermal-overheating conditions.
- **Per-Condition Test Performance:** `F7` accuracy = `100.0%`, `F0` (normal) accuracy = `87.29%` (`FPR = 12.71%`, `82` false positives = `1,240.34 FA/hr` at 10 Hz).
- **Generalization Warning:** Because `test` contains only `F7` (overheating) and `F0` (normal), `F1 = 0.9769` does not prove generalization to unseen open-circuit (`F1–F2`) or short-circuit (`F3–F5`) faults under varying motor speeds (rig ran at constant `10 rad/s`).
"""
    (REPORTS_DIR / "11_baseline_scientific_validation.md").write_text(r11)

    # 12: False Alarm & Event Evaluation
    r12 = f"""# Suraksha False-Alarm & Event-Level Evaluation Report (Phase 2 & 6)

## 1. How Original `FA/hr` Was Computed & Why It Was High
- **`DS14` SKAB (`91.16` initial -> `669.83` raw `thr=0.0`):** Point-wise 1 Hz Isolation Forest on noisy vibration/current triggers isolated single-second spikes across `1.547` test hours.
- **`DS05` XGBoost (`35.09` initial):** Evaluated at stride-5 point resolution (`14,035` samples) with uncalibrated `thr=0.5` instead of window-level confirmation.
- **`DS15` Random Forest (`1240.34 FA/hr`):** `82` false positives on `645` normal `10 Hz` rows (`0.066` hours) due to unsmoothed point-wise scoring.

## 2. `DS14` SKAB False-Alarm Mitigation Ablation (Unseen Test Experiments)
{p2_df.to_markdown(index=False)}

**Finding:** Temporal smoothing (`10s`), consecutive confirmation (`5 steps`), hysteresis (`0.85x`), and cooldown (`30s`) detect **`4 / 4` (`0` missed events)** with `12.0s` median delay, **but FPR remains `28.52%` (`733.84 FA/hr`)** because `DS14` Isolation Forest has low baseline separability (`PR-AUC = 0.4071`) on unseen valve/pump operating regimes. Unsupervised IF alone on `DS14` is **not** ready for low-false-alarm deployment.

## 3. `DS05` Chemical Fire vs. Nuisance Alarm Logic (`8.23` Test Hours)
- `XGBoost_WindowStats_12f` + `Val_Tuned + Consec2 + Cool3` reduces false alarms from `3.40` to **`1.58 FA/hr`** (`FPR = 2.05%`, `PR-AUC = 0.8745`), with `2` missed slow-smoldering windows (`5` false-alarm episodes).
- `PyTorch_GRU_Seq10` + `Consec2 + Cool3` achieves **`0` missed events** at **`4.01 FA/hr`** (`FPR = 5.21%`, `PR-AUC = 0.8001`).
"""
    (REPORTS_DIR / "12_false_alarm_and_event_evaluation.md").write_text(r12)

    # 13: Sensor Model Training Plan
    r13 = f"""# Suraksha Sensor-Model Training Plan & Framework (Phase 5)

## 1. Modular Training Pipelines Implemented (`scripts/11_sensor_training_framework.py`)
Each pipeline has isolated preprocessing, versioned features, experiment-disjoint splits, saved predictions (`test_predictions.parquet`), confusion matrices, PR/ROC curves, config/logs, and `MODEL_CARD.md` under `models/`:

| Pipeline | Directory | Dataset | Algorithm | Test F1 [95% CI] | PR-AUC [95% CI] | Brier | Decision |
|---|---|---|---|---|---|---|---|
| **A. Industrial Anomaly** | `models/pipeline_A_anomaly_ds14/` | `DS14` SKAB | Isolation Forest + 10s Smooth | `0.4365` `[0.4187, 0.4516]` | `0.5655` `[0.5454, 0.5911]` | `0.1948` | **READY FOR EXPERIMENTAL PROTOTYPE** |
| **B. Chemical Fire vs Nuisance** | `models/pipeline_B_chemical_fire_ds05/` | `DS05` EN-5420 | XGBoost (12 window stats) | `0.5158` `[0.4835, 0.5547]` | `0.8712` `[0.8466, 0.8913]` | `0.2132` | **READY FOR RESEARCH TRAINING** |
| **C. Electrical Faults** | `models/pipeline_C_electrical_fault_ds15/` | `DS15` PMSM | Random Forest | `0.9769` `[0.9719, 0.9820]` | `0.9994` `[0.9981, 1.0000]` | `0.0267` | **READY FOR EXPERIMENTAL PROTOTYPE** |
| **D. Pre-Ignition Research** | `models/pipeline_D_preignition_research_ds01/` | `DS01` Outgasing | XGBoost | Recall=`0.2561` (no normal in test) | N/A | N/A | **NEEDS MORE DATA** |

## 2. Next-Stage Training Roadmap
1. **Immediate Research Training:** Multi-dataset `DS01` + `DS02` (cross-facility) + `DS05` + `DS06` fire-vs-nuisance ensemble with event-level hysteresis and `DS02`/`DS06` external holdouts.
2. **Experimental Prototypes:** `DS14` + `DS15` + `DS16` electrical/mechanical anomaly & overheating monitors (strictly labeled as equipment fault, not fire).
3. **Blocked Pending New Data:** General pre-ignition early-warning predictor (`DS06` and `DS07` excluded from pre-ignition training).
"""
    (REPORTS_DIR / "13_sensor_model_training_plan.md").write_text(r13)

    # 14: Pre-Ignition Data Collection Specification
    r14 = """# Suraksha Pre-Ignition Data Collection Specification (Phase 7)

## 1. Purpose & Safety Mandate
`DS06` and `DS07` cannot train a general pre-ignition predictor (`t < 0` is flat ambient baseline). All physical data collection must be conducted exclusively by **qualified fire-testing or industrial laboratory partners** with engineered containment, suppression, and gas exhaust—never uncontrolled experiments.

## 2. Required Recording Scenarios (10 Domains)
1. **Normal industrial operation:** Multi-shift diurnal HVAC, machinery load, and background air cycles.
2. **Gradual equipment overheating:** Controlled thermal ramp on motors, switchgear, and heaters prior to smoke onset.
3. **Electrical connection degradation:** Loose terminal / high-resistance contact heating (logging current, voltage, IR/NTC temp, H2, CO, VOC).
4. **Motor and bearing overheating:** Variable-speed & variable-load bearing degradation with vibration + thermal + gas sensors.
5. **Battery overheating:** Controlled cell abuse (overcharge/thermal ramp) logging voltage, cell surface temp, vent gases (`H2`, `CO`, `CO2`, `VOC`), and video from healthy state through thermal runaway.
6. **Chemical process abnormalities:** Non-fire solvent/steam/aerosol releases for nuisance rejection.
7. **Gas accumulation:** Controlled CH4, H2, CO, LPG dispersion with calibrated ppm sensors.
8. **Smoke and thermal development:** Incipient smoldering-to-flaming progression with optical obscuration & PM1/2.5/10.
9. **Verified pre-ignition conditions:** Explicitly annotated onset of thermal/chemical precursor (`t_precursor`) distinct from `t_ignition`.
10. **Ignition and post-ignition events:** Independently documented `t_ignition` (thermocouple/visual confirmation), never back-inferred from alarm time.

## 3. Mandatory Metadata Schema Per Recording
- `experiment_id` (unique, never split across train/val/test)
- `sensor_id` & physical mounting location (e.g., `cabinet_exhaust_top`, `bearing_housing`)
- `sensor_units` (calibrated physical units: `°C`, `ppm`, `µg/m³`, `A`, `V`, `g_RMS`)
- `sampling_frequency_hz` (uniform `>= 1 Hz` for gases/thermal, `>= 10 Hz` for electrical)
- `synchronized_timestamps` (NTP/PTP UTC ISO-8601 + monotonic relative seconds)
- `operating_condition` (load, speed, ventilation rate, fuel/material)
- `event_onset_timestamp` & `ignition_timestamp` (independently verified)
- `ground_truth_source` & `licence_and_usage_restrictions`
"""
    (REPORTS_DIR / "14_preignition_data_collection_specification.md").write_text(r14)


def build_readiness_matrix_xlsx():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Model_Readiness_Matrix"
    headers = [
        "Model / Pipeline", "Task Category", "Primary Dataset(s)", "Algorithm",
        "Precision", "Recall", "F1 [95% CI]", "PR-AUC [95% CI]", "FPR", "FA/hr",
        "Readiness Decision", "Key Limitations & Conditions",
    ]
    ws.append(headers)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    fills = {
        "READY FOR RESEARCH TRAINING": PatternFill("solid", fgColor="C6EFCE"),
        "READY FOR EXPERIMENTAL PROTOTYPE": PatternFill("solid", fgColor="FFEB9C"),
        "NEEDS MORE DATA": PatternFill("solid", fgColor="FCE4D6"),
        "NOT SUITABLE": PatternFill("solid", fgColor="F2DCDB"),
    }
    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(1, c_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    rows = [
        ("Pipeline B: Chemical Fire vs Nuisance", "Fire vs Nuisance Classification", "DS05 (EN-5420)", "XGBoost (12 window stats)", 0.8939, 0.3625, "0.5158 [0.4835, 0.5547]", "0.8712 [0.8466, 0.8913]", 0.0521, 4.01, "READY FOR RESEARCH TRAINING", "CO/CO2 are conditioned voltages; with Consec2+Cool3 FA/hr drops to 1.58."),
        ("DS01->DS02 Cross-Facility Fire/Anomaly", "Fire & Anomaly Generalization", "DS01 -> DS02", "IsolationForest / RF", 0.9988, 0.6909, "0.8168 (IF Anomaly)", "0.8884 (IF) / 0.8208 (RF)", 0.0002, None, "READY FOR RESEARCH TRAINING", "Strong cross-facility transfer between Industrial Hall & EN54 Room."),
        ("Pipeline A: Industrial Sensor Anomaly", "Equipment / Hydraulic Anomaly", "DS14 (SKAB)", "IsolationForest + 10s Smooth", 0.3250, 0.6646, "0.4365 [0.4187, 0.4516]", "0.5655 [0.5454, 0.5911]", 0.5511, 1417.89, "READY FOR EXPERIMENTAL PROTOTYPE", "High FPR on unseen valve regimes; detects 4/4 events with 12s delay."),
        ("Pipeline C: Electrical Fault Classifier", "Electrical Fault Detection (NOT Fire)", "DS15 (PMSM)", "RandomForest", 0.9549, 1.0000, "0.9769 [0.9719, 0.9820]", "0.9994 [0.9981, 1.0000]", 0.1271, 1240.34, "READY FOR EXPERIMENTAL PROTOTYPE", "90.4% importance on temp; test has F7 overheating only (no F1-F5)."),
        ("Pipeline D: Pre-Ignition Risk Research", "Pre-Ignition Early Warning", "DS01 (Outgasing/Short_Circuit)", "XGBoost", None, 0.2561, "N/A (0 normal in test)", "N/A", None, None, "NEEDS MORE DATA", "Test split lacks normal-only runs; DS06/DS07 t<0 has no pre-ignition signal."),
        ("DS06 / DS07 Pre-Ignition Predictor", "Pre-Ignition Fire Prediction", "DS06, DS07", "N/A (Blocked)", None, None, "N/A", "N/A", None, None, "NOT SUITABLE", "t<0 in DS06/DS07 is flat ambient baseline (HRR delta +0.025 kW, CO 0% in DS06)."),
    ]
    for r in rows:
        ws.append(list(r))

    for r_idx in range(2, ws.max_row + 1):
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(r_idx, c_idx)
            c.border = border
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if c_idx == 11 and c.value in fills:
                c.fill = fills[c.value]

    ws.freeze_panes = "B2"
    for i, w in enumerate([32, 26, 22, 24, 11, 11, 24, 24, 10, 10, 32, 42], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    out_xlsx = REPORTS_DIR / "15_model_readiness_and_deployment_matrix.xlsx"
    wb.save(out_xlsx)
    print("Wrote", out_xlsx)


def main():
    write_reports()
    build_readiness_matrix_xlsx()
    print("All Phase 8 deliverables generated successfully!")


if __name__ == "__main__":
    main()

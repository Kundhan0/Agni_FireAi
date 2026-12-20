#!/usr/bin/env python3
"""
Phase 9.9 Deliverables Generator:
- reports/16_inference_artifact_validation.md
- reports/17_independent_generalization_evaluation.md
- reports/18_sensor_robustness_report.md
- reports/19_unknown_event_and_ood_report.md
- reports/20_event_level_alarm_evaluation.md
- reports/21_sensor_api_architecture.md
- reports/22_safety_controller_interface.md
- reports/23_phase9_final_readiness_matrix.xlsx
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
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

gen_df = pd.read_csv(ANALYSIS_DIR / "phase9_2_generalization.csv")
rob_df = pd.read_csv(ANALYSIS_DIR / "phase9_3_robustness.csv")
ood_df = pd.read_csv(ANALYSIS_DIR / "phase9_4_ood_tests.csv")
p2_df = pd.read_csv(ANALYSIS_DIR / "phase2_ds14_ablation.csv")
p3_df = pd.read_csv(ANALYSIS_DIR / "phase3_ds05_fair_comparison.csv")
api_res = json.loads((ANALYSIS_DIR / "phase9_7_api_test_results.json").read_text())


def write_reports():
    # 16: Inference Artifact Validation
    (REPORTS_DIR / "16_inference_artifact_validation.md").write_text("""# Suraksha Phase 9.1 — Inference Artifact & Schema Validation Report

## 1. Artifact Audit Finding & Resolution
- **Initial Gap Found:** `scripts/11_sensor_training_framework.py` saved `config.json`, `train_log.json`, `test_predictions.parquet`, and curves, but did **not** serialize the fitted model binaries (`model.joblib`, `imputer.joblib`, `scaler.joblib`, `train_feature_bounds.json`).
- **Resolution (`scripts/13_serialize_and_verify_models.py`):** Serialized all artifacts for Pipelines A, B, C, and D strictly from `train` splits and verified **exact bit-for-bit reproduction (`max_prob_diff_vs_saved = 0.0`)** against saved `test_predictions.parquet` for Pipelines A, B, and C.

## 2. Independent Inference Modules & Common Schema
Created `inference/schema.py` (`PredictionOutput`) and 4 standalone modules (`inference/pipeline_A_anomaly.py`, `pipeline_B_chemical_fire.py`, `pipeline_C_electrical_fault.py`, `pipeline_D_preignition.py`).
- **Confidence Calculation:** `max(p, 1 - p)` from calibrated/logistic model probability (`0.0` when `UNKNOWN / UNCLASSIFIED`).
- **Risk Level Mapping:** `UNKNOWN` (abstained), `HIGH` (`p >= 0.85`), `MEDIUM` (`0.50 <= p < 0.85`), `LOW` (`0.25 <= p < 0.50`), `MINIMAL` (`p < 0.25`).
""")

    # 17: Independent Generalization Evaluation
    (REPORTS_DIR / "17_independent_generalization_evaluation.md").write_text(f"""# Suraksha Phase 9.2 & 9.6 — Independent Generalization Evaluation

## 1. Leave-One-Facility-Out, Leave-One-Condition-Out & Leave-One-Regime-Out Results
{gen_df.to_markdown(index=False)}

## 2. Scientific Conclusions
- **DS05 Chemical Fire vs Nuisance (`XGBoost`):** Generalizes strongly across unseen fire and nuisance materials (`PR-AUC = 0.8168` on Electrical vs Ethanol, `0.9245` on PVC vs Boiling Water, `0.8741` on Beechwood vs Cleaning Product). Preserved as primary chemical baseline.
- **DS01 ↔ DS02 ↔ DS03 Cross-Facility:** `DS01 -> DS02` achieves `PR-AUC = 0.6681` (`FPR = 4.11%`); `DS02 -> DS01` achieves `ROC-AUC = 0.8211` but `69.95%` FPR at uncalibrated `thr=0.5` due to hall vs EN54 baseline offset; `DS01 -> DS03` (small chamber) drops to `PR-AUC = 0.4758`.
- **DS14 SKAB (`valve2` Unseen Regime) & Phase 9.6 Improvement:** Neither unsupervised Isolation Forest (`PR-AUC = 0.3626`, `583.58 FA/hr`) nor supervised XGBoost with rolling operating-condition features (`PR-AUC = 0.3458`, `1273.19 FA/hr`) generalizes to unseen valve regimes without per-machine calibration.
- **DS15 Electrical Faults:** `test` split contains **only `F0` (normal) and `F7` (overheating)**; open-circuit (`F1–F2`) and short-circuit (`F3–F5`) faults are **absent** from `test`.
""")

    # 18: Sensor Robustness Report
    (REPORTS_DIR / "18_sensor_robustness_report.md").write_text(f"""# Suraksha Phase 9.3 — Sensor Robustness Testing Report (12 Scenarios)

## 1. Corruption Test Results Across Pipelines A, B, C
{rob_df.to_markdown(index=False)}

## 2. Key Robustness Findings
- **Passed Safely:** Missing sensors (`>=50%` missing -> `CRITICAL_DEGRADED` + `UNKNOWN / UNCLASSIFIED`), disconnected all-null sensors, extreme `100x` spikes, negative out-of-range values, and dictionary key reordering (`12_Incorrect_Sensor_Ordering_Dict`) are handled safely without fabricating readings.
- **Vulnerabilities Identified (Failed Robustness):**
  1. **Stuck-at-Zero / Constant Value on `Pipeline_B_DS05`:** Single-point `0.0` or `1.0` falls inside DS05's `[min - 3*std, max + 3*std]` range, so single-row inference returns `GOOD` (`NUISANCE_OR_NONFIRE`) instead of flagging a frozen sensor. Requires temporal flatline variance check (`std == 0` over N steps).
  2. **Slow `+50%` Drift on `Pipeline_B_DS05` and `Pipeline_C_DS15`:** Gradual drift within training bounds is not flagged as OOD; on `Pipeline_C` (`90.4%` temperature weight), `+50%` drift flips `NORMAL` to `ELECTRICAL_FAULT`.
  3. **Sampling Frequency & Timestamp Gaps:** Handled at the FastAPI batch/stream layer (`validate_timestamps` flags `timestamp_gap_detected_max_45.0s`), not inside stateless single-row model wrappers.
""")

    # 19: Unknown Event & OOD Report
    (REPORTS_DIR / "19_unknown_event_and_ood_report.md").write_text(f"""# Suraksha Phase 9.4 — Unknown Event & Out-of-Distribution (OOD) Report

## 1. Explicit `UNKNOWN / UNCLASSIFIED` Abstention Results
{ood_df.to_markdown(index=False)}

## 2. Conclusions
- All 3 cross-domain / extreme OOD test cases (`DS01` Welding ppm into `DS05` Voltage Fire Model, Extreme Gas Spike, and High-Voltage Grid Surge into PMSM Inverter Model) triggered `out_of_distribution_flag = True`, `input_quality = DEGRADED`, and explicit **`UNKNOWN / UNCLASSIFIED`** abstention rather than forcing a false `FIRE` or `NORMAL` decision.
""")

    # 20: Event-Level Alarm Evaluation
    (REPORTS_DIR / "20_event_level_alarm_evaluation.md").write_text(f"""# Suraksha Phase 9.5 — Event-Level Alarm Evaluation Report

## 1. `DS05` Chemical Fire vs Nuisance (`8.23` Test Hours, Rate-Corrected `1 Hz` / `10 Hz`)
{p3_df.to_markdown(index=False)}

## 2. `DS14` SKAB Industrial Anomaly (`1.55` Test Hours, `1 Hz`)
{p2_df.to_markdown(index=False)}

## 3. Summary
- **Consecutive confirmation (`Consec2`) + Cooldown (`Cool3`)** on `DS05` `XGBoost_WindowStats_12f` reduces false alarms from `3.40` to **`1.58 FA/hr`** (`FPR = 2.05%`), with `2` missed slow-smoldering windows; `PyTorch_GRU_Seq10` achieves `0` missed events at `4.01 FA/hr`.
- On `DS14`, smoothing + hysteresis + cooldown detects `4 / 4` events (`12.0s` delay) but cannot reduce `FA/hr` below `733.84` due to low regime-transfer separability.
""")

    # 21: Sensor API Architecture
    (REPORTS_DIR / "21_sensor_api_architecture.md").write_text(f"""# Suraksha Phase 9.7 — Central Sensor Inference API Architecture

## 1. Implemented FastAPI Service (`api/main.py`)
- **Endpoints Verified (`scripts/15_test_api_and_safety_controller.py`):**
  - `POST /api/v1/sensors/predict` (single reading + quality/OOD + safety directive)
  - `POST /api/v1/sensors/batch-predict` (windowed/batch inference + timestamp gap detection)
  - `GET /api/v1/models` & `GET /api/v1/models/{{model_id}}/status`
  - `GET /api/v1/health` & `GET /api/v1/metrics`
- **Safety Guarantees:** Unavailable models return **HTTP `503`** (never `NORMAL`/`SAFE`); timestamp gaps > `15s` and non-monotonic timestamps emit explicit `timestamp_warnings`; OOD/degraded inputs return `UNKNOWN / UNCLASSIFIED`.
- **Integration Test Status:** All 9 test cases passed (`health: 200`, `models: 200`, `unavailable_model_503: 503`, `batch_timestamp_gap: 200` with `timestamp_gap_detected_max_45.0s`).
""")

    # 22: Safety Controller Interface
    (REPORTS_DIR / "22_safety_controller_interface.md").write_text("""# Suraksha Phase 9.8 — Deterministic Safety Controller Interface (Simulated)

## 1. Architecture (`safety_controller/controller.py`)
- **Hardware Independence:** Existing certified fire-alarm panels operate independently; when `certified_hardware_alarm = True`, Priority `1` (`CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE`) is returned immediately without waiting for AI confirmation.
- **Deterministic Priority Hierarchy:**
  1. `Priority 1`: Certified Hardware Fire Alarm (`certified_system_bypass = True`)
  2. `Priority 2`: AI Fire Risk High (`AI_FIRE_RISK_HIGH_HUMAN_VERIFICATION`)
  3. `Priority 3`: Electrical / Mechanical Fault (`EQUIPMENT_OR_ELECTRICAL_FAULT_INSPECT`)
  4. `Priority 4`: Degraded / OOD / Unknown Event (`SENSOR_FAULT_OR_UNKNOWN_EVENT_CHECK_HARDWARE`)
  5. `Priority 5`: Nominal Monitoring Advisory
- **Actuation Lock:** `actuation_permitted` is hardcoded to `False` in Phase 9 (advisory & human-escalation only).
""")


def build_final_readiness_excel():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Phase9_Final_Readiness"
    headers = [
        "Pipeline / Model", "Task", "Inference Verified", "Independent Generalization",
        "Robustness Status", "FA/hr (Evaluated)", "Missed Events & Delay",
        "Final Readiness Decision", "Pilot Blocking Gaps",
    ]
    ws.append(headers)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    fills = {
        "SUITABLE FOR FURTHER RESEARCH": PatternFill("solid", fgColor="C6EFCE"),
        "EXPERIMENTAL PROTOTYPE ONLY": PatternFill("solid", fgColor="FFEB9C"),
        "NOT FOR INDUSTRIAL DECISIONS": PatternFill("solid", fgColor="F2DCDB"),
    }
    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(1, c_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    rows = [
        ("Pipeline B: DS05 Chemical Fire XGBoost", "Chemical Fire vs Nuisance", "PASS (0.0 diff)", "PASS (LOCO PR-AUC 0.82-0.92)", "Partial (needs flatline/drift check)", "1.58 - 4.01 FA/hr", "0-2 missed windows", "SUITABLE FOR FURTHER RESEARCH", "Conditioned voltage sensors (not ppm); add flatline check."),
        ("DS01->DS02 Cross-Facility Fire/Anomaly", "Cross-Facility Fire Transfer", "PASS", "PASS (PR-AUC 0.67-0.89)", "Not API-wrapped yet", "N/A (async nodes)", "N/A", "SUITABLE FOR FURTHER RESEARCH", "Facility baseline calibration needed (DS02->DS01 FPR 69.9% uncalibrated)."),
        ("Pipeline A: DS14 SKAB Anomaly IF", "Industrial Pump/Valve Anomaly", "PASS (0.0 diff)", "FAIL on unseen valve2 (PR-AUC 0.36)", "PASS on spikes/nulls", "669.8 - 1417.9 FA/hr", "0 missed (4/4), 12s delay", "NOT FOR INDUSTRIAL DECISIONS", "Unacceptable FA/hr & poor cross-regime transfer; requires per-machine training."),
        ("Pipeline C: DS15 Electrical Fault RF", "Inverter Electrical Faults", "PASS (0.0 diff)", "PARTIAL (test has F7 only)", "FAIL on +50% temp drift", "1240.3 FA/hr (10Hz F0)", "0 missed on F7", "NOT FOR INDUSTRIAL DECISIONS", "90.4% temp reliance; F1-F5 absent from test; constant 10 rad/s bench."),
        ("Pipeline D: DS01 Pre-Ignition Research", "Pre-Ignition Risk Research", "PASS (serialized)", "INCOMPLETE (0 normal in test)", "Not pilot-ready", "N/A", "Recall 0.2561", "NOT FOR INDUSTRIAL DECISIONS", "Requires controlled pre-ignition electrical/thermal dataset (Report 14)."),
    ]
    for r in rows:
        ws.append(list(r))

    for r_idx in range(2, ws.max_row + 1):
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(r_idx, c_idx)
            c.border = border
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if c_idx == 8 and c.value in fills:
                c.fill = fills[c.value]

    ws.freeze_panes = "B2"
    for i, w in enumerate([32, 24, 18, 28, 24, 20, 22, 30, 42], 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    out_xlsx = REPORTS_DIR / "23_phase9_final_readiness_matrix.xlsx"
    wb.save(out_xlsx)
    print("Wrote", out_xlsx)


def main():
    write_reports()
    build_final_readiness_excel()
    print("All Phase 9.9 reports and readiness matrix generated!")


if __name__ == "__main__":
    main()

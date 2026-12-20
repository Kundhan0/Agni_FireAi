#!/usr/bin/env python3
"""
Phase 9: Generate the 6 Temporal & Multimodal Research Reports:
- reports/16_CAM13_battery_temporal_analysis.md
- reports/17_CAM14_combustion_temporal_analysis.md
- reports/18_CAM15_thermal_runaway_analysis.md
- reports/19_multimodal_synchronization_report.md
- reports/20_temporal_prediction_feasibility.md
- reports/21_multimodal_model_experiment_plan.md
"""

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
ANALYSIS_DIR = BASE_DIR / "analysis"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

c13 = pd.read_csv(ANALYSIS_DIR / "cam13_audit.csv")
c14 = pd.read_csv(ANALYSIS_DIR / "cam14_audit.csv")
c15 = pd.read_csv(ANALYSIS_DIR / "cam15_audit.csv")
p6 = pd.read_csv(ANALYSIS_DIR / "phase6_cam13_horizon_baselines.csv")
p7 = pd.read_csv(ANALYSIS_DIR / "phase7_cam15_multimodal_fusion.csv")
audit_json = json.loads((ANALYSIS_DIR / "temporal_research_audit.json").read_text())


def main():
    # 16: CAM13 Battery Temporal Analysis
    (REPORTS_DIR / "16_CAM13_battery_temporal_analysis.md").write_text(f"""# Suraksha Phase 8 — CAM13 Battery Thermal Runaway Temporal Analysis

## 1. Experiment Audit (6 Paired MP4 + NIST Calorimetry CSVs)
{c13.to_markdown(index=False)}

## 2. Key Findings
- **Video Acceleration:** All 6 MP4s (`1920x1080`, `30 FPS`) are **heavily accelerated (`49.2x` to `166.2x`)** time-lapse summaries (`12.5s–38.5s` MP4 vs `1,443s–2,077s` sensor logs). They cannot be used for frame-by-frame real-time `1 Hz` video synchronization.
- **Pre-Event vs Post-Event:** `t < 0` in all 6 CSVs is a flat ambient baseline (`pre_hrr_delta_kW` = `-0.079` to `+0.611 kW`).
- **Abuse-Mode Differences:** Open-flame (`OF`: `e01`, `e05`, `e09`) reaches `HRR > 5 kW` in `6–8s`, whereas abuse/overheat (`PU`/`OH`: `e13`, `e17`, `e21`) exhibits a `796s–896s` heating/delay phase before `HRR > 5 kW`.
- **Missing Modalities:** NIST FCD CSVs measure hood HRR, O2, CO2, CO, Radiant Heat Flux, and Ksmoke, **not** cell surface thermocouple temperatures or cell voltage.
- **Visualisation:** `visualisations/temporal_research/01_cam13_battery_temporal_profiles.png`.
""")

    # 17: CAM14 Combustion Temporal Analysis
    (REPORTS_DIR / "17_CAM14_combustion_temporal_analysis.md").write_text(f"""# Suraksha Phase 8 — CAM14 Transient Combustion Temporal Analysis

## 1. Experiment Audit (6 Distinct Materials, Kept Strictly Separate)
{c14.to_markdown(index=False)}

## 2. Key Findings
- **Material Separation:** Storage boxes (`EmptyBox`, `BigBoxShreds`), electrical (`ExtensionCord12awg`), `FRtarp`, `TrashCan`, and `PatioChair` are preserved as distinct `experiment_id` and `material` entities.
- **Video Acceleration:** All 6 MP4s are **`88.5x` to `133.5x` accelerated** (`6.9s–37.6s` MP4s vs `679s–3,332s` tests).
- **Precursor Finding:** `t < 0` is flat ambient baseline (`pre_hrr_delta_kW` = `-0.257` to `+0.176 kW`). No common pre-ignition precursor exists across materials before `t = 0`; `ExtensionCord12awg` peaks at only `0.96 kW` while `BigBoxShreds` reaches `369.26 kW`.
- **Visualisation:** `visualisations/temporal_research/02_cam14_combustion_temporal_profiles.png`.
""")

    # 18: CAM15 Thermal Runaway Analysis
    (REPORTS_DIR / "18_CAM15_thermal_runaway_analysis.md").write_text(f"""# Suraksha Phase 8 — CAM15 Li-ion Thermal Propagation & Thermal Video Analysis

## 1. Experiment Audit (2 Continuous 1-Hour Experiments)
{c15.to_markdown(index=False)}

## 2. Answers to Phase 3 Audit Questions
1. **Radiometric Recoverability:** The `.mp4` files (`Video 2.mp4` Air, `Video 4.mp4` Oil) are **H.264 colorized RGB overlays** (`Auto` scale Ironbow/Rainbow palette + burned-in Fluke OSD text), **NOT** raw radiometric thermal arrays. Because Fluke's `Auto` scale shifts color-to-temperature mapping dynamically as cells cool, raw pixel colors cannot be inverted to calibrated `°C`.
2. **Thermocouple Ground Truth:** `test 1.xlsx` (`20,970` rows, `5 Hz`) and `test 2.xlsx` (`22,265` rows, `5 Hz`) provide 32 calibrated `°C` thermocouple channels with reliable `0.2s` timestamps (`Trigger Time 2023-10-17 13:53:08.901` and `2023-10-16 12:07:27.646`).
3. **Heating Profile & Pre-Runaway:** Both tests start at ambient (`19.94°C` Air, `22.00°C` Oil) and show a **gradual initial heating phase** (`+15°C` at `50.4s` / `106.6s`) followed by **rapid thermal runaway** (`dT/dt` spiking to `~200 °C/s` in Air, `~155 °C/s` in Oil).
4. **Cell-to-Cell Propagation:** Clearly observable in `Test1_Air` (`#2` crosses `60°C` at `57.4s` -> `#3` at `72.0s` -> `#4` at `109.2s` -> `Center` at `113.6s` -> `#1` at `114.8s`, plus secondary runaway waves at `~310s` and `~510s`). In `Test2_Oil`, insulating oil suppresses propagation (`Center` and `#1` stay `<60°C`).
5. **Visualisation:** `visualisations/temporal_research/03_cam15_thermal_propagation_and_dTdt.png`.
""")

    # 19: Multimodal Synchronization Report
    (REPORTS_DIR / "19_multimodal_synchronization_report.md").write_text(f"""# Suraksha Phase 8 — Multimodal Synchronization Report

## 1. Synchronization Audit Across `CAM13`, `CAM14`, and `CAM15`
| Dataset | Video Type | Sensor Type | Synchronizable Frame-by-Frame? | Verified Offset / Notes |
|---|---|---|---|---|
| `CAM13` | `12.5–38.5s` accelerated MP4 (`49x–166x`) | `1 Hz` NIST Calorimetry CSV | **No** (time-lapse highlight only) | Paired at experiment level only; OSD shows `Time From Ignition`. |
| `CAM14` | `6.9–37.6s` accelerated MP4 (`88x–134x`) | `1 Hz` NIST Calorimetry CSV | **No** (time-lapse highlight only) | Paired at experiment level only. |
| `CAM15` | `3600s` real-time `30 FPS` Fluke MP4 | `5 Hz` 32-ch Thermocouple XLSX | **Yes (Wall-Clock Synchronized)** | `Video 2` starts `13:50:00` vs XLSX `13:53:08.901` (`offset = +188.9s`); `Video 4` starts `12:06:34` vs XLSX `12:07:27.646` (`offset = +53.6s`). |

## 2. `CAM15` Late-Fusion Experiment (`Test1_Air` -> `Test2_Oil`)
{p7.to_markdown(index=False)}

**Finding:** Late fusion (`PR-AUC = 0.7385`) yields a modest `+0.0125` PR-AUC gain over Thermocouple-only (`0.7260`), while `Thermal_Overlay_Video_Only` (`PR-AUC = 0.4636`) suffers from Fluke's `Auto` color-scale drift after cooldown (see `visualisations/temporal_research/04_cam15_multimodal_sync_and_fusion.png`).
""")

    # 20: Temporal Prediction Feasibility
    sub_all = p6[p6["scope"] == "all_test_exps"]
    (REPORTS_DIR / "20_temporal_prediction_feasibility.md").write_text(f"""# Suraksha Phase 8 — Temporal Prediction Feasibility Report

## 1. `CAM13` Horizon Evaluation (`H = 5s, 15s, 30s, 60s` Before `HRR > 5 kW`)
Trained on `e01, e05, e09, e13` and tested on unseen `e17, e21` using causal features (`HRR, CO, CO2, Radiant Heat Flux, dHRR/dt, dCO/dt`):
{sub_all.to_markdown(index=False)}

**Scientific Interpretation:**
- At **`H = 5s`**, XGBoost achieves `PR-AUC = 0.7666` (`F1 = 0.6667`) because incipient venting/HRR rises just before crossing `5 kW`.
- At **`H = 15s, 30s, 60s`**, `PR-AUC` collapses to **`0.10–0.20`** across all 5 architectures (RF, XGBoost, GRU, LSTM, Temporal 1D-CNN). Hood calorimetry cannot predict battery runaway `15–60s` in advance because no exhaust signal exists prior to cell venting.

## 2. Final Capability Verdict
| Capability | Status | Evidence Basis |
|---|---|---|
| **Fire detection** | **Supported (Research Training)** | `DS01`, `DS02`, `DS05`, `DS06`, `CAM03` |
| **Fire development modelling** | **Supported (Research)** | `CAM13`, `CAM14`, `DS07` HRR/gas growth curves |
| **Equipment overheating detection** | **Supported (Experimental Prototype)** | `DS15`, `CAM04` FLIR motor, `CAM15` thermocouples |
| **Battery thermal runaway risk estimation** | **Supported (Research Only — 2-test `CAM15` + 6-test `CAM13`)** | `CAM15` `dT/dt` & cell propagation; `CAM13` `5s` venting onset |
| **Verified pre-ignition prediction (`>=15s–60s`)** | **NOT SUPPORTED / NEEDS MORE DATA** | `CAM13` `15–60s` PR-AUC `0.10–0.20`; `CAM15` only `n=2` tests |
""")

    # 21: Multimodal Model Experiment Plan
    (REPORTS_DIR / "21_multimodal_model_experiment_plan.md").write_text("""# Suraksha Phase 8 — Multimodal Model Experiment Plan

## 1. Isolated Research Dataset (`processed/temporal_fire_development/`)
Organized into `normal_operation/` (`2,238` rows), `pre_event/` (`360` rows), `ignition/` (`147` rows), `event_development/` (`6,330` rows), and `post_ignition/` (`21,561` rows), with causal `dT/dt`, `d²T/dt²`, `dHRR/dt`, `dCO/dt`, and spatial `T_center - T_outside` features.

## 2. Recommended Next-Stage Experiments
1. **Thermocouple + Cell Voltage Runaway Risk Model (`CAM15` + `Mendeley` / `NIST` Expansion):** Download remaining `20` NIST `CAM13` tests and pair with internal cell voltage/temperature to test `30–60s` pre-venting warning.
2. **Calibrated Radiometric Thermal + RGB Late Fusion:** Require un-scaled radiometric thermal streams (`.seq`/`.fff` or `16-bit` Kelvin PNGs) so `Auto` palette normalization does not corrupt cooldown predictions.
3. **Production Gate:** Do **not** deploy any pre-ignition or battery runaway model to production until validated across `>= 15` independent multi-cell experiments with calibrated false-alarm-per-hour (`FA/hr`) and missed-event bounds.
""")


if __name__ == "__main__":
    main()
    print("All 6 Phase 9 reports generated!")

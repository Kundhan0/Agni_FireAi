# Suraksha Sensor-Model Training Plan & Framework (Phase 5)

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

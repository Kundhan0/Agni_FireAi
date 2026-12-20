# AGNI-PURVA — Fire Prediction & Pre-Ignition Risk AI

## Scope & Responsibilities
AGNI-PURVA handles all sensor-based modeling (`DS01`–`DS20`):
- Industrial sensor anomaly detection (`pipeline_A_anomaly` — DS14 Isolation Forest)
- Chemical fire vs nuisance classification (`pipeline_B_chemical_fire` — DS05 XGBoost)
- Electrical fault classification (`pipeline_C_electrical_fault` — DS15 Random Forest)
- Pre-ignition research (`pipeline_D_preignition` — DS01)

## Model Readiness Classifications
- **DS05 Chemical Fire Prediction:** `RESEARCH TRAINING`
- **DS01–DS02 Cross-Facility Transfer:** `RESEARCH TRAINING`
- **DS14 Industrial Anomaly Detection:** `EXPERIMENTAL PROTOTYPE ONLY` (not fire prediction)
- **DS15 Electrical Fault Detection:** `EXPERIMENTAL PROTOTYPE ONLY` (not fire prediction)
- **General Pre-Ignition Prediction:** `MORE DATA REQUIRED`

## Known Limitations
- Anomaly detection and electrical fault classification must never be advertised as validated fire prediction.
- General pre-ignition prediction requires independent synchronized pre-ignition sensor datasets.

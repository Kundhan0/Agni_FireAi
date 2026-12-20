# Suraksha Fire Prediction AI — Dataset Suitability & ML Model Mapping

## 1. Model-by-Model Dataset Mapping
| Dataset ID                         | IF                  | RF / XGB            | LSTM / GRU   | 1D CNN    | Autoencoder   | Sensor Fusion   |
|:-----------------------------------|:--------------------|:--------------------|:-------------|:----------|:--------------|:----------------|
| DS01_industrial_hall_fire          | Yes                 | Yes                 | Yes          | Yes       | Yes           | Yes             |
| DS02_en54_distributed_fire         | Yes                 | Yes                 | Yes (v1)     | Yes       | Yes           | Yes             |
| DS03_small_scale_fire              | Limited (small)     | Yes                 | Limited      | Limited   | Limited       | Yes (Val)       |
| DS04_indoor_lab_fire               | No                  | Yes                 | Yes (Val)    | Yes (Val) | No            | Limited         |
| DS05_en5420_chemical_fire_nuisance | No (no normal-only) | Yes                 | Yes          | Yes       | No            | Yes             |
| DS06_nist_tn1947_smoke_alarm       | Limited             | Yes                 | Yes          | Yes       | Limited       | Yes             |
| DS07_nist_fcd_nrc_cabinets         | No                  | Yes                 | Yes          | Yes       | No            | Yes             |
| DS08_iot_smoke_detection           | Yes (with caution)  | Yes (drop CNT/UTC)  | Limited      | Limited   | Limited       | Yes             |
| DS09_sb112_fire_smoke_gas          | Yes (per sensor)    | No (async)          | No (async)   | No        | Limited       | No (async)      |
| DS10_iot_indoor_air_quality        | Baseline only       | No (1 class)        | Limited      | No        | Yes (normal)  | Baseline        |
| DS11_uci_air_quality               | Baseline            | No (1 class)        | Forecasting  | No        | Yes (normal)  | No              |
| DS12_uci_appliances_energy         | Baseline            | Regression          | Yes (normal) | Limited   | Yes (normal)  | Baseline        |
| DS13_uci_gas_sensor_drift_conc     | Yes                 | Yes                 | No (no TS)   | No        | Limited       | Gas-only        |
| DS14_skab_industrial_anomaly       | Yes                 | Yes                 | Yes          | Yes       | Yes           | Yes             |
| DS15_pmsm_inverter_fault           | Yes                 | Yes                 | Yes          | Yes       | Yes           | Yes             |
| DS16_ball_bearing_vibration        | Yes                 | Yes                 | Limited      | Limited   | Yes           | Yes             |
| DS17_uci_ai4i_2020_maintenance     | Yes (tab)           | Yes (tab)           | No (no TS)   | No        | Yes (tab)     | No              |
| DS18_electrical_grid_faults        | Yes (tab)           | Yes (tab)           | No           | No        | Limited       | No              |
| DS19_lora_gas_leakage              | No (tiny)           | No (tiny)           | No           | No        | No            | No              |
| DS20_resisto_fire_sensors          | Yes                 | Limited (no gas/PM) | Limited      | No        | Yes           | No              |
| DS21_itrust_swat_wadi_epic         | Yes (if acquired)   | Yes                 | Yes          | Yes       | Yes           | Yes             |

## 2. Detailed Model Architecture Recommendations
1. **Isolation Forest (Unsupervised Anomaly Baselines):**
   - *Train on Normal:* `DS14` (`anomaly-free`), `DS01`/`DS02` (`Background`), `DS10`, `DS11`, `DS12`, `DS15` (`F0`), `DS16` (`State 1`).
   - *Evaluate Anomaly Sensitivity:* `DS01`, `DS02`, `DS14`, `DS15`, `DS16`, `DS20`.
2. **Random Forest & XGBoost (Tabular Risk Estimation & Fire-vs-Nuisance Classification):**
   - Use `processed/feature_engineered/` (rolling mean, std, `diff1` rates of change).
   - *Fire vs Nuisance vs Normal:* `DS01`, `DS02`, `DS05`, `DS06`, `DS08` (drop `CNT`/`UTC`).
   - *Equipment & Electrical Faults:* `DS14`, `DS15`, `DS16`, `DS17` (synthetic baseline only), `DS18` (simulated baseline only).
3. **LSTM & GRU (Time-Series Sequence Modeling & Early Warning):**
   - Use `processed/resampled/` and continuous per-experiment sequences from `DS01`, `DS02` (v1), `DS04`, `DS05`, `DS06` (`-60s..+`), `DS07` (`-175s..+`), `DS14`, `DS15`.
   - *Do NOT use:* `DS13`, `DS17`, `DS18` (non-sequential or batch-aggregated), `DS09` (asynchronous single-sensor streams).
4. **1D CNN (Multi-Channel Sensor Sequence Analysis):**
   - Ideal for fixed-window `1 Hz–10 Hz` multi-channel waveforms: `DS05` (8 MOX + CO + CO2 + PID), `DS01`/`DS02` (node windows), `DS06` (room smoke/gas/TC), `DS14` (vibration+current), `DS15` (10 Hz inverter currents/temps).
5. **Autoencoders (Normal Industrial Operating Behaviour):**
   - Train strictly on verified normal records (`labels/normal/` or `train` normal slices of `DS01`, `DS02`, `DS10`, `DS11`, `DS12`, `DS14`, `DS15`, `DS16`) to score reconstruction-error drift prior to alarms.
6. **Multi-Sensor Fusion Models:**
   - **Chemical + Particulate + Thermal Fusion:** `DS01` & `DS02` (CO, CO2, H2, VOC, PM, Temp, RH) + `DS06` (CO, CO2, Temp, RH, Optical Obscuration, MIC).
   - **Electromechanical + Thermal Fusion:** `DS14` (Vibration + Current + Voltage + Pressure + Temp) and `DS15` (Current + Voltage + Power + 3x Half-Bridge Temp).

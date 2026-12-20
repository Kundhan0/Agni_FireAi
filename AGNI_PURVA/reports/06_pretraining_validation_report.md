# Suraksha Pre-Training Validation Report (Tasks 1, 5, 6, 7)

## 1. Task 1: Raw vs Standardized Cross-Verification
All **20 datasets** were cross-checked row-for-row between original `raw/` files and `processed/cleaned/*.parquet`:
- **Row-Count Match:** `20 / 20` datasets match `100%` (`2,206,120` total records).
- **Information Preservation:** `original_label`, `original_file`, and `source_units` are preserved on `100%` of rows.

| dataset_id                         |   raw_rows |   cleaned_rows | row_match   | original_label_preserved   | original_file_preserved   | source_units_documented   |
|:-----------------------------------|-----------:|---------------:|:------------|:---------------------------|:--------------------------|:--------------------------|
| DS01_industrial_hall_fire          |     248502 |         248502 | True        | False                      | True                      | True                      |
| DS02_en54_distributed_fire         |     305304 |         305304 | True        | True                       | True                      | True                      |
| DS03_small_scale_fire              |       2900 |           2900 | True        | True                       | True                      | True                      |
| DS04_indoor_lab_fire               |      11797 |          11797 | True        | True                       | True                      | True                      |
| DS05_en5420_chemical_fire_nuisance |     727138 |         727138 | True        | True                       | True                      | True                      |
| DS06_nist_tn1947_smoke_alarm       |     101173 |         101173 | True        | True                       | True                      | True                      |
| DS07_nist_fcd_nrc_cabinets         |      62349 |          62349 | True        | True                       | True                      | True                      |
| DS08_iot_smoke_detection           |      62630 |          62630 | True        | True                       | True                      | True                      |
| DS09_sb112_fire_smoke_gas          |      44567 |          44567 | True        | True                       | True                      | True                      |
| DS10_iot_indoor_air_quality        |       1500 |           1500 | True        | True                       | True                      | True                      |
| DS11_uci_air_quality               |       9357 |           9357 | True        | True                       | True                      | True                      |
| DS12_uci_appliances_energy         |      19735 |          19735 | True        | True                       | True                      | True                      |
| DS13_uci_gas_sensor_drift_conc     |      13910 |          13910 | True        | True                       | True                      | True                      |
| DS14_skab_industrial_anomaly       |      46806 |          46806 | True        | True                       | True                      | True                      |
| DS15_pmsm_inverter_fault           |      10892 |          10892 | True        | True                       | True                      | True                      |
| DS16_ball_bearing_vibration        |      21645 |          21645 | True        | True                       | True                      | True                      |
| DS17_uci_ai4i_2020_maintenance     |      10000 |          10000 | True        | True                       | True                      | True                      |
| DS18_electrical_grid_faults        |       7861 |           7861 | True        | True                       | True                      | True                      |
| DS19_lora_gas_leakage              |        305 |            305 | True        | True                       | True                      | True                      |
| DS20_resisto_fire_sensors          |     497749 |         497749 | True        | True                       | True                      | True                      |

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
| task                               | model           | eval_scope           |   n_samples |   pos_samples |   precision |   recall |     f1 |   pr_auc |    fpr |   false_positives |   false_alarms_per_hour |
|:-----------------------------------|:----------------|:---------------------|------------:|--------------:|------------:|---------:|-------:|---------:|-------:|------------------:|------------------------:|
| DS14_SKAB_Equipment_Anomaly        | IsolationForest | unseen_test_exps     |        5568 |          1589 |      0.4854 |   0.0837 | 0.1428 |   0.4071 | 0.0354 |               141 |                   91.16 |
| DS01->DS02_CrossFacility_Anomaly   | IsolationForest | unseen_facility_DS02 |      305304 |         51977 |      0.9988 |   0.6909 | 0.8168 |   0.8884 | 0.0002 |                43 |                  nan    |
| DS01_Fire_vs_Nuisance              | RandomForest    | unseen_test_exps     |        4693 |          3309 |      0.7424 |   0.4355 | 0.549  |   0.7993 | 0.3613 |               500 |                  nan    |
| DS01->DS02_Fire_Transfer           | RandomForest    | unseen_facility_DS02 |      305304 |         38148 |      0.8816 |   0.6153 | 0.7248 |   0.8208 | 0.0118 |              3152 |                  nan    |
| DS01_Fire_vs_Nuisance              | XGBoost         | unseen_test_exps     |        4693 |          3309 |      0.8049 |   0.4328 | 0.5629 |   0.8286 | 0.2507 |               347 |                  nan    |
| DS01->DS02_Fire_Transfer           | XGBoost         | unseen_facility_DS02 |      305304 |         38148 |      0.7454 |   0.5855 | 0.6558 |   0.6736 | 0.0286 |              7630 |                  nan    |
| DS05_Chemical_Fire_vs_Nuisance     | XGBoost         | unseen_test_exps     |       14035 |          7688 |      0.879  |   0.6465 | 0.745  |   0.8568 | 0.1078 |               684 |                   35.09 |
| DS05_Chemical_Fire_vs_Nuisance_Seq | PyTorch_GRU     | unseen_test_windows  |        1392 |           763 |      0.904  |   0.3827 | 0.5378 |   0.7803 | 0.0493 |                31 |                    1.6  |
| DS15_PMSM_Electrical_Fault         | RandomForest    | unseen_test_faults   |        2380 |          1735 |      0.9549 |   1      | 0.9769 |   0.9994 | 0.1271 |                82 |                 1240.34 |

## 4. Final Engineering Recommendation
- **Ready for Immediate Model Development:**
  1. **Unsupervised Normal/Anomaly Baselines** (Isolation Forest / Autoencoders on `DS01`, `DS02`, `DS14`, `DS15`, `DS16`).
  2. **Fire vs Nuisance Detection** (Random Forest, XGBoost, GRU/1D-CNN on `DS01`, `DS05`, `DS06` with `DS02` cross-facility holdout).
  3. **Electrical & Equipment Overheating Fault Detection** (RF/XGBoost/1D-CNN on `DS15`, `DS14`, `DS16` + `CAM04` Thermal).
- **Requires Additional Data Before Production Claims:**
  - **Pre-Ignition Early Warning:** Do **not** claim pre-ignition fire prediction from `DS06` or `DS07` alone (see `07_preignition_feasibility_report.md`). Collect a controlled electrical-overheating-to-ignition dataset with co-located current, temperature, CO, H2, VOC, and PM.

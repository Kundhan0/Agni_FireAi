# Suraksha Fire Prediction AI — Train / Validation / Test Split Documentation

## 1. Zero-Leakage Separation Policy
- **Rule:** Complete experiments, sessions, and facilities are kept disjoint across `train`, `val`, and `test`. Rows from the same fire, nuisance, or fault experiment are **never** randomly distributed across splits.
- **Normalization Fit Isolation:** In `processed/normalized/`, z-score mean and standard deviation are computed strictly on `train` rows and applied to `val` and `test`.
- **Single-Session Baselines (`DS10`, `DS11`, `DS12`) & Monolithic Normal Classes (`DS02_Background`, `DS15_F0`, `DS16_State1`, `DS18_0000`):** Split into contiguous chronological blocks (`70%` train / `15%` val / `15%` test) so validation/test sets retain normal false-positive benchmarks without row shuffling.
- **Cross-Facility Independent Validation & Holdout Test (`validation/`):**
  - `validation/validation_datasets/`: `DS03` (Small-Scale Chamber) & `DS04` (Indoor Lab Fire).
  - `validation/independent_test_datasets/`: `DS02` (EN54 Test Room, completely independent facility from `DS01` Industrial Hall) & `DS06` (NIST UL 217 Room Tests).

## 2. Full Split Manifest (`processed/train_test_splits/split_manifest.csv`)
| dataset_id                         | split   | method                                                  |   rows |   experiments |   fire_rows |   nuisance_rows |   fault_rows |   normal_rows |
|:-----------------------------------|:--------|:--------------------------------------------------------|-------:|--------------:|------------:|----------------:|-------------:|--------------:|
| DS01_industrial_hall_fire          | train   | stratified_experiment_disjoint                          | 236750 |            26 |       20527 |            8925 |         3346 |        207298 |
| DS01_industrial_hall_fire          | val     | stratified_experiment_disjoint                          |   7059 |             4 |        3685 |            3374 |            0 |             0 |
| DS01_industrial_hall_fire          | test    | stratified_experiment_disjoint                          |   4693 |             4 |        3309 |            1384 |            0 |             0 |
| DS02_en54_distributed_fire         | train   | stratified_experiment_disjoint_plus_contiguous_baseline | 199828 |             4 |       19330 |            3170 |            0 |        177328 |
| DS02_en54_distributed_fire         | val     | stratified_experiment_disjoint_plus_contiguous_baseline |  56680 |             3 |        9605 |            9076 |            0 |         37999 |
| DS02_en54_distributed_fire         | test    | stratified_experiment_disjoint_plus_contiguous_baseline |  48796 |             3 |        9213 |            1583 |            0 |         38000 |
| DS03_small_scale_fire              | train   | stratified_experiment_disjoint_plus_contiguous_baseline |   2160 |            24 |        1040 |             267 |            0 |           853 |
| DS03_small_scale_fire              | val     | stratified_experiment_disjoint_plus_contiguous_baseline |    367 |             5 |         138 |              46 |            0 |           183 |
| DS03_small_scale_fire              | test    | stratified_experiment_disjoint_plus_contiguous_baseline |    373 |             5 |         150 |              40 |            0 |           183 |
| DS04_indoor_lab_fire               | train   | stratified_experiment_disjoint                          |   8117 |             6 |        7604 |               0 |         4114 |           513 |
| DS04_indoor_lab_fire               | val     | stratified_experiment_disjoint                          |    991 |             1 |         977 |               0 |          991 |            14 |
| DS04_indoor_lab_fire               | test    | stratified_experiment_disjoint                          |   2689 |             1 |         385 |               0 |         2689 |          2304 |
| DS05_en5420_chemical_fire_nuisance | train   | stratified_experiment_disjoint                          | 557023 |            72 |      296733 |          260290 |       125042 |             0 |
| DS05_en5420_chemical_fire_nuisance | val     | stratified_experiment_disjoint                          |  99942 |            13 |       66511 |           33431 |         1302 |             0 |
| DS05_en5420_chemical_fire_nuisance | test    | stratified_experiment_disjoint                          |  70173 |            13 |       38440 |           31733 |        10811 |             0 |
| DS06_nist_tn1947_smoke_alarm       | train   | stratified_experiment_disjoint                          |  74026 |            66 |       30357 |           39711 |            0 |          3958 |
| DS06_nist_tn1947_smoke_alarm       | val     | stratified_experiment_disjoint                          |  13732 |            12 |        5584 |            7439 |            0 |           709 |
| DS06_nist_tn1947_smoke_alarm       | test    | stratified_experiment_disjoint                          |  13415 |            12 |        5547 |            7148 |            0 |           720 |
| DS07_nist_fcd_nrc_cabinets         | train   | stratified_experiment_disjoint                          |  45206 |            22 |       39191 |               0 |        39191 |          6015 |
| DS07_nist_fcd_nrc_cabinets         | val     | stratified_experiment_disjoint                          |   6048 |             4 |        5141 |               0 |         5141 |           907 |
| DS07_nist_fcd_nrc_cabinets         | test    | stratified_experiment_disjoint                          |  11095 |             4 |       10211 |               0 |        10211 |           884 |
| DS08_iot_smoke_detection           | train   | stratified_experiment_disjoint                          |  49988 |             2 |       43632 |               0 |            0 |          6356 |
| DS08_iot_smoke_detection           | val     | stratified_experiment_disjoint                          |   6898 |             1 |        1123 |               0 |            0 |          5775 |
| DS08_iot_smoke_detection           | test    | stratified_experiment_disjoint                          |   5744 |             1 |           2 |               0 |            0 |          5742 |
| DS09_sb112_fire_smoke_gas          | train   | stratified_experiment_disjoint                          |  30806 |            14 |          21 |               0 |            0 |         30749 |
| DS09_sb112_fire_smoke_gas          | val     | stratified_experiment_disjoint                          |   9284 |             3 |           1 |               0 |            0 |          9283 |
| DS09_sb112_fire_smoke_gas          | test    | stratified_experiment_disjoint                          |   4477 |             3 |           5 |               0 |            0 |          4443 |
| DS10_iot_indoor_air_quality        | train   | chronological_block_single_session                      |   1050 |             1 |           0 |               0 |            0 |          1050 |
| DS10_iot_indoor_air_quality        | val     | chronological_block_single_session                      |    225 |             1 |           0 |               0 |            0 |           225 |
| DS10_iot_indoor_air_quality        | test    | chronological_block_single_session                      |    225 |             1 |           0 |               0 |            0 |           225 |
| DS11_uci_air_quality               | train   | chronological_block_single_session                      |   6549 |             1 |           0 |               0 |            0 |          6549 |
| DS11_uci_air_quality               | val     | chronological_block_single_session                      |   1404 |             1 |           0 |               0 |            0 |          1404 |
| DS11_uci_air_quality               | test    | chronological_block_single_session                      |   1404 |             1 |           0 |               0 |            0 |          1404 |
| DS12_uci_appliances_energy         | train   | chronological_block_single_session                      |  13814 |             1 |           0 |               0 |            0 |         13814 |
| DS12_uci_appliances_energy         | val     | chronological_block_single_session                      |   2960 |             1 |           0 |               0 |            0 |          2960 |
| DS12_uci_appliances_energy         | test    | chronological_block_single_session                      |   2961 |             1 |           0 |               0 |            0 |          2961 |
| DS13_uci_gas_sensor_drift_conc     | train   | stratified_experiment_disjoint                          |  11413 |             8 |           0 |            4363 |            0 |             0 |
| DS13_uci_gas_sensor_drift_conc     | val     | stratified_experiment_disjoint                          |    197 |             1 |           0 |              91 |            0 |             0 |
| DS13_uci_gas_sensor_drift_conc     | test    | stratified_experiment_disjoint                          |   2300 |             1 |           0 |            1120 |            0 |             0 |
| DS14_skab_industrial_anomaly       | train   | stratified_experiment_disjoint_plus_contiguous_baseline |  34486 |            26 |           0 |               0 |         9574 |         24912 |
| DS14_skab_industrial_anomaly       | val     | stratified_experiment_disjoint_plus_contiguous_baseline |   6752 |             6 |           0 |               0 |         1904 |          4848 |
| DS14_skab_industrial_anomaly       | test    | stratified_experiment_disjoint_plus_contiguous_baseline |   5568 |             5 |           0 |               0 |         1589 |          3979 |
| DS15_pmsm_inverter_fault           | train   | stratified_experiment_disjoint_plus_contiguous_baseline |   7014 |             7 |           0 |               0 |         4008 |          3006 |
| DS15_pmsm_inverter_fault           | val     | stratified_experiment_disjoint_plus_contiguous_baseline |   1498 |             2 |           0 |               0 |          854 |           644 |
| DS15_pmsm_inverter_fault           | test    | stratified_experiment_disjoint_plus_contiguous_baseline |   2380 |             2 |           0 |               0 |         1735 |           645 |
| DS16_ball_bearing_vibration        | train   | stratified_experiment_disjoint_plus_contiguous_baseline |  18991 |             6 |           0 |               0 |        16686 |          2305 |
| DS16_ball_bearing_vibration        | val     | stratified_experiment_disjoint_plus_contiguous_baseline |    494 |             1 |           0 |               0 |            0 |           494 |
| DS16_ball_bearing_vibration        | test    | stratified_experiment_disjoint_plus_contiguous_baseline |   2160 |             2 |           0 |               0 |         1665 |           495 |
| DS17_uci_ai4i_2020_maintenance     | train   | stratified_experiment_disjoint                          |   1003 |             1 |           0 |               0 |           21 |           982 |
| DS17_uci_ai4i_2020_maintenance     | val     | stratified_experiment_disjoint                          |   6000 |             1 |           0 |               0 |          235 |          5765 |
| DS17_uci_ai4i_2020_maintenance     | test    | stratified_experiment_disjoint                          |   2997 |             1 |           0 |               0 |           83 |          2914 |
| DS18_electrical_grid_faults        | train   | stratified_experiment_disjoint_plus_contiguous_baseline |   4884 |             4 |           0 |               0 |         3229 |          1655 |
| DS18_electrical_grid_faults        | val     | stratified_experiment_disjoint_plus_contiguous_baseline |   1489 |             2 |           0 |               0 |         1134 |           355 |
| DS18_electrical_grid_faults        | test    | stratified_experiment_disjoint_plus_contiguous_baseline |   1488 |             2 |           0 |               0 |         1133 |           355 |
| DS19_lora_gas_leakage              | train   | stratified_experiment_disjoint                          |     49 |             1 |           0 |               0 |            0 |            20 |
| DS19_lora_gas_leakage              | test    | stratified_experiment_disjoint                          |    256 |             1 |           0 |               0 |            0 |           256 |
| DS20_resisto_fire_sensors          | train   | stratified_experiment_disjoint_plus_contiguous_baseline | 221763 |             2 |         398 |               0 |            0 |        221362 |
| DS20_resisto_fire_sensors          | val     | stratified_experiment_disjoint_plus_contiguous_baseline | 165066 |             2 |         430 |               0 |            0 |        164636 |
| DS20_resisto_fire_sensors          | test    | stratified_experiment_disjoint_plus_contiguous_baseline | 110920 |             2 |         128 |               0 |            0 |        110791 |

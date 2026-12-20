# Suraksha Phase 8 — Temporal Prediction Feasibility Report

## 1. `CAM13` Horizon Evaluation (`H = 5s, 15s, 30s, 60s` Before `HRR > 5 kW`)
Trained on `e01, e05, e09, e13` and tested on unseen `e17, e21` using causal features (`HRR, CO, CO2, Radiant Heat Flux, dHRR/dt, dCO/dt`):
|   horizon_s | model          | scope         |   precision |   recall |     f1 |   pr_auc |   pos_rate |
|------------:|:---------------|:--------------|------------:|---------:|-------:|---------:|-----------:|
|           5 | RandomForest   | all_test_exps |      1      |   0.4167 | 0.5882 |   0.755  |     0.0059 |
|           5 | XGBoost        | all_test_exps |      1      |   0.5    | 0.6667 |   0.7666 |     0.0059 |
|           5 | GRU            | all_test_exps |      0.1951 |   0.6667 | 0.3019 |   0.6542 |     0.006  |
|           5 | LSTM           | all_test_exps |      1      |   0.5    | 0.6667 |   0.662  |     0.006  |
|           5 | Temporal_1DCNN | all_test_exps |      0.0105 |   0.75   | 0.0207 |   0.4518 |     0.006  |
|          15 | RandomForest   | all_test_exps |      0.4286 |   0.0938 | 0.1538 |   0.146  |     0.0158 |
|          15 | XGBoost        | all_test_exps |      0.1    |   0.0625 | 0.0769 |   0.1438 |     0.0158 |
|          15 | GRU            | all_test_exps |      0.0309 |   0.5625 | 0.0585 |   0.1996 |     0.0159 |
|          15 | LSTM           | all_test_exps |      0.0247 |   0.25   | 0.0449 |   0.1806 |     0.0159 |
|          15 | Temporal_1DCNN | all_test_exps |      0.0194 |   0.5938 | 0.0376 |   0.1864 |     0.0159 |
|          30 | RandomForest   | all_test_exps |      0.25   |   0.0323 | 0.0571 |   0.1032 |     0.0306 |
|          30 | XGBoost        | all_test_exps |      0.3077 |   0.0645 | 0.1067 |   0.1006 |     0.0306 |
|          30 | GRU            | all_test_exps |      0.0487 |   0.5323 | 0.0893 |   0.1171 |     0.0309 |
|          30 | LSTM           | all_test_exps |      0.0651 |   0.5    | 0.1152 |   0.0969 |     0.0309 |
|          30 | Temporal_1DCNN | all_test_exps |      0.0516 |   0.5323 | 0.0942 |   0.129  |     0.0309 |
|          60 | RandomForest   | all_test_exps |      0.0609 |   0.0574 | 0.0591 |   0.0789 |     0.0602 |
|          60 | XGBoost        | all_test_exps |      0.0615 |   0.1639 | 0.0895 |   0.1061 |     0.0602 |
|          60 | GRU            | all_test_exps |      0.068  |   0.5164 | 0.1202 |   0.1322 |     0.0608 |
|          60 | LSTM           | all_test_exps |      0.077  |   0.5164 | 0.134  |   0.1226 |     0.0608 |
|          60 | Temporal_1DCNN | all_test_exps |      0.0721 |   0.5164 | 0.1265 |   0.1511 |     0.0608 |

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

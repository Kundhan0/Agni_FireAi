# Suraksha False-Alarm & Event-Level Evaluation Report (Phase 2 & 6)

## 1. How Original `FA/hr` Was Computed & Why It Was High
- **`DS14` SKAB (`91.16` initial -> `669.83` raw `thr=0.0`):** Point-wise 1 Hz Isolation Forest on noisy vibration/current triggers isolated single-second spikes across `1.547` test hours.
- **`DS05` XGBoost (`35.09` initial):** Evaluated at stride-5 point resolution (`14,035` samples) with uncalibrated `thr=0.5` instead of window-level confirmation.
- **`DS15` Random Forest (`1240.34 FA/hr`):** `82` false positives on `645` normal `10 Hz` rows (`0.066` hours) due to unsmoothed point-wise scoring.

## 2. `DS14` SKAB False-Alarm Mitigation Ablation (Unseen Test Experiments)
| dataset   | config                                   |    n |   pos |   tp |   fp |   tn |   fn |   precision |   recall |     f1 |   pr_auc |    fpr |   fa_per_hr | f1_ci95          | pr_auc_ci95      |   total_pos_events |   missed_events |   median_delay_s |
|:----------|:-----------------------------------------|-----:|------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|---------:|-------:|------------:|:-----------------|:-----------------|-------------------:|----------------:|-----------------:|
| DS14_SKAB | Raw_Pointwise_Default(0.0)               | 5568 |  1589 |  790 | 1036 | 2943 |  799 |      0.4326 |   0.4972 | 0.4627 |   0.4071 | 0.2604 |      669.83 | [0.4416, 0.4823] | [0.3846, 0.4282] |                  4 |               0 |              0.5 |
| DS14_SKAB | Val_Tuned_Pointwise                      | 5568 |  1589 | 1126 | 2012 | 1967 |  463 |      0.3588 |   0.7086 | 0.4764 |   0.4071 | 0.5057 |     1300.86 | [0.4595, 0.4925] | [0.3846, 0.4282] |                  4 |               0 |              0.5 |
| DS14_SKAB | Val_Tuned+Smooth5s+Consec3               | 5568 |  1589 | 1025 | 1874 | 2105 |  564 |      0.3536 |   0.6451 | 0.4568 |   0.4071 | 0.471  |     1211.64 | [0.4401, 0.4738] | [0.3846, 0.4282] |                  4 |               0 |              1.5 |
| DS14_SKAB | Val_Tuned+Smooth10s+Consec5+Hyst+Cool30s | 5568 |  1589 |  869 | 1135 | 2844 |  720 |      0.4336 |   0.5469 | 0.4837 |   0.4071 | 0.2852 |      733.84 | [0.4641, 0.4993] | [0.3846, 0.4282] |                  4 |               0 |             12   |

**Finding:** Temporal smoothing (`10s`), consecutive confirmation (`5 steps`), hysteresis (`0.85x`), and cooldown (`30s`) detect **`4 / 4` (`0` missed events)** with `12.0s` median delay, **but FPR remains `28.52%` (`733.84 FA/hr`)** because `DS14` Isolation Forest has low baseline separability (`PR-AUC = 0.4071`) on unseen valve/pump operating regimes. Unsupervised IF alone on `DS14` is **not** ready for low-false-alarm deployment.

## 3. `DS05` Chemical Fire vs. Nuisance Alarm Logic (`8.23` Test Hours)
- `XGBoost_WindowStats_12f` + `Val_Tuned + Consec2 + Cool3` reduces false alarms from `3.40` to **`1.58 FA/hr`** (`FPR = 2.05%`, `PR-AUC = 0.8745`), with `2` missed slow-smoldering windows (`5` false-alarm episodes).
- `PyTorch_GRU_Seq10` + `Consec2 + Cool3` achieves **`0` missed events** at **`4.01 FA/hr`** (`FPR = 5.21%`, `PR-AUC = 0.8001`).

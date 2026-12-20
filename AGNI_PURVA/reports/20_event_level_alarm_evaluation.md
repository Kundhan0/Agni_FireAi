# Suraksha Phase 9.5 — Event-Level Alarm Evaluation Report

## 1. `DS05` Chemical Fire vs Nuisance (`8.23` Test Hours, Rate-Corrected `1 Hz` / `10 Hz`)
| model                   | mode                    |   thr |    n |   pos |   tp |   fp |   tn |   fn |   precision |   recall |     f1 |   pr_auc |    fpr |   fa_per_hr | f1_ci95          | pr_auc_ci95      |   missed_events |   false_alarm_episodes |
|:------------------------|:------------------------|------:|-----:|------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|---------:|-------:|------------:|:-----------------|:-----------------|----------------:|-----------------------:|
| XGBoost_Instant_3f      | Val_Tuned_Window        | 0.625 | 1401 |   767 |  451 |   33 |  601 |  316 |      0.9318 |   0.588  | 0.721  |   0.8742 | 0.0521 |        4.01 | [0.6916, 0.7481] | [0.8517, 0.8956] |             nan |                    nan |
| XGBoost_Instant_3f      | Val_Tuned+Consec2+Cool3 | 0.625 | 1401 |   767 |  406 |   19 |  615 |  361 |      0.9553 |   0.5293 | 0.6812 |   0.8742 | 0.03   |        2.31 | [0.652, 0.7111]  | [0.8517, 0.8956] |               1 |                      3 |
| XGBoost_WindowStats_12f | Val_Tuned_Window        | 0.85  | 1401 |   767 |  273 |   28 |  606 |  494 |      0.907  |   0.3559 | 0.5112 |   0.8745 | 0.0442 |        3.4  | [0.4786, 0.5512] | [0.8499, 0.8953] |             nan |                    nan |
| XGBoost_WindowStats_12f | Val_Tuned+Consec2+Cool3 | 0.85  | 1401 |   767 |  244 |   13 |  621 |  523 |      0.9494 |   0.3181 | 0.4766 |   0.8745 | 0.0205 |        1.58 | [0.4425, 0.5171] | [0.8499, 0.8953] |               2 |                      5 |
| PyTorch_GRU_Seq10       | Val_Tuned_Window        | 0.35  | 1401 |   767 |  375 |   37 |  597 |  392 |      0.9102 |   0.4889 | 0.6361 |   0.8001 | 0.0584 |        4.49 | [0.6019, 0.6684] | [0.7728, 0.8257] |             nan |                    nan |
| PyTorch_GRU_Seq10       | Val_Tuned+Consec2+Cool3 | 0.35  | 1401 |   767 |  363 |   33 |  601 |  404 |      0.9167 |   0.4733 | 0.6242 |   0.8001 | 0.0521 |        4.01 | [0.5899, 0.6576] | [0.7728, 0.8257] |               0 |                      4 |

## 2. `DS14` SKAB Industrial Anomaly (`1.55` Test Hours, `1 Hz`)
| dataset   | config                                   |    n |   pos |   tp |   fp |   tn |   fn |   precision |   recall |     f1 |   pr_auc |    fpr |   fa_per_hr | f1_ci95          | pr_auc_ci95      |   total_pos_events |   missed_events |   median_delay_s |
|:----------|:-----------------------------------------|-----:|------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|---------:|-------:|------------:|:-----------------|:-----------------|-------------------:|----------------:|-----------------:|
| DS14_SKAB | Raw_Pointwise_Default(0.0)               | 5568 |  1589 |  790 | 1036 | 2943 |  799 |      0.4326 |   0.4972 | 0.4627 |   0.4071 | 0.2604 |      669.83 | [0.4416, 0.4823] | [0.3846, 0.4282] |                  4 |               0 |              0.5 |
| DS14_SKAB | Val_Tuned_Pointwise                      | 5568 |  1589 | 1126 | 2012 | 1967 |  463 |      0.3588 |   0.7086 | 0.4764 |   0.4071 | 0.5057 |     1300.86 | [0.4595, 0.4925] | [0.3846, 0.4282] |                  4 |               0 |              0.5 |
| DS14_SKAB | Val_Tuned+Smooth5s+Consec3               | 5568 |  1589 | 1025 | 1874 | 2105 |  564 |      0.3536 |   0.6451 | 0.4568 |   0.4071 | 0.471  |     1211.64 | [0.4401, 0.4738] | [0.3846, 0.4282] |                  4 |               0 |              1.5 |
| DS14_SKAB | Val_Tuned+Smooth10s+Consec5+Hyst+Cool30s | 5568 |  1589 |  869 | 1135 | 2844 |  720 |      0.4336 |   0.5469 | 0.4837 |   0.4071 | 0.2852 |      733.84 | [0.4641, 0.4993] | [0.3846, 0.4282] |                  4 |               0 |             12   |

## 3. Summary
- **Consecutive confirmation (`Consec2`) + Cooldown (`Cool3`)** on `DS05` `XGBoost_WindowStats_12f` reduces false alarms from `3.40` to **`1.58 FA/hr`** (`FPR = 2.05%`), with `2` missed slow-smoldering windows; `PyTorch_GRU_Seq10` achieves `0` missed events at `4.01 FA/hr`.
- On `DS14`, smoothing + hysteresis + cooldown detects `4 / 4` events (`12.0s` delay) but cannot reduce `FA/hr` below `733.84` due to low regime-transfer separability.

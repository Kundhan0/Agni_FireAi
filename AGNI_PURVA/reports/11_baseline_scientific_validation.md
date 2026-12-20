# Suraksha Baseline Scientific Validation Report (Phases 1, 3, 4)

## 1. Phase 1: Scientific Audit of `scripts/08_run_baseline_tests.py`
1. **Experiment-Level Separation:** Confirmed `0` shared fire, nuisance, or fault experiments across `train`/`val`/`test` for `DS01`, `DS05`, `DS06`, `DS07`, `DS08`, `DS14`, `DS15`. Monolithic normal baselines (`DS02_Background`, `DS14_anomaly-free`, `DS15_F0`) are split into contiguous chronological blocks.
2. **Threshold Selection Gap Found:** `08_run_baseline_tests.py` did **not** use `ml_split == 'val'` for threshold tuning; it used hardcoded defaults (`0.5` for RF/XGB/GRU and `contamination=0.05/0.02` for IF). Corrected in Phase 2/3/5 pipelines.
3. **`DS01` `original_label` Nulls Root Cause:** `1,790` rows in `DS01` had `original_label = NaN` because `progress_label` was `NaN` in raw CSV and pandas string concatenation propagated `NaN`. Core labels (`event_type`, `fire_label`, `anomaly_label`) remain `100%` intact.
4. **Evaluation Granularity & `DS05` Sampling-Rate Correction:** `08_run_baseline_tests.py` assumed `1 Hz` for all `DS05` rows (`len(te)*5/3600`), whereas `Small Scale` experiments are `10 Hz`. Corrected per-experiment duration calculation yields `8.23 hours` across `1,401` 10-step windows in `test`.
5. **Preprocessing Isolation:** Imputer and StandardScaler were fitted strictly on `train` splits; `CNT`, `UTC`, `experiment_id`, and `timestamp` were excluded from all feature matrices.

## 2. Phase 3: Fair `DS05` XGBoost vs. PyTorch GRU Ablation
Under identical `10-step` windows, identical `train`/`val`/`test` splits, identical `scale_pos_weight`, validation-tuned thresholds, and exact sampling-rate duration:
| model                   | mode                    |   thr |    n |   pos |   tp |   fp |   tn |   fn |   precision |   recall |     f1 |   pr_auc |    fpr |   fa_per_hr | f1_ci95          | pr_auc_ci95      |   missed_events |   false_alarm_episodes |
|:------------------------|:------------------------|------:|-----:|------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|---------:|-------:|------------:|:-----------------|:-----------------|----------------:|-----------------------:|
| XGBoost_Instant_3f      | Val_Tuned_Window        | 0.625 | 1401 |   767 |  451 |   33 |  601 |  316 |      0.9318 |   0.588  | 0.721  |   0.8742 | 0.0521 |        4.01 | [0.6916, 0.7481] | [0.8517, 0.8956] |             nan |                    nan |
| XGBoost_Instant_3f      | Val_Tuned+Consec2+Cool3 | 0.625 | 1401 |   767 |  406 |   19 |  615 |  361 |      0.9553 |   0.5293 | 0.6812 |   0.8742 | 0.03   |        2.31 | [0.652, 0.7111]  | [0.8517, 0.8956] |               1 |                      3 |
| XGBoost_WindowStats_12f | Val_Tuned_Window        | 0.85  | 1401 |   767 |  273 |   28 |  606 |  494 |      0.907  |   0.3559 | 0.5112 |   0.8745 | 0.0442 |        3.4  | [0.4786, 0.5512] | [0.8499, 0.8953] |             nan |                    nan |
| XGBoost_WindowStats_12f | Val_Tuned+Consec2+Cool3 | 0.85  | 1401 |   767 |  244 |   13 |  621 |  523 |      0.9494 |   0.3181 | 0.4766 |   0.8745 | 0.0205 |        1.58 | [0.4425, 0.5171] | [0.8499, 0.8953] |               2 |                      5 |
| PyTorch_GRU_Seq10       | Val_Tuned_Window        | 0.35  | 1401 |   767 |  375 |   37 |  597 |  392 |      0.9102 |   0.4889 | 0.6361 |   0.8001 | 0.0584 |        4.49 | [0.6019, 0.6684] | [0.7728, 0.8257] |             nan |                    nan |
| PyTorch_GRU_Seq10       | Val_Tuned+Consec2+Cool3 | 0.35  | 1401 |   767 |  363 |   33 |  601 |  404 |      0.9167 |   0.4733 | 0.6242 |   0.8001 | 0.0521 |        4.01 | [0.5899, 0.6576] | [0.7728, 0.8257] |               0 |                      4 |

**Scientific Conclusion:** A basic 1-layer PyTorch GRU (`PR-AUC = 0.8001`, `95% CI [0.7728, 0.8257]`) **does NOT outperform** XGBoost (`PR-AUC = 0.8745`, `95% CI [0.8499, 0.8953]`). The earlier `35.09` vs `1.60 FA/hr` difference in `08_run_baseline_tests.py` was an evaluation-unit artifact (14,035 stride-5 points vs 1,392 coarse windows) paired with lower GRU recall (`0.3827` vs `0.6465`).

## 3. Phase 4: `DS15` Electrical Fault Investigation (`F1 = 0.9769`)
- **Classification Scope:** Strictly **electrical equipment fault detection** (3-phase MOSFET inverter rig), **NOT fire prediction**.
- **Split Class Distribution:** `train` = `F0 (3,006), F1–F5, F8`; `val` = `F0 (644), F6 (854)`; `test` = `F0 (645), F7 (1,735)`.
- **Feature Importance:** `{'temperature': 0.9038, 'current': 0.0256, 'voltage': 0.0236, 'power': 0.0469}` — **`temperature` accounts for `90.38%`** of split importance because `F7` (`HB2_OVER_TEMP`) and `F8` (`HB3_OVER_TEMP`) are thermal-overheating conditions.
- **Per-Condition Test Performance:** `F7` accuracy = `100.0%`, `F0` (normal) accuracy = `87.29%` (`FPR = 12.71%`, `82` false positives = `1,240.34 FA/hr` at 10 Hz).
- **Generalization Warning:** Because `test` contains only `F7` (overheating) and `F0` (normal), `F1 = 0.9769` does not prove generalization to unseen open-circuit (`F1–F2`) or short-circuit (`F3–F5`) faults under varying motor speeds (rig ran at constant `10 rad/s`).

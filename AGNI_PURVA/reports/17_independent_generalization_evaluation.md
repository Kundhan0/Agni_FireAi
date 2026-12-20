# Suraksha Phase 9.2 & 9.6 — Independent Generalization Evaluation

## 1. Leave-One-Facility-Out, Leave-One-Condition-Out & Leave-One-Regime-Out Results
| eval_type               | experiment                              |      n |   pos |   precision |   recall |     f1 |   pr_auc |   roc_auc |    fpr |   fa_per_hr |
|:------------------------|:----------------------------------------|-------:|------:|------------:|---------:|-------:|---------:|----------:|-------:|------------:|
| Leave-One-Facility-Out  | CrossFacility_DS01_to_DS02              | 305304 | 38148 |      0.6746 |   0.5966 | 0.6332 |   0.6681 |    0.7311 | 0.0411 |      nan    |
| Leave-One-Facility-Out  | CrossFacility_DS02_to_DS01              | 248502 | 27521 |      0.1394 |   0.9097 | 0.2417 |   0.6327 |    0.8211 | 0.6995 |      nan    |
| Leave-One-Facility-Out  | CrossFacility_DS01_to_DS03_SmallChamber |   2900 |  1328 |      0.365  |   0.2462 | 0.2941 |   0.4758 |    0.5139 | 0.362  |      nan    |
| Leave-One-Condition-Out | DS05_Holdout_Electrical_vs_Ethanol      |  15063 |  9131 |      0.7401 |   0.7138 | 0.7267 |   0.8168 |    0.7428 | 0.3859 |      nan    |
| Leave-One-Condition-Out | DS05_Holdout_PVC_vs_BoilingWater        |  10543 |  5038 |      0.7441 |   0.9065 | 0.8173 |   0.9245 |    0.8979 | 0.2854 |      nan    |
| Leave-One-Condition-Out | DS05_Holdout_Beechwood_vs_Cleaning      |   7191 |  3983 |      0.8451 |   0.6781 | 0.7525 |   0.8741 |    0.806  | 0.1543 |      nan    |
| Leave-One-Regime-Out    | DS14_IF_Base_Test_Valve2                |   4312 |  1517 |      0.3748 |   0.2762 | 0.318  |   0.3626 |    0.509  | 0.2501 |      583.58 |
| Leave-One-Regime-Out    | DS14_Supervised_XGB_OpCond_Test_Valve2  |   4312 |  1517 |      0.3458 |   0.5313 | 0.4189 |   0.3458 |    0.4936 | 0.5456 |     1273.19 |

## 2. Scientific Conclusions
- **DS05 Chemical Fire vs Nuisance (`XGBoost`):** Generalizes strongly across unseen fire and nuisance materials (`PR-AUC = 0.8168` on Electrical vs Ethanol, `0.9245` on PVC vs Boiling Water, `0.8741` on Beechwood vs Cleaning Product). Preserved as primary chemical baseline.
- **DS01 ↔ DS02 ↔ DS03 Cross-Facility:** `DS01 -> DS02` achieves `PR-AUC = 0.6681` (`FPR = 4.11%`); `DS02 -> DS01` achieves `ROC-AUC = 0.8211` but `69.95%` FPR at uncalibrated `thr=0.5` due to hall vs EN54 baseline offset; `DS01 -> DS03` (small chamber) drops to `PR-AUC = 0.4758`.
- **DS14 SKAB (`valve2` Unseen Regime) & Phase 9.6 Improvement:** Neither unsupervised Isolation Forest (`PR-AUC = 0.3626`, `583.58 FA/hr`) nor supervised XGBoost with rolling operating-condition features (`PR-AUC = 0.3458`, `1273.19 FA/hr`) generalizes to unseen valve regimes without per-machine calibration.
- **DS15 Electrical Faults:** `test` split contains **only `F0` (normal) and `F7` (overheating)**; open-circuit (`F1–F2`) and short-circuit (`F3–F5`) faults are **absent** from `test`.

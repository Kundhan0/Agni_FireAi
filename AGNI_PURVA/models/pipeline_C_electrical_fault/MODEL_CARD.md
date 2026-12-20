# Model Card: Pipeline C — Electrical Fault Classification (`DS15`)
- **Readiness:** `READY FOR EXPERIMENTAL PROTOTYPE` (Electrical Faults ONLY, NOT Fire Prediction)
- **Intended Use:** Detecting inverter open/short-circuit & overheating faults (`F1–F8` vs `F0`).
- **Limitations:** Constant 10 rad/s bench rig; 12.7% FPR on unseen F0 block; does NOT predict fire.
- **Test Metrics:** {"n_test": 2380, "pos_test": 1735, "precision": 0.9549, "recall": 1.0, "f1": 0.9769, "pr_auc": 0.9994, "roc_auc": 0.9992, "fpr": 0.1271, "false_positives": 82, "false_alarms_per_hour": 1240.34, "brier_score": 0.0267, "f1_ci95": [0.9719, 0.982], "pr_auc_ci95": [0.9981, 1.0]}

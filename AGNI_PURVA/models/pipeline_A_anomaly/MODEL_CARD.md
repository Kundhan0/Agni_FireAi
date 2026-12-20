# Model Card: Pipeline A — Industrial Sensor Anomaly Detection (`DS14`)
- **Readiness:** `READY FOR EXPERIMENTAL PROTOTYPE`
- **Intended Use:** Unsupervised pump/valve/vibration anomaly screening.
- **Limitations:** No fire/gas sensors; high point-wise noise requires >=10s smoothing.
- **Test Metrics:** {"n_test": 5568, "pos_test": 1589, "precision": 0.325, "recall": 0.6646, "f1": 0.4365, "pr_auc": 0.5655, "roc_auc": 0.651, "fpr": 0.5511, "false_positives": 2193, "false_alarms_per_hour": 1417.89, "brier_score": 0.1948, "f1_ci95": [0.4187, 0.4516], "pr_auc_ci95": [0.5454, 0.5911]}

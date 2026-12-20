# Model Card: Temporal Video Analysis (`CAM01` FIRESENSE)
- **Readiness:** `EXPERIMENTAL RESEARCH ONLY`
- **Scope:** Post-ignition fire/smoke vs negative/nuisance video classification (NOT pre-ignition prediction).
- **Results:** {"n_train": 35, "n_val": 7, "n_test": 7, "results": [{"model": "Temporal_Pooled_XGBoost", "val_thr": 0.25, "precision": 0.3333, "recall": 0.6667, "f1": 0.4444, "pr_auc": 0.3873}, {"model": "Temporal_GRU_Sequence", "val_thr": 0.35, "precision": 0.4, "recall": 0.6667, "f1": 0.5, "pr_auc": 0.4206}]}

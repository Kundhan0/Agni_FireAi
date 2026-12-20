# Model Card: Thermal Anomaly ResNet18 (`CAM04`)
- **Readiness:** `EXPERIMENTAL RESEARCH PROTOTYPE`
- **Calibration Note:** Trained on colorized FLIR C5 JPEGs; does NOT perform calibrated radiometric °C regression.
- **Test Metrics:** {"model_name": "thermal_anomaly_resnet18", "dataset": "CAM04_motor_thermal_images", "n_train": 339, "n_val": 73, "n_test": 76, "val_tuned_threshold": 0.2, "test_precision": 1.0, "test_recall": 1.0, "test_f1": 1.0, "test_pr_auc": 1.0, "test_roc_auc": 1.0}

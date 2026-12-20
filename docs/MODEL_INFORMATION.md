# AGNI MAP — Model Information & Readiness

### AGNI-PURVA (`AGNI_PURVA/models/`)
- `pipeline_A_anomaly` (DS14 Isolation Forest): **Experimental Prototype Only** (not fire prediction)
- `pipeline_B_chemical_fire` (DS05 XGBoost): **Research Training**
- `pipeline_C_electrical_fault` (DS15 Random Forest): **Experimental Prototype Only** (not fire prediction)
- `pipeline_D_preignition` (DS01): **More Data Required**

### AGNI-NETRA (`AGNI_NETRA/models/`)
- `yolo_fire_smoke`, `yolo_fire_smoke_v2`, `yolo_fire_only`, `yolo_smoke_only` (YOLO11n/s): **Needs More Data**
- `yolo_ppe` (YOLO11n): **Needs More Data**
- `yolo_industrial_objects` (YOLO11n): **Experimental Prototype**
- `thermal_anomaly_resnet18` (ResNet18): **Experimental Prototype** (uncalibrated colorized JPEGs, not radiometric °C)
- `temporal_video_gru` (PyTorch GRU): **Offline Research Only** (post-ignition sequence only)

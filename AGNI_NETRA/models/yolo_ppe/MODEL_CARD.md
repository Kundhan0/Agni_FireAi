# Model Card: yolo_ppe
- **Architecture:** YOLO11n
- **Data YAML:** `/home/kundhan/Documents/data_FirePrediction/camera/training_data/yolo_ppe/data.yaml`
- **Test Metrics:** mAP50=`0.3576`, mAP50-95=`0.1817`, Precision=`0.5947`, Recall=`0.361`
- **Per-Class AP50:** `{"boots": 0.2476, "gloves": 0.0534, "hardhat": 0.8146, "no_boots": 0.001, "no_gloves": 0.161, "no_hardhat": 0.1358, "no_vest": 0.5086, "person": 0.8539, "vest": 0.442}`
- **Limitations:** Trained on open benchmark shards; requires site-specific camera calibration and nuisance validation before pilot deployment.

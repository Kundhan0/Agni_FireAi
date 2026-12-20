# Model Card: yolo_industrial_objects
- **Architecture:** YOLO11n
- **Data YAML:** `/home/kundhan/Documents/data_FirePrediction/camera/training_data/yolo_industrial_objects/data.yaml`
- **Test Metrics:** mAP50=`0.7147`, mAP50-95=`0.4221`, Precision=`0.7297`, Recall=`0.703`
- **Per-Class AP50:** `{"forklift": 0.8228, "person": 0.6066}`
- **Limitations:** Trained on open benchmark shards; requires site-specific camera calibration and nuisance validation before pilot deployment.

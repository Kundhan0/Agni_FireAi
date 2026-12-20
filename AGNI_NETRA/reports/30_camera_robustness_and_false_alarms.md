# Suraksha Phase 10 — Camera Robustness & Video False-Alarm Report (Task 9)

## 1. Frame Corruption & Welding Sparks Robustness (`yolo_fire_smoke`)
| scenario                    | input_quality     | ood_flag   | prediction            |
|:----------------------------|:------------------|:-----------|:----------------------|
| Camera_Disconnected_Blank   | CRITICAL_DEGRADED | True       | UNKNOWN               |
| Frozen_Video_Frame          | CRITICAL_DEGRADED | True       | UNKNOWN               |
| Severe_Low_Light            | CRITICAL_DEGRADED | True       | UNKNOWN               |
| CAM09_Welding_Sparks_26imgs | GOOD              | False      | false_fire_on_0_of_26 |

## 2. Real-Video False Alarms / Hour & Detection Delay (`CAM01` Test Videos)
- **Test Negatives (`61.1s`):** `11` false-positive frames -> **`648.55 false detections/hour`**
- **Test Positives:** `3 / 3` detected (`0` missed), median detection delay = **`5.0s`**.

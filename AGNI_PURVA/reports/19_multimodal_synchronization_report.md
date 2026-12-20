# Suraksha Phase 8 — Multimodal Synchronization Report

## 1. Synchronization Audit Across `CAM13`, `CAM14`, and `CAM15`
| Dataset | Video Type | Sensor Type | Synchronizable Frame-by-Frame? | Verified Offset / Notes |
|---|---|---|---|---|
| `CAM13` | `12.5–38.5s` accelerated MP4 (`49x–166x`) | `1 Hz` NIST Calorimetry CSV | **No** (time-lapse highlight only) | Paired at experiment level only; OSD shows `Time From Ignition`. |
| `CAM14` | `6.9–37.6s` accelerated MP4 (`88x–134x`) | `1 Hz` NIST Calorimetry CSV | **No** (time-lapse highlight only) | Paired at experiment level only. |
| `CAM15` | `3600s` real-time `30 FPS` Fluke MP4 | `5 Hz` 32-ch Thermocouple XLSX | **Yes (Wall-Clock Synchronized)** | `Video 2` starts `13:50:00` vs XLSX `13:53:08.901` (`offset = +188.9s`); `Video 4` starts `12:06:34` vs XLSX `12:07:27.646` (`offset = +53.6s`). |

## 2. `CAM15` Late-Fusion Experiment (`Test1_Air` -> `Test2_Oil`)
| modality                        |   precision |   recall |     f1 |   pr_auc |   pos_rate |
|:--------------------------------|------------:|---------:|-------:|---------:|-----------:|
| Thermal_Overlay_Video_Only      |      0.3575 |        1 | 0.5267 |   0.4636 |     0.3569 |
| Thermocouple_Sensor_Only        |      0.3895 |        1 | 0.5607 |   0.726  |     0.3569 |
| Late_Fusion_Overlay_plus_Sensor |      0.3578 |        1 | 0.5271 |   0.7385 |     0.3569 |

**Finding:** Late fusion (`PR-AUC = 0.7385`) yields a modest `+0.0125` PR-AUC gain over Thermocouple-only (`0.7260`), while `Thermal_Overlay_Video_Only` (`PR-AUC = 0.4636`) suffers from Fluke's `Auto` color-scale drift after cooldown (see `visualisations/temporal_research/04_cam15_multimodal_sync_and_fusion.png`).

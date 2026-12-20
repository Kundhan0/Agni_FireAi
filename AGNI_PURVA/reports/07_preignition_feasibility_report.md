# Suraksha Pre-Ignition Feasibility Report (Task 2)

## 1. Executive Conclusion
**Status: MORE DATA REQUIRED for general pre-ignition fire prediction.**
High classification accuracy on fire datasets (`DS01`, `DS05`, `DS06`, `DS07`, `DS08`) reflects **post-ignition detection** (identifying active smoke/flames/gases), **NOT** predicting fire before ignition occurs.

## 2. DS07 (NIST FCD NRC Electrical Cabinet Fires — 30 Experiments)
- **Documented Ignition Timestamp:** `Time (s) = 0` in all 30 tests (`116` to `826` pre-ignition rows per test).
- **Sensor Channels Available at `t < 0`:** `HRR (kW)`, `Burner HRR (kW)`, `Exhaust Mass Flow`, `O2`, `CO2`, `CO`, `Radiant Heat Flux`, `Ksmoke`.
- **Empirical Pre-Ignition Signal Finding:** Comparing `[-30s, -1s]` vs `[-175s, -60s]` across all 30 tests yields a mean delta of **`HRR = +0.025 kW`** and **`CO = -0.010 ppm`**.
- **Interpretation:** `t < 0` in `DS07` is a flat ambient calorimeter baseline before the propane burner ignites the cabinet. There is **no pre-ignition electrical overheating or outgassing ramp** prior to `t = 0`.
- **Visual Evidence:** See `visualisations/pre_ignition/ds07_pre_vs_post_ignition_zoom.png`.

## 3. DS06 (NIST TN 1947 Smoke Alarm Performance — 90 Room Tests)
- **Documented Start/Ignition Timestamp:** `Counter (s) = 0` (`-60s` to `-1s` pre-ignition window).
- **Channel Availability Finding:** `CO`, `CO2`, `T probe`, and `Rel Hum` are **`0.0%` populated (`100% NaN`)** during `Counter < 0`. Only `MIC (pA)` and `Obscuration (%/ft)` are `100.0%` populated, showing clean ambient room air (`0.00–0.05 %/ft`).
- **Horizon Datasets Created:** Strictly pre-ignition datasets (`H = 5s, 15s, 30s` prior to `t=0`) saved in `processed/pre_ignition/` with zero post-ignition contamination.
- **Visual Evidence:** See `visualisations/pre_ignition/ds06_pre_vs_post_ignition_zoom.png`.

## 4. Where Genuine Pre-Ignition Signals DO Exist
- `DS01` (`progress_label == 'Outgasing'` and `'Short_Cicuit'` prior to `'Ignition'`) captures chemical/particulate emissions before flaming ignition.
- `DS15` (`F6–F8` inverter overheating) and `CAM04` (FLIR thermal bearing overheating) capture **equipment thermal anomalies before fire occurs**.

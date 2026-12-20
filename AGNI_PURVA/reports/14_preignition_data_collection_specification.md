# Suraksha Pre-Ignition Data Collection Specification (Phase 7)

## 1. Purpose & Safety Mandate
`DS06` and `DS07` cannot train a general pre-ignition predictor (`t < 0` is flat ambient baseline). All physical data collection must be conducted exclusively by **qualified fire-testing or industrial laboratory partners** with engineered containment, suppression, and gas exhaust—never uncontrolled experiments.

## 2. Required Recording Scenarios (10 Domains)
1. **Normal industrial operation:** Multi-shift diurnal HVAC, machinery load, and background air cycles.
2. **Gradual equipment overheating:** Controlled thermal ramp on motors, switchgear, and heaters prior to smoke onset.
3. **Electrical connection degradation:** Loose terminal / high-resistance contact heating (logging current, voltage, IR/NTC temp, H2, CO, VOC).
4. **Motor and bearing overheating:** Variable-speed & variable-load bearing degradation with vibration + thermal + gas sensors.
5. **Battery overheating:** Controlled cell abuse (overcharge/thermal ramp) logging voltage, cell surface temp, vent gases (`H2`, `CO`, `CO2`, `VOC`), and video from healthy state through thermal runaway.
6. **Chemical process abnormalities:** Non-fire solvent/steam/aerosol releases for nuisance rejection.
7. **Gas accumulation:** Controlled CH4, H2, CO, LPG dispersion with calibrated ppm sensors.
8. **Smoke and thermal development:** Incipient smoldering-to-flaming progression with optical obscuration & PM1/2.5/10.
9. **Verified pre-ignition conditions:** Explicitly annotated onset of thermal/chemical precursor (`t_precursor`) distinct from `t_ignition`.
10. **Ignition and post-ignition events:** Independently documented `t_ignition` (thermocouple/visual confirmation), never back-inferred from alarm time.

## 3. Mandatory Metadata Schema Per Recording
- `experiment_id` (unique, never split across train/val/test)
- `sensor_id` & physical mounting location (e.g., `cabinet_exhaust_top`, `bearing_housing`)
- `sensor_units` (calibrated physical units: `°C`, `ppm`, `µg/m³`, `A`, `V`, `g_RMS`)
- `sampling_frequency_hz` (uniform `>= 1 Hz` for gases/thermal, `>= 10 Hz` for electrical)
- `synchronized_timestamps` (NTP/PTP UTC ISO-8601 + monotonic relative seconds)
- `operating_condition` (load, speed, ventilation rate, fuel/material)
- `event_onset_timestamp` & `ignition_timestamp` (independently verified)
- `ground_truth_source` & `licence_and_usage_restrictions`

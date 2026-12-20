# Suraksha Phase 9.3 — Sensor Robustness Testing Report (12 Scenarios)

## 1. Corruption Test Results Across Pipelines A, B, C
| scenario                           | pipeline        | prediction             | input_quality     |   missing_sensor_count | ood_flag   | explicit_degraded_or_unknown   |
|:-----------------------------------|:----------------|:-----------------------|:------------------|-----------------------:|:-----------|:-------------------------------|
| 1_One_Missing_Sensor               | Pipeline_A_DS14 | ANOMALY                | DEGRADED          |                      1 | False      | True                           |
| 1_One_Missing_Sensor               | Pipeline_B_DS05 | FIRE                   | DEGRADED          |                      1 | False      | True                           |
| 1_One_Missing_Sensor               | Pipeline_C_DS15 | ELECTRICAL_FAULT       | DEGRADED          |                      1 | False      | True                           |
| 2_Multiple_Missing_Sensors         | Pipeline_A_DS14 | ANOMALY                | DEGRADED          |                      2 | False      | True                           |
| 2_Multiple_Missing_Sensors         | Pipeline_B_DS05 | UNKNOWN / UNCLASSIFIED | CRITICAL_DEGRADED |                      2 | False      | True                           |
| 2_Multiple_Missing_Sensors         | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | CRITICAL_DEGRADED |                      2 | False      | True                           |
| 3_Completely_Disconnected_All_Null | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | CRITICAL_DEGRADED |                      6 | False      | True                           |
| 3_Completely_Disconnected_All_Null | Pipeline_B_DS05 | UNKNOWN / UNCLASSIFIED | CRITICAL_DEGRADED |                      3 | False      | True                           |
| 3_Completely_Disconnected_All_Null | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | CRITICAL_DEGRADED |                      4 | False      | True                           |
| 4_Constant_Sensor_Value            | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 4_Constant_Sensor_Value            | Pipeline_B_DS05 | NUISANCE_OR_NONFIRE    | GOOD              |                      0 | False      | False                          |
| 4_Constant_Sensor_Value            | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 5_Stuck_At_Zero                    | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 5_Stuck_At_Zero                    | Pipeline_B_DS05 | NUISANCE_OR_NONFIRE    | GOOD              |                      0 | False      | False                          |
| 5_Stuck_At_Zero                    | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 6_Sudden_Sensor_Spike_100x         | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 6_Sudden_Sensor_Spike_100x         | Pipeline_B_DS05 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 6_Sudden_Sensor_Spike_100x         | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 7_Slow_Sensor_Drift_plus50pct      | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 7_Slow_Sensor_Drift_plus50pct      | Pipeline_B_DS05 | NUISANCE_OR_NONFIRE    | GOOD              |                      0 | False      | False                          |
| 7_Slow_Sensor_Drift_plus50pct      | Pipeline_C_DS15 | ELECTRICAL_FAULT       | GOOD              |                      0 | False      | False                          |
| 8_Excessive_Noise                  | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 8_Excessive_Noise                  | Pipeline_B_DS05 | FIRE                   | GOOD              |                      0 | False      | False                          |
| 8_Excessive_Noise                  | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 9_Out_Of_Range_Negative            | Pipeline_A_DS14 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 9_Out_Of_Range_Negative            | Pipeline_B_DS05 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 9_Out_Of_Range_Negative            | Pipeline_C_DS15 | UNKNOWN / UNCLASSIFIED | DEGRADED          |                      0 | True       | True                           |
| 10_Different_Sampling_Freq_Note    | Pipeline_A_DS14 | ANOMALY                | GOOD              |                      0 | False      | False                          |
| 10_Different_Sampling_Freq_Note    | Pipeline_B_DS05 | FIRE                   | GOOD              |                      0 | False      | False                          |
| 10_Different_Sampling_Freq_Note    | Pipeline_C_DS15 | ELECTRICAL_FAULT       | GOOD              |                      0 | False      | False                          |
| 11_Timestamp_Gap_Note              | Pipeline_A_DS14 | ANOMALY                | GOOD              |                      0 | False      | False                          |
| 11_Timestamp_Gap_Note              | Pipeline_B_DS05 | FIRE                   | GOOD              |                      0 | False      | False                          |
| 11_Timestamp_Gap_Note              | Pipeline_C_DS15 | ELECTRICAL_FAULT       | GOOD              |                      0 | False      | False                          |
| 12_Incorrect_Sensor_Ordering_Dict  | Pipeline_A_DS14 | ANOMALY                | GOOD              |                      0 | False      | False                          |
| 12_Incorrect_Sensor_Ordering_Dict  | Pipeline_B_DS05 | FIRE                   | GOOD              |                      0 | False      | False                          |
| 12_Incorrect_Sensor_Ordering_Dict  | Pipeline_C_DS15 | ELECTRICAL_FAULT       | GOOD              |                      0 | False      | False                          |

## 2. Key Robustness Findings
- **Passed Safely:** Missing sensors (`>=50%` missing -> `CRITICAL_DEGRADED` + `UNKNOWN / UNCLASSIFIED`), disconnected all-null sensors, extreme `100x` spikes, negative out-of-range values, and dictionary key reordering (`12_Incorrect_Sensor_Ordering_Dict`) are handled safely without fabricating readings.
- **Vulnerabilities Identified (Failed Robustness):**
  1. **Stuck-at-Zero / Constant Value on `Pipeline_B_DS05`:** Single-point `0.0` or `1.0` falls inside DS05's `[min - 3*std, max + 3*std]` range, so single-row inference returns `GOOD` (`NUISANCE_OR_NONFIRE`) instead of flagging a frozen sensor. Requires temporal flatline variance check (`std == 0` over N steps).
  2. **Slow `+50%` Drift on `Pipeline_B_DS05` and `Pipeline_C_DS15`:** Gradual drift within training bounds is not flagged as OOD; on `Pipeline_C` (`90.4%` temperature weight), `+50%` drift flips `NORMAL` to `ELECTRICAL_FAULT`.
  3. **Sampling Frequency & Timestamp Gaps:** Handled at the FastAPI batch/stream layer (`validate_timestamps` flags `timestamp_gap_detected_max_45.0s`), not inside stateless single-row model wrappers.

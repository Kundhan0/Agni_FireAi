# Suraksha Fire Prediction AI — Label Analysis & Class Distribution Report

## 1. Label Integrity Rules Enforced
- **Strict Separation of Fire vs Nuisance vs Equipment Fault:** Fire (`fire_label=1`) and Nuisance (`event_type='nuisance'`) are NEVER combined into a single positive fire label.
- **Provenance Preservation:** Every standardized row preserves its exact source label string in `original_label` alongside standardized `event_type`, `anomaly_label`, `fire_label`, and `equipment_fault_label`.
- **Pre-Ignition Honesty:** `ignition_timestamp` is populated ONLY where explicitly supported by source documentation (`DS01` `progress_label=='Ignition'`, `DS06` `Counter=0`, `DS07` `Time=0`). Alarm timestamps (`DS04`) are stored in `alarm_timestamp` and never back-inferred as ignition times.

## 2. Aggregate Label Distribution Across All 20 Datasets
| label_category   |   total_rows |   datasets_contributing |
|:-----------------|-------------:|------------------------:|
| normal           |      1121227 |                      18 |
| anomaly          |       465475 |                      14 |
| fire             |       619418 |                      10 |
| nuisance         |       413191 |                       6 |
| equipment_fault  |       246688 |                       9 |
| uncertain        |            0 |                       0 |

## 3. Key Class Imbalance Findings
- **Severe Positive Scarcity:** `DS20` (`0.19%` fire alerts), `DS09` (`0.06%` fire / `0.15%` gas spikes), `DS17` (`3.39%` machine failure). Require focal loss, class weights, or anomaly-detection framing (Autoencoder / Isolation Forest).
- **Positive Over-Representation:** `DS08` (`71.5%` `Fire_Alarm=1`), `DS04` (`76.0%` `Status in {1,2}`), `DS07` (`87.5%` `Time >= 0` fire). Require balanced evaluation metrics (PR-AUC, F1, false-alarm rate per hour on independent normal baselines like `DS10`–`DS12`, `DS14`).
- **Balanced Fire vs Nuisance Benchmarks:** `DS01`, `DS02`, `DS05`, and `DS06` provide large-scale real nuisance controls (steam/boiling water, cooking, welding, abrasive cutting, ethanol, aerosols, exhaust).

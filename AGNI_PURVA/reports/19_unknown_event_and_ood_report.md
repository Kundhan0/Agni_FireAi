# Suraksha Phase 9.4 — Unknown Event & Out-of-Distribution (OOD) Report

## 1. Explicit `UNKNOWN / UNCLASSIFIED` Abstention Results
| test_case                                    | pipeline   | prediction             | ood_flag   | input_quality   |
|:---------------------------------------------|:-----------|:-----------------------|:-----------|:----------------|
| DS01_Welding_ppm_into_DS05_Voltage_FireModel | Pipeline_B | UNKNOWN / UNCLASSIFIED | True       | DEGRADED        |
| Extreme_OOD_Gas_Spike                        | Pipeline_B | UNKNOWN / UNCLASSIFIED | True       | DEGRADED        |
| High_Voltage_Grid_Surge_into_PMSM            | Pipeline_C | UNKNOWN / UNCLASSIFIED | True       | DEGRADED        |

## 2. Conclusions
- All 3 cross-domain / extreme OOD test cases (`DS01` Welding ppm into `DS05` Voltage Fire Model, Extreme Gas Spike, and High-Voltage Grid Surge into PMSM Inverter Model) triggered `out_of_distribution_flag = True`, `input_quality = DEGRADED`, and explicit **`UNKNOWN / UNCLASSIFIED`** abstention rather than forcing a false `FIRE` or `NORMAL` decision.

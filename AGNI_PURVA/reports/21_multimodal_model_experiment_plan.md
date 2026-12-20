# Suraksha Phase 8 — Multimodal Model Experiment Plan

## 1. Isolated Research Dataset (`processed/temporal_fire_development/`)
Organized into `normal_operation/` (`2,238` rows), `pre_event/` (`360` rows), `ignition/` (`147` rows), `event_development/` (`6,330` rows), and `post_ignition/` (`21,561` rows), with causal `dT/dt`, `d²T/dt²`, `dHRR/dt`, `dCO/dt`, and spatial `T_center - T_outside` features.

## 2. Recommended Next-Stage Experiments
1. **Thermocouple + Cell Voltage Runaway Risk Model (`CAM15` + `Mendeley` / `NIST` Expansion):** Download remaining `20` NIST `CAM13` tests and pair with internal cell voltage/temperature to test `30–60s` pre-venting warning.
2. **Calibrated Radiometric Thermal + RGB Late Fusion:** Require un-scaled radiometric thermal streams (`.seq`/`.fff` or `16-bit` Kelvin PNGs) so `Auto` palette normalization does not corrupt cooldown predictions.
3. **Production Gate:** Do **not** deploy any pre-ignition or battery runaway model to production until validated across `>= 15` independent multi-cell experiments with calibrated false-alarm-per-hour (`FA/hr`) and missed-event bounds.

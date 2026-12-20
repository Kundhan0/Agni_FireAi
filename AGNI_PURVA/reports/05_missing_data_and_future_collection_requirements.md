# Suraksha Fire Prediction AI — Missing Data & Future Collection Requirements

## 1. Gaps Identified in Open-Access Datasets
1. **No Single Dataset Couples Electrical/Bearing Faults -> Overheating -> Pre-Ignition Outgassing -> Fire:**
   - Currently, electrical/motor/bearing fault datasets (`DS14`, `DS15`, `DS16`) measure current, voltage, vibration, and component temperature, whereas fire datasets (`DS01`, `DS02`, `DS05`, `DS06`) measure CO, CO2, H2, VOC, PM, and ambient temperature.
   - `DS07` (NIST NRC Electrical Cabinet Fires) measures cabinet fire HRR/CO/CO2/smoke after ignition, and `DS04` measures TVOC/eCO2/Temp during electrical wire fires, **but neither simultaneously logs 3-phase motor/panel current, voltage, and vibration prior to ignition**.
2. **Industrial Hydrogen & Methane Leaks Co-Located with Thermal/Smoke Sensors:**
   - `DS09` provides CNG (methane) & LPG but lacks temperature, humidity, PM, and labeled ground-truth events; `DS01`–`DS03` provide H2 in fires but not pressurized industrial H2/CH4 pipeline leaks.
3. **Industrial-Specific Nuisance Aerosols (High-Pressure Steam, Oil Mist, Coal/Grain Dust):**
   - `DS01` covers welding, abrasive cutting, fog, exhaust, deodorant, ethanol; `DS05` covers boiling water (steam), cleaning agents, gasoline, turpentine; `DS06` covers cooking nuisances. However, **heavy industrial oil mist, hydraulic fluid aerosol, and airborne metallic/coal dust** are underrepresented.
4. **Access-Gated Industrial ICS & Power Datasets:**
   - **SUTD iTrust (SWaT, WaDi, EPIC)** requires formal institutional registration and ~3 working days approval; not auto-downloaded to respect access controls.

## 2. Recommended Future Data Collection (Safety-Controlled)
All physical data collection must be performed strictly by qualified industrial or fire-testing laboratory partners with engineered containment, suppression, and gas-exhaust controls (never uncontrolled experiments):
1. **Controlled Electrical Panel / Motor-Drive Pre-Ignition Rig:** Log 3-phase current, voltage, vibration, surface NTC/IR temperature, AND co-located CO, H2, VOC, PM2.5, and smoke obscuration from healthy load -> overload/short-circuit overheating -> insulation outgassing -> incipient smoldering -> suppression.
2. **Industrial Nuisance Campaign:** Capture multi-sensor signatures (CO, H2, VOC, PM1/2.5/10, Temp, RH) for industrial steam leaks, arc/TIG welding, CNC coolant mist, diesel forklift exhaust, and industrial solvents inside an active facility (non-destructive).
3. **Formal Access Requests:** Submit institutional requests for **SUTD iTrust EPIC** (smart grid normal/fault power telemetry) and **SWaT/WaDi** to expand Category A/E normal industrial baselines.
4. **Commercial Licensing Review:** Note that `DS20` (Resisto) is licensed **CC BY-NC 4.0** (non-commercial) and `DS18` has an unspecified GitHub license; exclude or replace before commercial Suraksha deployment.

# Suraksha Phase 9.8 — Deterministic Safety Controller Interface (Simulated)

## 1. Architecture (`safety_controller/controller.py`)
- **Hardware Independence:** Existing certified fire-alarm panels operate independently; when `certified_hardware_alarm = True`, Priority `1` (`CERTIFIED_FIRE_ALARM_ACTIVE_EVACUATE`) is returned immediately without waiting for AI confirmation.
- **Deterministic Priority Hierarchy:**
  1. `Priority 1`: Certified Hardware Fire Alarm (`certified_system_bypass = True`)
  2. `Priority 2`: AI Fire Risk High (`AI_FIRE_RISK_HIGH_HUMAN_VERIFICATION`)
  3. `Priority 3`: Electrical / Mechanical Fault (`EQUIPMENT_OR_ELECTRICAL_FAULT_INSPECT`)
  4. `Priority 4`: Degraded / OOD / Unknown Event (`SENSOR_FAULT_OR_UNKNOWN_EVENT_CHECK_HARDWARE`)
  5. `Priority 5`: Nominal Monitoring Advisory
- **Actuation Lock:** `actuation_permitted` is hardcoded to `False` in Phase 9 (advisory & human-escalation only).

# AGNI MAP — Central AGNI & AGNI-HAZEMAP Integration Guide

- **Service Contract:** Central AGNI backend / `AGNI-HAZEMAP` should communicate exclusively via `/api/v1/purva/*`, `/api/v1/netra/*`, and `/api/v1/system/*` HTTP JSON endpoints.
- **Health Checks:** Poll `GET /api/v1/system/health` (or `/api/v1/purva/health`, `/api/v1/netra/health`).
- **Safety Invariant:** `confirmed_fire` is `true` only on hardware alarm or AGNI-NETRA fire observation; AGNI-PURVA predictions set `predicted_risk_only: true` and `actuation_permitted: false`.

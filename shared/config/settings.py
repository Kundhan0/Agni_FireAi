"""Centralized configuration for AGNI MAP without cross-importing PURVA/NETRA internals."""

import os
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
AGNI_MAP_ROOT = Path(os.getenv("AGNI_MAP_ROOT", str(_DEFAULT_ROOT)))
PURVA_ROOT = AGNI_MAP_ROOT / "AGNI_PURVA"
NETRA_ROOT = AGNI_MAP_ROOT / "AGNI_NETRA"
LOGS_DIR = AGNI_MAP_ROOT / "shared" / "logging" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

MAX_SYNC_DELTA_S = float(os.getenv("AGNI_MAX_SYNC_DELTA_S", "10.0"))
ADVISORY_ONLY = True
ACTUATION_PERMITTED = False

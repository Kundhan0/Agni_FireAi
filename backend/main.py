"""
AGNI MAP Unified FastAPI Entrypoint.
Supports running AGNI-PURVA, AGNI-NETRA, and System routes together,
or booting AGNI-PURVA / AGNI-NETRA independently via AGNI_MODE env var:
  AGNI_MODE=all (default) | purva | netra
"""

import os
import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

AGNI_MAP_ROOT = Path(__file__).resolve().parents[1]
if str(AGNI_MAP_ROOT) not in sys.path:
    sys.path.insert(0, str(AGNI_MAP_ROOT))

MODE = os.getenv("AGNI_MODE", "all").lower()

_raw_cors = os.getenv("AGNI_CORS_ORIGINS", "").strip()
_cors_origins = [o.strip() for o in _raw_cors.split(",") if o.strip()] if _raw_cors else ["*"]

app = FastAPI(title="AGNI MAP — Restructured Multimodal Fire Intelligence", version="2.0.0-advisory")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=(_cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health", tags=["system"])
def health_check():
    return {
        "status": "ok",
        "service": "agni-fire-ai",
        "mode": MODE,
        "advisory_only": True,
        "actuation_permitted": False,
    }

if MODE in {"all", "purva"}:
    from backend.routes.purva_routes import router as purva_router
    app.include_router(purva_router)

if MODE in {"all", "netra"}:
    from backend.routes.netra_routes import router as netra_router
    app.include_router(netra_router)

if MODE == "all":
    from backend.routes.system_routes import router as system_router
    app.include_router(system_router)

_DIST = AGNI_MAP_ROOT / "frontend" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="agni-map-frontend")

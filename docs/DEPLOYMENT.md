# AGNI MAP — Deployment Guide

### Local Python (Recommended for GPU)
```bash
cd AGNI_MAP
AGNI_MODE=all uvicorn backend.main:app --host 0.0.0.0 --port 8010
```
Use `AGNI_MODE=purva` or `AGNI_MODE=netra` to run each AI service independently.

### Docker
```bash
docker build -f backend/Dockerfile -t agni-map-backend .
docker run -p 8010:8010 -e AGNI_MODE=all agni-map-backend
```

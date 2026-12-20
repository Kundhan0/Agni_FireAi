# AGNI MAP — Dependency Report

## 1. Python & CUDA Environment
- **Virtual Environment:** `/home/kundhan/Documents/data_FirePrediction/.venv` (Python 3.14)
- **CUDA-Enabled PyTorch Preserved:** `torch 2.11.0+cu128` verified against NVIDIA RTX 5070 Ti GPU (`torch.cuda.is_available() == True`).
- No CUDA packages were downgraded or replaced during restructuring.

## 2. Dependency Split
- **Root (`AGNI_MAP/requirements.txt`):** `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `numpy`, `pandas`, `openpyxl`, `tabulate`, `httpx`.
- **AGNI-PURVA (`AGNI_MAP/AGNI_PURVA/requirements.txt`):** `scikit-learn`, `xgboost`, `joblib`, `torch`, `matplotlib`, `seaborn`, `pyarrow`.
- **AGNI-NETRA (`AGNI_MAP/AGNI_NETRA/requirements.txt`):** `pillow`, `ultralytics`, `torch`, `torchvision`, `av`, `imagehash`, `pyyaml`, `scikit-learn`.
- **Frontend (`AGNI_MAP/frontend/package.json`):** React 19, Vite 8, Tailwind CSS v4 (`@tailwindcss/vite`), `lucide-react`.

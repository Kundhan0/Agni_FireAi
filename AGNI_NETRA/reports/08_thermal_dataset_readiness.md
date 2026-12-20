# Suraksha Thermal Dataset Readiness Report (Phase 5)

## 1. Separation & Calibration Rules
- All thermal data is isolated under `camera/thermal/` and never mixed with RGB datasets.
- **CAM04 (`488` `640x480` FLIR C5 JPEGs):** Colorized FLIR palette images (`HNL/HML/HFL` healthy vs `CNL/CML/CFL` faulty bearing). Suitable for **CNN/ViT thermal hotspot classification**, **NOT** calibrated absolute temperature regression (no radiometric raw matrix).
- **CAM05 (`Transformer Thermal`):** `IR_trans_bmp.rar` and `Ground-truth-Transformer.rar` preserved in `camera/thermal/raw/`; requires `unrar`/`7z` installation to unpack BMPs and segmentation masks.

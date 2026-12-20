# Suraksha Temporal Video Readiness Report (Phases 3 & 6)

## 1. Adaptive Motion & Scene-Change Sampling Pipeline
Implemented `camera/scripts/07_adaptive_video_sampler.py` supporting:
- Configurable base FPS (`--base-fps`)
- Motion-aware triggers (`--motion-thresh` inter-frame MAD)
- Scene-change detection (`--scene-thresh` 16-bin RGB histogram L1 distance)
- Perceptual `dhash` deduplication (`--dedup-hamming`) while preserving original video IDs and `pts` timestamps.

## 2. Video Inventory Summary (`69` Unique Videos)
- **CAM01 FIRESENSE:** `49` unique `.avi` videos (`320x240` to `1600x1200`, `10–30 FPS`). Clip-level fire/smoke/negative labels only.
- **CAM02 NIST Electrical Cabinets:** `6` `1080p` `30 FPS` `.mp4` videos.
- **CAM13 NIST Battery Thermal Runaway:** `6` `1080p` `30 FPS` `.mp4` videos + paired calorimetry CSVs.
- **CAM14 NIST Transient Combustion (Boxes/Rags/Cables):** `6` `1080p` `30 FPS` `.mp4` videos + paired calorimetry CSVs.
- **CAM15 Mendeley Li-ion Propagation:** `2` `.mp4` videos + `4` thermocouple XLSX logs.

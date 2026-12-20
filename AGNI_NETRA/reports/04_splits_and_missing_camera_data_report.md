# Suraksha Camera Data — Splits & Missing Data Report

## 1. Leakage-Free Train / Validation / Test Splits
All splits are performed at the **original video, experiment, or condition-block level** (never random frame shuffling). RGB and Thermal modalities are stored separately (`camera/frames/` vs `camera/thermal/`).

| dataset_id                    | modality   | split      | split_method                   |   count |
|:------------------------------|:-----------|:-----------|:-------------------------------|--------:|
| CAM01_firesense_videos        | RGB        | test       | video_level_disjoint           |       7 |
| CAM01_firesense_videos        | RGB        | train      | video_level_disjoint           |      35 |
| CAM01_firesense_videos        | RGB        | validation | video_level_disjoint           |       7 |
| CAM02_nist_nrc_cabinet_videos | RGB        | test       | experiment_video_disjoint      |       1 |
| CAM02_nist_nrc_cabinet_videos | RGB        | train      | experiment_video_disjoint      |       4 |
| CAM02_nist_nrc_cabinet_videos | RGB        | validation | experiment_video_disjoint      |       1 |
| CAM03_dfire_dataset           | RGB        | test       | original_split_plus_block_val  |    1436 |
| CAM03_dfire_dataset           | RGB        | train      | original_split_plus_block_val  |    1640 |
| CAM03_dfire_dataset           | RGB        | validation | original_split_plus_block_val  |     273 |
| CAM04_motor_thermal_images    | Thermal    | test       | contiguous_block_per_condition |      76 |
| CAM04_motor_thermal_images    | Thermal    | train      | contiguous_block_per_condition |     339 |
| CAM04_motor_thermal_images    | Thermal    | validation | contiguous_block_per_condition |      73 |
| CAM07_ppe_detection           | RGB        | test       | upstream_train_valid_test      |     100 |
| CAM07_ppe_detection           | RGB        | train      | upstream_train_valid_test      |     100 |
| CAM08_forklift_detection      | RGB        | test       | upstream_train_valid_test      |      42 |
| CAM08_forklift_detection      | RGB        | train      | upstream_train_valid_test      |     298 |
| CAM08_forklift_detection      | RGB        | validation | upstream_train_valid_test      |      84 |

## 2. Missing Camera Data & Next Collection Priorities
1. **Unpack `CAM05` & Download `CAM12` (`MmodalFire`):** Install `unrar`/`7z` to extract `CAM05` transformer thermal masks and download `MmodalFire.rar` (4.70 GB) for full indoor continuous pre-ignition RGB + sensor streams.
2. **Industrial Nuisance Video Clips:** Dedicated industrial steam-pipe leaks, grinding sparks, and warehouse dust clouds (supplementing `CAM01` negatives and `CAM09` 26-image welding sample).
3. **Human Evacuation / Restricted-Area Video:** Currently have static PPE (`CAM07`) and Forklift (`CAM08`), but lack people falling, emergency exit crowding, and electrical arcing videos.
4. **Access Requests:** Submit portal requests for **MIVIA** (Fire/Smoke/LFDN) and **UFS-Data**.

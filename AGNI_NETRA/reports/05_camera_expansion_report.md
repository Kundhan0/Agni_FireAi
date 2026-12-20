# Suraksha Camera Expansion Report (Phases 1 & 2)

## 1. Phase 1: Recheck of CAM01–CAM12
- **CAM01 (`FIRESENSE`):** Verified `49` unique `.avi` streams (MD5-checked). The `98` count in `video_audit.csv` resulted from `fire_videos.1406` and `smoke_videos.1407` subfolders being scanned across both `raw/` and `_unpacked/`. **Unique video count = 49**.
- **CAM02 (`NIST Cabinets`):** `6` `1080p` `30 FPS` MP4s paired with `DS07` CSVs via Unix epoch experiment ID.
- **CAM03 (`D-Fire`):** `3,349` YOLO-annotated images extracted; remaining ~18k images accessible in `badsaarow/d-fire` Parquet shards.
- **CAM04 (`Motor Thermal`):** `488` `640x480` FLIR C5 images (`HNL/HML/HFL` healthy vs `CNL/CML/CFL` faulty bearing).
- **CAM05 (`Transformer Thermal`):** `.rar` archives preserved in `thermal/raw/`; host lacks `unrar`/`7z`.
- **CAM06 (`RGB-T Fusion`):** Minimal Zenodo release (`25231488`) contains code/metrics only; full imagery in `FireMan-UAV-RGBT` (`37.5 GB`).
- **CAM07–CAM09:** `200` PPE (`640x640`), `425` Forklift (`COCO`), `26` Welding/Sparks (`256x256`, strictly `fire_label=0`).
- **CAM10–CAM12:** `MIVIA` (registration required), `UFS-Data` (author permission required), `MmodalFire` (`4.70 GB` `.rar` on Figshare, `CC BY 4.0`).

## 2. Phase 2: Newly Collected Industrial Fire & Thermal Expansion (`CAM13`–`CAM15`)
| dataset_id                          | video_file     | resolution   |   fps |   duration_s | codec   | paired_sensor_file                           |   sensor_time_min_s |   sensor_time_max_s |
|:------------------------------------|:---------------|:-------------|------:|-------------:|:--------|:---------------------------------------------|--------------------:|--------------------:|
| CAM13_nist_battery_thermal_runaway  | 1738699223.mp4 | 1920x1080    | 30    |        18.67 | h264    | 1738699223_e01_LiPoly_6_OF_FC.csv            |                -207 |                1377 |
| CAM13_nist_battery_thermal_runaway  | 1739903748.mp4 | 1920x1080    | 30    |        19.03 | h264    | 1739903748_e05_LiPoly_6_OF_FC.csv            |                -185 |                1258 |
| CAM13_nist_battery_thermal_runaway  | 1740073860.mp4 | 1920x1080    | 30    |        19.9  | h264    | 1740073860_e09_LiPoly_6_OF_DC.csv            |                -230 |                1425 |
| CAM13_nist_battery_thermal_runaway  | 1740515088.mp4 | 1920x1080    | 30    |        29.87 | h264    | 1740515088_e13_LiPoly_3_PU_FC.csv            |                -172 |                1663 |
| CAM13_nist_battery_thermal_runaway  | 1740595899.mp4 | 1920x1080    | 30    |        12.5  | h264    | 1740595899_e17_LiPoly_3_PU_DC.csv            |                -156 |                1921 |
| CAM13_nist_battery_thermal_runaway  | 1740766324.mp4 | 1920x1080    | 30    |        38.47 | h264    | 1740766324_e21_LiPoly_6_OH_FC.csv            |                -176 |                1717 |
| CAM14_nist_transient_combustion_tcc | 1534262669.mp4 | 1920x1080    | 30    |         6.9  | h264    | 1534262669_Test001_EmptyBox1ft_R1.csv        |                -221 |                 619 |
| CAM14_nist_transient_combustion_tcc | 1534427587.mp4 | 1920x1080    | 30    |        10.83 | h264    | 1534427587_Test016_BigBoxShreds2ft_R3.csv    |                -148 |                1189 |
| CAM14_nist_transient_combustion_tcc | 1534947077.mp4 | 1920x1082    | 30    |         7.1  | h264    | 1534947077_Test033_ExtensionCord12awg_R3.csv |                -167 |                 512 |
| CAM14_nist_transient_combustion_tcc | 1535115429.mp4 | 1920x1080    | 30    |        20.27 | h264    | 1535115429_Test050_FRtarp15x10_R1.csv        |                -255 |                2381 |
| CAM14_nist_transient_combustion_tcc | 1535548361.mp4 | 1920x1080    | 30    |        19.97 | h264    | 1535548361_Test067_TrashCanQuarter_R2.csv    |                -168 |                2498 |
| CAM14_nist_transient_combustion_tcc | 1536069829.mp4 | 1920x1082    | 30    |        37.63 | h264    | 1536069829_Test084_PatioChair_R1.csv         |                -355 |                2977 |
| CAM15_mendeley_liion_thermal_prop   | Video 2.mp4    | 1280x720     | 30    |      3600    | h264    | 4 XLSX files                                 |                 nan |                 nan |
| CAM15_mendeley_liion_thermal_prop   | Video 4.mp4    | 1280x720     | 29.97 |      3603.61 | h264    | 4 XLSX files                                 |                 nan |                 nan |

See `visualisations/06_expansion_battery_and_storage_grid.png` for representative extracted frames.

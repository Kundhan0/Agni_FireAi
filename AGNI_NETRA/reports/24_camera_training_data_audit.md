# Suraksha Phase 10 — Complete Camera Training Data Audit (`CAM01`–`CAM15`)

## 1. Audited Inventory Summary
- **Videos (`69` unique verified streams, `0` corrupted):**
  - `CAM01` FIRESENSE (`49` unique `.avi`, `10–30 FPS`, `320x240`–`1600x1200`, `CC BY 4.0`).
  - `CAM02` NIST Electrical Cabinets (`6` `.mp4`, `1080p`, `30 FPS`, `NIST Public Domain`, accelerated highlights).
  - `CAM13` NIST Battery Thermal Runaway (`6` `.mp4`, `1080p`, `30 FPS`, `NIST Public Domain`, accelerated `49x–166x`).
  - `CAM14` NIST Transient Combustion (`6` `.mp4`, `1080p`, `30 FPS`, `NIST Public Domain`, accelerated `88x–134x`).
  - `CAM15` Mendeley Li-ion Propagation (`2` `.mp4`, `720p`, `30 FPS`, `3600s` continuous `1.0x`, `CC BY 4.0`).
- **Images (`4,496` unique images, `0` corrupted):**
  - `CAM03` D-Fire (`3,349` JPGs, `MIT / Open Research`, `377` near-duplicates flagged).
  - `CAM04` Induction Motor Thermal (`488` `640x480` FLIR C5 JPGs, `CC BY 4.0`, colorized palette).
  - `CAM07` PPE Detection (`200` `640x640` JPGs, `CC BY 4.0`).
  - `CAM08` Forklift Detection (`425` JPGs, `Open HF`, `14 < 224px`).
  - `CAM09` Welding & Sparks (`26` `256x256` JPGs, `Open HF`, strictly `fire_label=0`).
  - `CAM15` Li-ion Before/After (`8` JPGs, `CC BY 4.0`).
- **Archived / Gated References:** `CAM05` (Transformer `.rar` needs `unrar`), `CAM06` (benchmark code/metrics only), `CAM10` MIVIA, `CAM11` UFS-Data, `CAM12` MmodalFire (`4.70 GB` `.rar`).

## 2. Image Quality Audit Table
| dataset_id                 | modality   |   image_count |   corrupted_count |   exact_duplicates |   near_duplicates_dhash |   low_res_under_224px | formats        | top_resolutions                                                                  |
|:---------------------------|:-----------|--------------:|------------------:|-------------------:|------------------------:|----------------------:|:---------------|:---------------------------------------------------------------------------------|
| CAM03_dfire_dataset        | RGB        |          3349 |                 0 |                  0 |                     377 |                     3 | {'JPEG': 3349} | {'640x360': 1618, '1280x720': 1345, '480x360': 93, '540x360': 46, '640x358': 40} |
| CAM04_motor_thermal_images | Thermal    |           488 |                 0 |                  0 |                       7 |                     0 | {'JPEG': 488}  | {'640x480': 488}                                                                 |
| CAM07_ppe_detection        | RGB        |           200 |                 0 |                  1 |                       5 |                     0 | {'JPEG': 200}  | {'640x640': 200}                                                                 |
| CAM08_forklift_detection   | RGB        |           425 |                 0 |                  3 |                       3 |                    14 | {'JPEG': 425}  | {'500x375': 186, '375x500': 45, '500x333': 14, '640x480': 9, '500x374': 6}       |
| CAM09_welding_sparks       | RGB        |            26 |                 0 |                  0 |                       0 |                     0 | {'JPEG': 26}   | {'256x256': 26}                                                                  |

## 3. Expansion Video & Sensor Pairing Table (`CAM13`–`CAM15`)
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

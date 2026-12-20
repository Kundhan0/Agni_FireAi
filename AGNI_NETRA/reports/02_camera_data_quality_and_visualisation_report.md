# Suraksha Camera Data — Quality & Visualisation Report

## 1. Video Quality Summary (`104` Videos Audited)
- **Corrupted Videos:** `0 / 104` (`CAM01`: 98 `.avi`, `CAM02`: 6 `.mp4`).
- **Duplicate Archive Note:** `CAM01` ZIPs (`fire_videos.1406.zip` & `smoke_videos.1407.zip`) contain 49 unique video stems mirrored across subfolders; frame extraction processed the 49 unique streams (`381` deduplicated frames at `0.5 FPS`).
- **Resolutions & Codecs:** `CAM01` spans `320x240` to `1600x1200` (`mjpeg`, `rawvideo`, `mpeg4`, `10–30 FPS`); `CAM02` is uniform `1920x1080` `H.264` at `30 FPS`.

## 2. Image Quality Summary (`4,488` Images Audited)
| dataset_id                 | modality   |   image_count |   corrupted_count |   exact_duplicates |   near_duplicates_dhash |   low_res_under_224px | formats        | top_resolutions                                                                  |
|:---------------------------|:-----------|--------------:|------------------:|-------------------:|------------------------:|----------------------:|:---------------|:---------------------------------------------------------------------------------|
| CAM03_dfire_dataset        | RGB        |          3349 |                 0 |                  0 |                     377 |                     3 | {'JPEG': 3349} | {'640x360': 1618, '1280x720': 1345, '480x360': 93, '540x360': 46, '640x358': 40} |
| CAM04_motor_thermal_images | Thermal    |           488 |                 0 |                  0 |                       7 |                     0 | {'JPEG': 488}  | {'640x480': 488}                                                                 |
| CAM07_ppe_detection        | RGB        |           200 |                 0 |                  1 |                       5 |                     0 | {'JPEG': 200}  | {'640x640': 200}                                                                 |
| CAM08_forklift_detection   | RGB        |           425 |                 0 |                  3 |                       3 |                    14 | {'JPEG': 425}  | {'500x375': 186, '375x500': 45, '500x333': 14, '640x480': 9, '500x374': 6}       |
| CAM09_welding_sparks       | RGB        |            26 |                 0 |                  0 |                       0 |                     0 | {'JPEG': 26}   | {'256x256': 26}                                                                  |

## 3. Visualisation Index
- `visualisations/01_video_extracted_frames_grid.png`
- `visualisations/02_rgb_detection_samples_grid.png`
- `visualisations/03_thermal_motor_samples_grid.png`
- `visualisations/04_camera_class_and_split_distribution.png`
- `visualisations/05_video_metadata_summary.png`

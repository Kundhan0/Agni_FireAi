# Suraksha Phase 10 — Camera Annotation Quality Audit

## 1. YOLO & COCO Annotation Verification
- **CAM03 (`D-Fire` YOLO):** `8611` images, `0` missing label files, `6197` negative/background images, `4` invalid boxes. Class box counts: `{'fire': 2575, 'smoke': 1642}`.
- **CAM07 (`PPE_detection` YOLO):** `201` images, `1` missing label files, `0` invalid boxes. Class box counts: `{'hardhat': 469, 'no_vest': 471, 'gloves': 203, 'boots': 330, 'person': 622, 'no_gloves': 400, 'vest': 126, 'no_boots': 156, 'no_hardhat': 176}`. Note: upstream `data.yaml` has `train` and `test` folders (`100` each), no `valid` folder populated.
- **CAM08 (`forklift-object-detection` COCO):** Splits `{'train': {'images': 295, 'annotations': 615}, 'valid': {'images': 84, 'annotations': 171}, 'test': {'images': 42, 'annotations': 87}}`, `0` invalid boxes. Class box counts: `{'forklift': 458, 'person': 415}`.
- **Leakage Check:** `CAM03` preserves upstream `train`/`test` split (validation carved by shard block); `CAM01`, `CAM02`, `CAM13`, `CAM14`, `CAM15` are split strictly by `video_id` / `experiment_id` (zero frame leakage across splits).

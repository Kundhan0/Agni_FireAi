#!/usr/bin/env python3
"""
Phase 3: Adaptive, Motion-Aware & Scene-Change Video Sampling Pipeline.

Supports:
- Configurable base FPS (--base-fps)
- Adaptive motion-aware sampling (triggers extra samples when inter-frame MAD >= motion_thresh)
- Scene-change detection (triggers sample when RGB histogram L1 distance >= scene_thresh)
- Timestamp preservation (frame_index, timestamp_ms, timestamp_s)
- Video ID & temporal ordering preservation
- Perceptual hash (dhash) duplicate filtering
- Original video files remain untouched
"""

import argparse
import json
from pathlib import Path
import av
import imagehash
import numpy as np
import pandas as pd


def adaptive_sample_video(
    video_path: Path,
    out_dir: Path,
    video_id: str,
    base_fps: float = 0.5,
    motion_thresh: float = 8.0,
    scene_thresh: float = 0.35,
    dedup_hamming: int = 3,
    max_frames: int = 30,
) -> tuple[dict, list[dict]]:
    try:
        container = av.open(str(video_path))
        vstream = container.streams.video[0]
    except Exception as e:
        return {"video_id": video_id, "status": f"error: {e}", "frames_extracted": 0}, []

    native_fps = float(vstream.average_rate) if vstream.average_rate else 25.0
    if native_fps <= 0 or native_fps > 240:
        native_fps = 25.0
    time_base = float(vstream.time_base) if vstream.time_base else (1.0 / native_fps)
    base_step = max(1, int(round(native_fps / max(base_fps, 0.05))))
    # Evaluate motion/scene every ~0.25s
    check_step = max(1, int(round(native_fps * 0.25)))

    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    prev_small = None
    prev_hist = None
    prev_hash = None
    frame_idx = 0
    extracted = 0

    try:
        for frame in container.decode(video=0):
            if frame_idx % check_step == 0 or frame_idx % base_step == 0:
                pil_img = frame.to_image()
                small = np.asarray(pil_img.resize((160, 90)), dtype=np.float32)
                # Compute 16-bin normalized RGB histogram
                hist_r = np.histogram(small[:, :, 0], bins=16, range=(0, 256))[0]
                hist_g = np.histogram(small[:, :, 1], bins=16, range=(0, 256))[0]
                hist_b = np.histogram(small[:, :, 2], bins=16, range=(0, 256))[0]
                hist = np.concatenate([hist_r, hist_g, hist_b]).astype(np.float32)
                hist /= (hist.sum() + 1e-6)

                mad = float(np.mean(np.abs(small - prev_small))) if prev_small is not None else 999.0
                scene_dist = float(np.sum(np.abs(hist - prev_hist))) if prev_hist is not None else 999.0

                trigger = None
                if frame_idx == 0:
                    trigger = "initial_frame"
                elif scene_dist >= scene_thresh:
                    trigger = "scene_change"
                elif mad >= motion_thresh:
                    trigger = "motion_spike"
                elif frame_idx % base_step == 0:
                    trigger = "base_fps"

                prev_small = small
                prev_hist = hist

                if trigger is not None:
                    cur_hash = imagehash.dhash(pil_img)
                    if prev_hash is not None and trigger == "base_fps" and (cur_hash - prev_hash) < dedup_hamming:
                        frame_idx += 1
                        continue
                    prev_hash = cur_hash

                    ts_s = float(frame.pts * time_base) if frame.pts is not None else (frame_idx / native_fps)
                    ts_ms = ts_s * 1000.0
                    fname = f"{video_id}_f{frame_idx:06d}_t{int(round(ts_ms)):08d}ms_{trigger}.jpg"
                    pil_img.save(out_dir / fname, format="JPEG", quality=92)
                    records.append({
                        "video_id": video_id,
                        "source_file": video_path.name,
                        "frame_index": frame_idx,
                        "timestamp_ms": round(ts_ms, 2),
                        "timestamp_s": round(ts_s, 3),
                        "trigger_reason": trigger,
                        "motion_mad": round(mad, 3) if mad < 900 else None,
                        "scene_l1_dist": round(scene_dist, 4) if scene_dist < 900 else None,
                        "dhash": str(cur_hash),
                        "frame_filename": fname,
                    })
                    extracted += 1
                    if max_frames and extracted >= max_frames:
                        break
            frame_idx += 1
    finally:
        container.close()

    summary = {
        "video_id": video_id,
        "source_file": str(video_path),
        "native_fps": round(native_fps, 3),
        "frames_extracted": extracted,
    }
    return summary, records


def main():
    parser = argparse.ArgumentParser(description="Suraksha Adaptive Motion & Scene-Change Video Sampler")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-fps", type=float, default=0.5)
    parser.add_argument("--motion-thresh", type=float, default=8.0)
    parser.add_argument("--scene-thresh", type=float, default=0.35)
    parser.add_argument("--dedup-hamming", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=25)
    args = parser.parse_args()

    exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = [p for p in sorted(args.input_dir.rglob("*")) if p.is_file() and p.suffix.lower() in exts]
    all_recs = []
    summaries = []
    for v in videos:
        vid = v.stem.replace(" ", "_")
        s, recs = adaptive_sample_video(
            v, args.output_dir / vid, vid,
            base_fps=args.base_fps, motion_thresh=args.motion_thresh,
            scene_thresh=args.scene_thresh, dedup_hamming=args.dedup_hamming,
            max_frames=args.max_frames,
        )
        summaries.append(s)
        all_recs.extend(recs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "base_fps": args.base_fps,
        "motion_thresh": args.motion_thresh,
        "scene_thresh": args.scene_thresh,
        "dedup_hamming": args.dedup_hamming,
        "max_frames": args.max_frames,
        "videos_processed": len(videos),
        "total_frames_extracted": len(all_recs),
    }
    (args.output_dir / "adaptive_sampling_config.json").write_text(json.dumps(cfg, indent=2))
    if all_recs:
        pd.DataFrame(all_recs).to_csv(args.output_dir / "adaptive_frames_index.csv", index=False)
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()

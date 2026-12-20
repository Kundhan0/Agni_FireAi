#!/usr/bin/env python3
"""
Phase 5: Configurable Video Frame Extraction Utility for Suraksha Camera Pipeline.

Uses PyAV (FFmpeg bindings) + Pillow for crash-free decoding across MJPEG, rawvideo,
MPEG4, and H.264 streams.

Features:
- Extracts frames at configurable sampling rates (target_fps).
- Preserves source video identifiers and exact frame timestamps (ms & seconds).
- Avoids excessive duplicate frames via perceptual hash (dhash) Hamming threshold.
- Saves extraction configuration JSON alongside extracted frames.
- Keeps original videos unchanged; supports variable video FPS and large files.
"""

import argparse
import json
from pathlib import Path
import av
import imagehash
import pandas as pd


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    video_id: str,
    target_fps: float = 0.5,
    max_frames: int = 10,
    dedup_hamming_thresh: int = 4,
    save_images: bool = True,
) -> dict:
    try:
        container = av.open(str(video_path))
        vstream = container.streams.video[0]
    except Exception as e:
        return {"video_id": video_id, "status": f"error_open: {e}", "frames_extracted": 0}

    native_fps = float(vstream.average_rate) if vstream.average_rate else 25.0
    if native_fps <= 0 or native_fps > 240:
        native_fps = 25.0
    w, h = vstream.codec_context.width, vstream.codec_context.height
    dur = float(container.duration / av.time_base) if container.duration else 0.0
    total_frames = int(vstream.frames or round(dur * native_fps))
    time_base = float(vstream.time_base) if vstream.time_base else (1.0 / native_fps)

    step = max(1, int(round(native_fps / max(target_fps, 0.01))))
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    prev_hash = None
    frame_idx = 0
    extracted = 0

    try:
        for frame in container.decode(video=0):
            if frame_idx % step == 0:
                ts_s = float(frame.pts * time_base) if frame.pts is not None else (frame_idx / native_fps)
                ts_ms = ts_s * 1000.0
                pil_img = frame.to_image()
                cur_hash = imagehash.dhash(pil_img)
                if prev_hash is not None and (cur_hash - prev_hash) < dedup_hamming_thresh:
                    frame_idx += 1
                    continue
                prev_hash = cur_hash

                fname = f"{video_id}_f{frame_idx:06d}_t{int(round(ts_ms)):08d}ms.jpg"
                if save_images:
                    pil_img.save(out_dir / fname, format="JPEG", quality=92)
                records.append({
                    "video_id": video_id,
                    "source_file": video_path.name,
                    "frame_index": frame_idx,
                    "timestamp_ms": round(ts_ms, 2),
                    "timestamp_s": round(ts_s, 3),
                    "dhash": str(cur_hash),
                    "frame_filename": fname,
                })
                extracted += 1
                if max_frames and extracted >= max_frames:
                    break
            frame_idx += 1
    except Exception as e:
        return {
            "video_id": video_id,
            "source_file": str(video_path),
            "status": f"partial_decode: {e}",
            "frames_extracted": extracted,
            "records": records,
        }
    finally:
        container.close()

    return {
        "video_id": video_id,
        "source_file": str(video_path),
        "native_fps": round(native_fps, 3),
        "total_frames": total_frames,
        "resolution": f"{w}x{h}",
        "frames_extracted": extracted,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Suraksha Configurable Video Frame Extractor")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing videos")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for extracted frames")
    parser.add_argument("--target-fps", type=float, default=0.5, help="Target sampling FPS (default: 0.5)")
    parser.add_argument("--max-frames-per-video", type=int, default=10, help="Cap frames per video (0=unlimited)")
    parser.add_argument("--dedup-thresh", type=int, default=4, help="Min dhash Hamming distance to keep frame")
    args = parser.parse_args()

    exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = [p for p in sorted(args.input_dir.rglob("*")) if p.is_file() and p.suffix.lower() in exts and "__MACOSX" not in str(p)]
    all_records = []

    for v in videos:
        vid = v.stem.replace(" ", "_")
        res = extract_video_frames(
            v, args.output_dir / vid, vid,
            target_fps=args.target_fps,
            max_frames=args.max_frames_per_video,
            dedup_hamming_thresh=args.dedup_thresh,
        )
        all_records.extend(res.pop("records", []))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "target_fps": args.target_fps,
        "max_frames_per_video": args.max_frames_per_video,
        "dedup_hamming_thresh": args.dedup_thresh,
        "videos_processed": len(videos),
        "total_frames_extracted": len(all_records),
    }
    (args.output_dir / "extraction_config.json").write_text(json.dumps(cfg, indent=2))
    if all_records:
        pd.DataFrame(all_records).to_csv(args.output_dir / "frames_index.csv", index=False)
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()

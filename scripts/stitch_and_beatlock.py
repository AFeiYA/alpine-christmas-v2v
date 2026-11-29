#!/usr/bin/env python3
"""Overlap-blend 17 photoreal V2V chunks, resample to 30fps 1280x720, composite Blender Emit pass
for millisecond beat-sync sharpness, and mux lossless master audio.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

PACK_DIR = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=PACK_DIR / "chunks_manifest.json")
    ap.add_argument("--chunks-dir", type=Path, default=PACK_DIR / "outputs")
    ap.add_argument("--chunk-suffix", type=str, default="_ai.mp4", help="e.g. _ai.mp4 or _rgb.mp4 for dry-run")
    ap.add_argument("--emit-video", type=Path, default=PACK_DIR / "passes" / "emit_pass_75s_30fps.mp4")
    ap.add_argument("--audio", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=PACK_DIR / "final" / "alpine_christmas_photoreal_75s_30fps.mp4")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--emit-weight", type=float, default=0.22, help="0.0 disables Emit beat-lock overlay")
    ap.add_argument("--crf", type=int, default=17)
    return ap.parse_args()


def _read_video_rgb(path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"scale={width}:{height}:flags=lanczos,format=rgb24",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"Decoded 0 frames from {path}")
    return np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, height, width, 3)).copy()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    chunks = manifest["chunks"]
    c_fps = int(manifest["chunk_fps"])
    c_w = int(chunks[0]["width"])
    c_h = int(chunks[0]["height"])
    total_dur = float(manifest["total_duration"])
    audio_path = args.audio or (PACK_DIR / manifest["audio_file"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stitched_raw = args.out.parent / f"_stitched_{c_fps}fps_tmp.mp4"

    # 1. Load and cosine-crossfade all 17 chunks at native chunk resolution (832x480 @ 16fps)
    acc: np.ndarray | None = None
    for ch in chunks:
        cid = int(ch["chunk_id"])
        clip_path = args.chunks_dir / f"chunk_{cid:02d}{args.chunk_suffix}"
        if not clip_path.exists():
            raise FileNotFoundError(f"Missing chunk video: {clip_path}")
        frames = _read_video_rgb(clip_path, c_w, c_h)
        overlap = int(ch["overlap_frames"])

        if acc is None:
            acc = frames
        else:
            ov = min(overlap, len(acc), len(frames))
            if ov > 0:
                w = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / float(ov)))
                w = w.reshape((ov, 1, 1, 1))
                tail = acc[-ov:].astype(np.float32)
                head = frames[:ov].astype(np.float32)
                blended = np.clip(tail * (1.0 - w) + head * w + 0.5, 0.0, 255.0).astype(np.uint8)
                acc = np.concatenate([acc[:-ov], blended, frames[ov:]], axis=0)
            else:
                acc = np.concatenate([acc, frames], axis=0)
        print(f"[Stitched Chunk {cid:02d}] overlap={overlap}f -> total_frames={len(acc)} ({len(acc)/c_fps:.2f}s)")

    assert acc is not None
    # Encode stitched 16fps master
    enc_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{c_w}x{c_h}",
        "-r",
        str(c_fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        str(stitched_raw),
    ]
    subprocess.run(enc_cmd, input=acc.tobytes(), check=True)

    # 2. Upscale to target 30fps + screen-composite pure-light Emit pass + mux lossless master WAV
    w_emit = max(0.0, min(1.0, float(args.emit_weight)))
    if w_emit > 0.0 and args.emit_video.exists():
        fc = (
            f"[0:v]fps={args.fps},scale={args.width}:{args.height}:flags=lanczos,format=gbrp[base];"
            f"[1:v]fps={args.fps},scale={args.width}:{args.height}:flags=bilinear,format=gbrp[em];"
            f"[base][em]blend=all_mode=screen:all_opacity={w_emit:.3f},format=yuv420p[vout]"
        )
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(stitched_raw),
            "-i",
            str(args.emit_video),
            "-i",
            str(audio_path),
            "-filter_complex",
            fc,
            "-map",
            "[vout]",
            "-map",
            "2:a",
            "-t",
            f"{total_dur:.3f}",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-crf",
            str(args.crf),
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-shortest",
            str(args.out),
        ]
    else:
        vf = f"fps={args.fps},scale={args.width}:{args.height}:flags=lanczos,format=yuv420p"
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(stitched_raw),
            "-i",
            str(audio_path),
            "-vf",
            vf,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-t",
            f"{total_dur:.3f}",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-crf",
            str(args.crf),
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-shortest",
            str(args.out),
        ]
    subprocess.run(mux_cmd, check=True)
    stitched_raw.unlink(missing_ok=True)
    print(f"[Final Photoreal Master] {args.out} (emit_weight={w_emit:.2f})")


if __name__ == "__main__":
    main()

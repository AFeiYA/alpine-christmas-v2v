#!/usr/bin/env python3
"""Resumable ComfyUI Batch Driver for Alpine Christmas Awakening Photoreal V2V (Colab / Local).

Templated Node IDs in workflows/wan_vace_depth_v2v_api.json:
  "1"  : UNETLoader (unet_name, weight_dtype)
  "4"  : CLIPTextEncode Positive (text)
  "5"  : CLIPTextEncode Negative (text)
  "6"  : VHS_LoadVideo control input (video filename in ComfyUI/input)
  "7"  : LoadImage continuity reference frame (image filename in ComfyUI/input)
  "8"  : WanVaceToVideo (width, height, length, strength)
  "10" : KSampler (seed, steps, cfg)
  "13" : VHS_VideoCombine output (filename_prefix)
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PACK_DIR / "chunks_manifest.json"
DEFAULT_WORKFLOW = PACK_DIR / "workflows" / "wan_vace_depth_v2v_api.json"
DEFAULT_OUTPUTS = PACK_DIR / "outputs"

MODEL_TIERS = {
    "14b_q5_gguf": {
        "loader": "UnetLoaderGGUF",
        "unet_name": "Wan2.1_14B_VACE-Q5_K_M.gguf",
        "weight_dtype": None,
        "steps": 20,
    },
    "14b_q4_gguf": {
        "loader": "UnetLoaderGGUF",
        "unet_name": "Wan2.1_14B_VACE-Q4_K_M.gguf",
        "weight_dtype": None,
        "steps": 20,
    },
    "14b_fp8": {
        "loader": "UNETLoader",
        "unet_name": "wan2.1_vace_14B_fp16.safetensors",
        "weight_dtype": "fp8_e4m3fn_fast",
        "steps": 24,
    },
    "1.3b": {
        "loader": "UNETLoader",
        "unet_name": "wan2.1_vace_1.3B_fp16.safetensors",
        "weight_dtype": "default",
        "steps": 22,
    },
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=str, default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input-dir", type=Path, default=Path("/content/ComfyUI/input"))
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    ap.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS)
    ap.add_argument("--model-tier", choices=list(MODEL_TIERS.keys()), default="14b_q5_gguf")
    ap.add_argument(
        "--control-source",
        choices=["gray_beat", "depth_emit", "depth", "rgb_depth_blend"],
        default="gray_beat",
    )
    ap.add_argument("--vace-strength", type=float, default=0.72)
    ap.add_argument("--steps", type=int, default=0, help="Override sampler steps (0 = tier default)")
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--only-chunk", type=int, default=-1, help="Run a single chunk (e.g. 0 for 5s Phase A test)")
    ap.add_argument("--start-chunk", type=int, default=0)
    ap.add_argument("--end-chunk", type=int, default=999)
    ap.add_argument("--force", action="store_true", help="Overwrite already-completed chunks")
    ap.add_argument("--poll-sec", type=float, default=4.0)
    return ap.parse_args()


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_artifact(server: str, meta: dict, dst_path: Path) -> None:
    params = urllib.parse.urlencode(
        {
            "filename": meta["filename"],
            "subfolder": meta.get("subfolder", ""),
            "type": meta.get("type", "output"),
        }
    )
    url = f"{server}/view?{params}"
    with urllib.request.urlopen(url, timeout=180) as resp, open(dst_path, "wb") as f:
        shutil.copyfileobj(resp, f)


def _extract_last_frame(video_path: Path, out_png: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-sseof",
            "-0.25",
            "-i",
            str(video_path),
            "-update",
            "1",
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
    )


def _prepare_control_video(
    rgb_path: Path,
    depth_path: Path,
    emit_path: Path,
    ch: dict,
    dst_path: Path,
    mode: str,
) -> None:
    if mode == "depth":
        shutil.copy2(depth_path, dst_path)
        return
    if mode == "gray_beat":
        # Official Wan 2.1 VACE grayscale luminance control:
        # 100% preserves exact millisecond beat-synced lamp/window/bulb ignition & shadows,
        # strips 100% of flat 3D colors, and lightly softens low-poly facets so 14B paints photoreal textures.
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(rgb_path),
                "-vf",
                "format=gray,gblur=sigma=0.8,format=yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                str(dst_path),
            ],
            check=True,
        )
        return
    if mode == "depth_emit":
        t_start = float(ch["t_start"])
        dur = float(ch["t_end"]) - t_start + 0.10
        w, h, nf, fps = int(ch["width"]), int(ch["height"]), int(ch["num_frames"]), int(ch["fps"])
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(depth_path),
                "-ss",
                f"{t_start:.4f}",
                "-t",
                f"{dur:.4f}",
                "-i",
                str(emit_path),
                "-filter_complex",
                f"[0:v]format=gbrp,lutrgb=r='val*0.50':g='val*0.54':b='val*0.62'[d];"
                f"[1:v]fps={fps},scale={w}:{h}:flags=bilinear,format=gbrp[e];"
                f"[d][e]blend=all_mode=screen,format=yuv420p[v]",
                "-map",
                "[v]",
                "-frames:v",
                str(nf),
                "-c:v",
                "libx264",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                str(dst_path),
            ],
            check=True,
        )
        return
    # Blend 70% structural depth + 30% luminance/light ignition from RGB driver
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(depth_path),
            "-i",
            str(rgb_path),
            "-filter_complex",
            "[0:v]format=yuv420p[d];[1:v]format=yuv420p[r];[d][r]blend=all_expr='0.70*A+0.30*B'",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            str(dst_path),
        ],
        check=True,
    )


def _extract_video_output(history_entry: dict, output_node_id: str) -> dict:
    outputs = history_entry.get("outputs", {})
    node_out = outputs.get(output_node_id, {})
    for key in ("gifs", "videos", "images"):
        items = node_out.get(key)
        if items:
            return items[0]
    raise RuntimeError(f"No video output found under node {output_node_id}: {node_out}")


def main() -> None:
    args = parse_args()
    server = args.server.rstrip("/")
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    args.comfy_input_dir.mkdir(parents=True, exist_ok=True)

    # Health check ComfyUI
    stats = _http_json(f"{server}/system_stats")
    devs = stats.get("devices", [])
    print(f"[ComfyUI Online] {server} | devices={[(d.get('name'), round(d.get('vram_total', 0)/1e9, 1)) for d in devs]}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base_wf = json.loads(args.workflow.read_text(encoding="utf-8"))
    tier = MODEL_TIERS[args.model_tier]
    steps = args.steps if args.steps > 0 else tier["steps"]

    chunks = manifest["chunks"]
    if args.only_chunk >= 0:
        selected = [c for c in chunks if c["chunk_id"] == args.only_chunk]
    else:
        selected = [c for c in chunks if args.start_chunk <= c["chunk_id"] <= args.end_chunk]

    for ch in selected:
        cid = int(ch["chunk_id"])
        out_mp4 = args.outputs_dir / f"chunk_{cid:02d}_ai.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 10_000 and not args.force:
            print(f"[Skip Chunk {cid:02d}] Already completed: {out_mp4}")
            continue

        # 1. Stage control video into ComfyUI/input/
        ctrl_name = f"v2v_ctrl_{cid:02d}.mp4"
        ctrl_dst = args.comfy_input_dir / ctrl_name
        _prepare_control_video(
            PACK_DIR / ch["rgb_file"],
            PACK_DIR / ch["depth_file"],
            PACK_DIR / manifest["emit_pass_file"],
            ch,
            ctrl_dst,
            args.control_source,
        )

        # 2. Stage continuity reference frame (last frame of chunk cid-1, else chunk's photoreal style ref)
        ref_name = f"v2v_ref_{cid:02d}.png"
        ref_dst = args.comfy_input_dir / ref_name
        prev_ai = args.outputs_dir / f"chunk_{cid - 1:02d}_ai.mp4"
        if cid > 0 and prev_ai.exists():
            _extract_last_frame(prev_ai, ref_dst)
        else:
            ref_src = PACK_DIR / ch["init_ref_still"]
            shutil.copy2(ref_src, ref_dst)

        # 3. Patch API workflow (auto-switch UNETLoader vs UnetLoaderGGUF)
        wf = copy.deepcopy(base_wf)
        if tier["loader"] == "UnetLoaderGGUF":
            wf["1"] = {
                "class_type": "UnetLoaderGGUF",
                "inputs": {
                    "unet_name": tier["unet_name"],
                },
                "_meta": {"title": "Load Wan 2.1 VACE 14B GGUF"},
            }
        else:
            wf["1"]["class_type"] = "UNETLoader"
            wf["1"]["inputs"] = {
                "unet_name": tier["unet_name"],
                "weight_dtype": tier["weight_dtype"],
            }
        wf["4"]["inputs"]["text"] = ch["prompt"]
        wf["5"]["inputs"]["text"] = ch["negative_prompt"]
        wf["6"]["inputs"]["video"] = ctrl_name
        wf["6"]["inputs"]["custom_width"] = int(ch["width"])
        wf["6"]["inputs"]["custom_height"] = int(ch["height"])
        wf["6"]["inputs"]["frame_load_cap"] = int(ch["num_frames"])
        wf["7"]["inputs"]["image"] = ref_name
        wf["8"]["inputs"]["width"] = int(ch["width"])
        wf["8"]["inputs"]["height"] = int(ch["height"])
        wf["8"]["inputs"]["length"] = int(ch["num_frames"])
        wf["8"]["inputs"]["strength"] = float(args.vace_strength)
        wf["10"]["inputs"]["seed"] = int(ch["seed"])
        wf["10"]["inputs"]["steps"] = int(steps)
        wf["10"]["inputs"]["cfg"] = float(args.cfg)
        wf["13"]["inputs"]["filename_prefix"] = f"alpine_v2v_chunk_{cid:02d}"

        print(f"[Submitting Chunk {cid:02d}] tier={args.model_tier} ctrl={args.control_source} ref={ref_name} ...")
        t_sub = time.time()
        resp = _http_json(f"{server}/prompt", {"prompt": wf})
        prompt_id = resp["prompt_id"]

        # 4. Poll /history until completion or error
        while True:
            hist = _http_json(f"{server}/history/{prompt_id}")
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error on chunk {cid:02d}: {status}")
                art = _extract_video_output(entry, "13")
                _download_artifact(server, art, out_mp4)
                print(f"[Completed Chunk {cid:02d}] -> {out_mp4} in {time.time() - t_sub:.1f}s")
                break
            time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()

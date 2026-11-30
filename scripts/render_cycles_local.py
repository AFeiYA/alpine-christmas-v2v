#!/usr/bin/env python3
"""Resumable Blender 5.3+ Cycles GPU renderer for Windows (OptiX/CUDA/HIP), macOS (Metal), or CPU.

Example (Windows PowerShell):
  blender --background blend\\alpine_christmas_village_v7_cycles.blend --python-exit-code 1 --python scripts\\render_cycles_local.py -- --out-dir cycles_v7_frames --samples 36 --start 1 --end 2248
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Resumable Cycles GPU animation renderer")
    ap.add_argument("--out-dir", default="./cycles_v7_frames", help="Output PNG folder")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=2248)
    ap.add_argument(
        "--backend",
        choices=["auto", "OPTIX", "CUDA", "HIP", "METAL", "CPU"],
        default="auto",
        help="GPU compute backend (auto tries OPTIX -> CUDA -> HIP -> METAL)",
    )
    ap.add_argument(
        "--compositor-device",
        choices=["AUTO", "CPU", "GPU"],
        default="CPU",
        help="Compositor device (CPU avoids headless EGL errors; GPU also works on Windows desktop)",
    )
    return ap.parse_args(argv)


def configure_device(backend: str) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    if backend == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"

    order = [backend] if backend != "auto" else ["OPTIX", "CUDA", "HIP", "METAL"]
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is not None:
        cp = prefs.preferences
        for cand in order:
            try:
                cp.compute_device_type = cand
                cp.refresh_devices()
                gpus = [d for d in cp.devices if d.type == cand]
                if gpus:
                    for d in cp.devices:
                        d.use = d.type == cand
                    scene.cycles.device = "GPU"
                    return f"GPU ({cand}: {', '.join(d.name for d in gpus)})"
            except Exception:
                continue

    scene.cycles.device = "CPU"
    return "CPU (fallback)"


def main() -> None:
    args = parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    scene = bpy.context.scene
    device_desc = configure_device(args.backend)

    # Resolution & fast PNG output (render 3D directly, ignore VSE audio strip)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 1
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = True

    if hasattr(scene.render, "compositor_device") and args.compositor_device in ("CPU", "GPU"):
        scene.render.compositor_device = args.compositor_device

    # Preserve tuned V7 Cycles settings (thin atmosphere volume + motion blur + fast zero-loss bounces)
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    if hasattr(scene.cycles, "adaptive_min_samples"):
        scene.cycles.adaptive_min_samples = 8
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 1
    scene.cycles.volume_bounces = 0
    scene.cycles.volume_step_rate = 10.0
    scene.cycles.volume_max_steps = 16
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.sample_clamp_indirect = 8.0
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.42
    scene.render.motion_blur_position = "CENTER"

    # GPU OpenImageDenoise
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
    dn_items = {it.identifier for it in scene.cycles.bl_rna.properties["denoiser"].enum_items}
    if "OPENIMAGEDENOISE" in dn_items:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    elif "OPTIX" in dn_items:
        scene.cycles.denoiser = "OPTIX"

    f0 = max(1, args.start)
    f1 = max(f0, args.end)
    todo: list[tuple[int, str]] = []
    for fr in range(f0, f1 + 1):
        fp = os.path.join(out_dir, f"frame_{fr:04d}.png")
        if os.path.exists(fp) and os.path.getsize(fp) > 20_000:
            continue
        todo.append((fr, fp))

    print(
        f"[Cycles Local] {device_desc} | {args.width}x{args.height} @ {args.samples}spp | "
        f"denoising_use_gpu={getattr(scene.cycles, 'denoising_use_gpu', 'N/A')} | "
        f"compositor_device={getattr(scene.render, 'compositor_device', 'N/A')}",
        flush=True,
    )
    print(f"[Resume Check] skipping {(f1 - f0 + 1) - len(todo)} done, rendering {len(todo)} frames -> {out_dir}", flush=True)

    t_all = time.time()
    for idx, (fr, fp) in enumerate(todo):
        t0 = time.time()
        scene.frame_set(fr)
        scene.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        if (idx + 1) % 10 == 0 or idx == 0 or idx == len(todo) - 1:
            elapsed = time.time() - t_all
            avg = elapsed / float(idx + 1)
            eta_min = avg * float(len(todo) - idx - 1) / 60.0
            print(f"[Frame {fr:04d}] {idx + 1}/{len(todo)} | {dt:.2f}s | avg {avg:.2f}s/f | ETA {eta_min:.1f} min", flush=True)


if __name__ == "__main__":
    main()

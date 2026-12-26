"""Prepare and render a clean, zero-watermark 10-15s split-screen demo from Pure-MLX GNM 3D dance mesh."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_pixrenderer.config import FPS, HEIGHT, WIDTH
from mlx_pixrenderer.pipeline import PixRenderer
from mlx_pixrenderer.video import VideoWriter, read_image, read_video


def make_studio_bg(h: int, w: int, base_rgb: tuple[int, int, int] = (24, 26, 27)) -> np.ndarray:
    """Subtle dark radial gradient background matching gnm_body_clay.mp4."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h * 0.45, w * 0.5
    dist = np.sqrt(((yy - cy) / (h * 0.75)) ** 2 + ((xx - cx) / (w * 0.65)) ** 2)
    vig = np.clip(1.0 - 0.35 * dist, 0.65, 1.0)[..., None]
    center_rgb = np.array([min(255, c + 12) for c in base_rgb], dtype=np.float32)
    bg = center_rgb * vig
    return np.clip(bg, 0, 255).astype(np.uint8)


def prepare_gnm_structure(
    src_video: Path,
    out_video: Path,
    *,
    duration_s: float = 12.0,
    crop_top: int = 235,
) -> tuple[np.ndarray, float]:
    """Convert vertical gnm_body_clay.mp4 (576x1024 @ 30fps) to clean 1280x704 @ 24fps (zero stretch, zero watermark)."""
    cap = cv2.VideoCapture(str(src_video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_frames = int(round(duration_s * FPS))
    # Ensure exact 4n + 1 frames so last block ends cleanly with zero repeated frames.
    max_frames = max_frames - ((max_frames - 1) % 4)
    step = src_fps / FPS

    ok, f0 = cap.read()
    if not ok:
        raise FileNotFoundError(f"Cannot read {src_video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Sample vertical gradient along left/right edges of cropped video to eliminate any seam.
    crop_f0 = f0[crop_top:, :, ::-1].astype(np.float32)
    edge_col = 0.5 * (crop_f0[:, :4].mean(axis=1) + crop_f0[:, -4:].mean(axis=1))  # [crop_h, 3]
    src_h, src_w = f0.shape[:2]
    crop_h = src_h - crop_top
    scale = HEIGHT / float(crop_h)
    new_w = int(round(src_w * scale))
    if new_w % 2 == 1:
        new_w -= 1
    left = (WIDTH - new_w) // 2
    right = left + new_w
    edge_resized = cv2.resize(edge_col[:, None, :], (1, HEIGHT), interpolation=cv2.INTER_LINEAR)  # [H, 1, 3]
    canvas_bg = np.broadcast_to(edge_resized, (HEIGHT, WIDTH, 3)).copy()
    # Slight horizontal darken toward outer borders for cinematic depth (zero seam at left/right join).
    xx = np.arange(WIDTH, dtype=np.float32)
    dist_edge = np.maximum(0.0, np.maximum(left - xx, xx - right)) / max(1.0, float(left))
    canvas_bg *= (1.0 - 0.12 * dist_edge)[None, :, None]
    ramp = np.ones((HEIGHT, new_w, 1), dtype=np.float32)
    feather = 36
    ramp[:, :feather, 0] = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    ramp[:, -feather:, 0] = np.linspace(1.0, 0.0, feather, dtype=np.float32)

    frames = []
    idx = 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        while round(len(frames) * step) == idx and len(frames) < max_frames:
            rgb = cv2.cvtColor(bgr[crop_top:, :], cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (new_w, HEIGHT), interpolation=cv2.INTER_AREA)
            comp = canvas_bg.astype(np.float32).copy()
            comp[:, left : left + new_w] = comp[:, left : left + new_w] * (1.0 - ramp) + resized.astype(np.float32) * ramp
            frames.append(np.clip(np.round(comp), 0, 255).astype(np.uint8))
        idx += 1
    cap.release()
    arr = np.stack(frames)
    with VideoWriter(out_video, fps=FPS) as writer:
        writer.write(arr)
    print(f"[GNM] Prepared {len(arr)} frames ({len(arr)/FPS:.2f}s @ {FPS}fps) -> {out_video}")
    return arr, float(FPS)


def build_split_screen(
    left_frames: np.ndarray,
    right_frames: np.ndarray,
    out_path: Path,
    fps: float = FPS,
) -> None:
    """Clean zero-watermark side-by-side split-screen (1280x704 or 1920x528? Keep crisp 1920x528 or 2560x704!).

    Using 2560x704 keeps EVERY pixel of both the 1280x704 GNM structure and 1280x704 PixRenderer output lossless.
    Also save a compact 1280x704 crop-split centered on the dancer for X feed preview (zero watermark, zero stretch!).
    """
    n = min(len(left_frames), len(right_frames))
    # Full lossless side-by-side 2560x704
    with VideoWriter(out_path, fps=fps) as writer:
        sep = np.full((HEIGHT, 4, 3), 255, dtype=np.uint8)
        for i in range(n):
            frame = np.concatenate([left_frames[i], sep, right_frames[i]], axis=1)
            writer.write(frame[None])

    # Social-ready 1280x704 split (center 638px of each side -> dancer centered in BOTH halves, zero stretch!)
    social_path = out_path.with_name(out_path.stem + "_1280x704.mp4")
    half = (WIDTH - 4) // 2  # 638
    cx = WIDTH // 2
    x0, x1 = cx - half // 2, cx + half // 2
    sep_s = np.full((HEIGHT, 4, 3), 240, dtype=np.uint8)
    with VideoWriter(social_path, fps=fps, crf=18) as writer:
        for i in range(n):
            frame = np.concatenate([left_frames[i, :, x0:x1], sep_s, right_frames[i, :, x0:x1]], axis=1)
            writer.write(frame[None])
    print(f"[GNM] Wrote split-screen: {out_path} ({2*WIDTH+4}x{HEIGHT}) and {social_path} ({WIDTH}x{HEIGHT})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-video", required=True, help="Path to 3D clay/mesh dance video")
    p.add_argument("--out-dir", default=str(ROOT / "outputs/gnm_demo"))
    p.add_argument("--duration", type=float, default=14.5)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--weights")
    p.add_argument("--t5-dir")
    p.add_argument("--prompt", default="A sleek futuristic white ceramic humanoid dancer with glowing teal mechanical joints, smooth dark glass visor face, wearing a fitted cropped silver jacket and athletic trousers, dancing gracefully with expressive hand gestures in a minimalist sunlit concrete studio with soft natural shadows. Full-body static camera shot, photorealistic cinematic film, crisp lighting.")
    p.add_argument("--first-frame")
    p.add_argument("--reference-image")
    p.add_argument("--strength", type=float, default=0.75)
    p.add_argument("--quantize-bits", type=int, choices=(4, 8), default=None)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="robot")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    struct_path = out_dir / f"gnm_structure_{int(round(args.duration))}s.mp4"

    if args.prepare_only or not struct_path.is_file():
        structure, fps = prepare_gnm_structure(Path(args.src_video), struct_path, duration_s=args.duration)
        cv2.imwrite(str(out_dir / "gnm_structure_f0.png"), cv2.cvtColor(structure[0], cv2.COLOR_RGB2BGR))
    else:
        structure, fps = read_video(struct_path, fps=FPS)

    if args.prepare_only:
        return

    assert args.weights and args.t5_dir, "--weights and --t5-dir required for rendering"
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    renderer = PixRenderer.from_pretrained(
        args.weights,
        t5_dir=args.t5_dir,
        prompt_cache_dir=str(out_dir / "prompt_cache"),
        dtype="bfloat16",
        quantize_bits=args.quantize_bits,
        readout_dtype="bfloat16",
    )
    opts = {
        "prompt": args.prompt,
        "strength": args.strength,
        "seed": args.seed,
        "fast": args.fast,
    }
    if args.first_frame:
        opts["first_frame"] = read_image(args.first_frame)
    if args.reference_image:
        opts["reference_image"] = read_image(args.reference_image)

    rendered_chunks = []
    timings = []
    tr0 = time.perf_counter()
    done = 0
    raw_out = out_dir / f"gnm_{args.tag}_render.mp4"
    with VideoWriter(raw_out, fps=fps) as writer:
        for i, (frames, timing) in enumerate(renderer.iterate(structure, **opts)):
            writer.write(frames)
            rendered_chunks.append(frames)
            timings.append({"frames": int(len(frames)), **timing})
            done += len(frames)
            print(
                f"[GNM-{args.tag} blk {i}] +{len(frames):2d}f ({done}/{len(structure)}) | "
                f"dit={timing['dit_ms']:.0f}ms readout={timing['readout_ms']:.0f}ms total={timing['total_ms']:.0f}ms",
                flush=True,
            )
    render_s = time.perf_counter() - tr0
    peak_gib = mx.get_peak_memory() / 1024**3
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
    rendered = np.concatenate(rendered_chunks, axis=0)

    split_path = out_dir / f"gnm_{args.tag}_split.mp4"
    build_split_screen(structure, rendered, split_path, fps=fps)

    # Save contact sheet PNG for quick visual inspection (5 evenly spaced frames).
    idxs = np.linspace(0, len(rendered) - 1, 5, dtype=int)
    rows = []
    for ix in idxs:
        pair = np.concatenate([structure[ix], rendered[ix]], axis=1)
        rows.append(cv2.resize(pair, (1280, 352), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(out_dir / f"gnm_{args.tag}_sheet.png"), cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR))

    meta = {
        "tag": args.tag,
        "frames": int(len(rendered)),
        "duration_s": round(len(rendered) / fps, 2),
        "strength": args.strength,
        "quantize_bits": args.quantize_bits,
        "fast": args.fast,
        "render_s": round(render_s, 2),
        "avg_fps": round(len(rendered) / render_s, 3),
        "steady_fps": round(
            sum(t["frames"] for t in timings[1:]) / (sum(t["total_ms"] for t in timings[1:]) / 1000.0), 3
        )
        if len(timings) > 1
        else 0.0,
        "peak_mlx_gib": round(peak_gib, 2),
        "rss_max_gib": round(rss_gib, 2),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "per_block": timings,
    }
    (out_dir / f"gnm_{args.tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[GNM-{args.tag}] DONE: {json.dumps({k: v for k, v in meta.items() if k != 'per_block'})}", flush=True)


if __name__ == "__main__":
    main()

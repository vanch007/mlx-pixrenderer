"""CLI entry point for pure MLX PixRenderer."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from .config import DEFAULT_T5_REPO, DEFAULT_WEIGHTS_REPO, FPS
from .pipeline import PixRenderer
from .video import VideoWriter, read_image, read_video


def main() -> None:
    p = argparse.ArgumentParser(description="Pure Apple Silicon MLX PixRenderer")
    p.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS_REPO,
        help="Hugging Face repo ID or local folder (default: vanch007/PixRenderer-MLX-Q8)",
    )
    p.add_argument(
        "--t5-dir",
        default=DEFAULT_T5_REPO,
        help="Hugging Face repo ID or local folder with t5.safetensors & tokenizer/",
    )
    p.add_argument("--prompt-cache-dir", help="Optional folder to cache encoded [L, 4096] prompt embeddings")
    p.add_argument("--structure", required=True, help="Structure video path")
    p.add_argument("--prompt", required=True, help="Prompt string or .txt file")
    look = p.add_mutually_exclusive_group()
    look.add_argument("--first-frame", help="First frame image")
    look.add_argument("--reference-image", help="Reference style/character image")
    p.add_argument("--out", default="render.mp4")
    p.add_argument("--side-by-side", action="store_true")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--fit-mode", choices=("stretch", "crop", "pad"), default="stretch")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--quantize-bits", type=int, choices=(4, 8), default=None)
    p.add_argument("--quantize-group-size", type=int, default=64)
    p.add_argument("--readout-dtype", default="bfloat16")
    args = p.parse_args()

    prompt = Path(args.prompt).read_text(encoding="utf-8").strip() if args.prompt.endswith(".txt") else args.prompt
    structure, fps = read_video(args.structure, max_frames=args.max_frames, fit_mode=args.fit_mode, fps=FPS)
    opts = {"prompt": prompt, "strength": args.strength, "seed": args.seed, "fast": args.fast}
    if args.first_frame:
        opts["first_frame"] = read_image(args.first_frame, fit_mode=args.fit_mode)
    if args.reference_image:
        opts["reference_image"] = read_image(args.reference_image, fit_mode=args.fit_mode)

    mx.reset_peak_memory()
    t_load0 = time.perf_counter()
    renderer = PixRenderer.from_pretrained(
        args.weights,
        t5_dir=args.t5_dir,
        prompt_cache_dir=args.prompt_cache_dir,
        dtype=args.dtype,
        quantize_bits=args.quantize_bits,
        quantize_group_size=args.quantize_group_size,
        readout_dtype=args.readout_dtype,
    )
    print(f"Loaded model in {time.perf_counter() - t_load0:.2f}s (peak={mx.get_peak_memory()/1024**3:.2f} GiB)")

    t_run0 = time.perf_counter()
    done = 0
    steady_frames = 0
    steady_s = 0.0
    with VideoWriter(args.out, fps=fps) as writer:
        for i, (frames, timing) in enumerate(renderer.iterate(structure, **opts)):
            src = structure[done : done + len(frames)]
            writer.write(np.concatenate([src, frames], axis=2) if args.side_by_side else frames)
            done += len(frames)
            if i >= 1:
                steady_frames += len(frames)
                steady_s += timing["total_ms"] / 1000.0
            print(
                f"[blk {i}] +{len(frames):2d}f ({done}/{len(structure)}) | "
                f"struct={timing['structure_ms']:.0f}ms dit={timing['dit_ms']:.0f}ms "
                f"readout={timing['readout_ms']:.0f}ms total={timing['total_ms']:.0f}ms",
                flush=True,
            )
    total_s = time.perf_counter() - t_run0
    steady_fps = steady_frames / steady_s if steady_s > 0 else 0.0
    print(
        f"Done: {done} frames in {total_s:.2f}s ({done/total_s:.2f} avg FPS, {steady_fps:.2f} steady FPS) | "
        f"MLX peak={mx.get_peak_memory()/1024**3:.2f} GiB | wrote {args.out}"
    )


if __name__ == "__main__":
    main()

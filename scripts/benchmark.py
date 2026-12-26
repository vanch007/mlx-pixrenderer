"""Hard-numbers benchmark suite for pure MLX PixRenderer on Apple Silicon."""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_pixrenderer.config import FPS
from mlx_pixrenderer.pipeline import PixRenderer
from mlx_pixrenderer.video import VideoWriter, read_image, read_video


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def run_config(
    *,
    label: str,
    weights: str,
    t5_dir: str | None,
    prompt_cache: str,
    structure: np.ndarray,
    first_frame: np.ndarray | None,
    prompt: str,
    quantize_bits: int | None,
    group_size: int,
    fast: bool,
    seed: int,
    out_video: Path | None,
    side_by_side: bool,
    ref_frames: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    renderer = PixRenderer.from_pretrained(
        weights,
        t5_dir=t5_dir,
        prompt_cache_dir=prompt_cache,
        dtype="bfloat16",
        quantize_bits=quantize_bits,
        quantize_group_size=group_size,
        readout_dtype="bfloat16",
    )
    load_s = time.perf_counter() - t0
    active_after_load = mx.get_active_memory() / 1024**3

    # Encode prompt separately so prompt T5 peak vs render peak are cleanly separated
    mx.reset_peak_memory()
    tp0 = time.perf_counter()
    prompt_emb = renderer.encode_prompt(prompt, unload_t5=True)
    mx.eval(prompt_emb)
    t5_s = time.perf_counter() - tp0
    t5_peak_gib = mx.get_peak_memory() / 1024**3

    # Render phase peak memory
    mx.clear_cache()
    mx.reset_peak_memory()
    tr0 = time.perf_counter()
    chunks = []
    timings = []
    for frames, t in renderer.iterate(
        structure,
        prompt=prompt_emb,
        first_frame=first_frame,
        strength=1.0,
        seed=seed,
        fast=fast,
    ):
        chunks.append(frames)
        timings.append({"frames": int(len(frames)), **t})
    render_s = time.perf_counter() - tr0
    render_peak_gib = mx.get_peak_memory() / 1024**3
    rss_peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3

    all_frames = np.concatenate(chunks, axis=0)
    if out_video is not None:
        with VideoWriter(out_video, fps=FPS) as writer:
            if side_by_side:
                writer.write(np.concatenate([structure[: len(all_frames)], all_frames], axis=2))
            else:
                writer.write(all_frames)

    # Steady stats (skip cold block 0) AND saturated last block (full recent_frames window)
    steady = timings[1:]
    steady_frames = sum(x["frames"] for x in steady)
    steady_s = sum(x["total_ms"] for x in steady) / 1000.0
    steady_fps = steady_frames / steady_s if steady_s > 0 else 0.0
    last_blk = timings[-1]
    sat_fps = last_blk["frames"] / (last_blk["total_ms"] / 1000.0) if last_blk["total_ms"] > 0 else 0.0
    cold_s = timings[0]["total_ms"] / 1000.0
    # Extrapolated 15s (360 frames = 9f block 0 + 351f at saturated steady-state speed)
    est_15s_sat_s = cold_s + (351.0 / sat_fps if sat_fps > 0 else 0.0)
    est_15s_s = cold_s + (351.0 / steady_fps if steady_fps > 0 else 0.0)

    mean_blk = {}
    if steady:
        for k in ("save_ms", "structure_ms", "dit_ms", "readout_ms", "total_ms"):
            mean_blk[k] = round(float(np.mean([x[k] for x in steady])), 1)

    quality = {}
    if ref_frames is not None:
        n = min(len(ref_frames), len(all_frames))
        a = ref_frames[:n].astype(np.float32)
        b = all_frames[:n].astype(np.float32)
        quality["psnr_vs_ref_db"] = round(psnr(ref_frames[:n], all_frames[:n]), 2)
        quality["mae_vs_ref"] = round(float(np.mean(np.abs(a - b))), 2)
        quality["cos_vs_ref"] = round(
            float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()) + 1e-12)),
            5,
        )

    stats = {
        "label": label,
        "quantize_bits": quantize_bits,
        "group_size": group_size if quantize_bits else None,
        "fast": fast,
        "num_frames": int(len(all_frames)),
        "load_s": round(load_s, 2),
        "weights_active_gib": round(active_after_load, 2),
        "t5_encode_s": round(t5_s, 2),
        "t5_peak_gib": round(t5_peak_gib, 2),
        "cold_block0_s": round(cold_s, 2),
        "total_render_s": round(render_s, 2),
        "avg_fps": round(len(all_frames) / render_s, 3),
        "steady_fps": round(steady_fps, 3),
        "saturated_fps": round(sat_fps, 3),
        "saturated_block_s": round(last_blk["total_ms"] / 1000.0, 2),
        "est_15s_360f_s": round(est_15s_s, 1),
        "est_15s_360f_saturated_s": round(est_15s_sat_s, 1),
        "steady_block_ms": mean_blk,
        "render_peak_mlx_gib": round(render_peak_gib, 2),
        "rss_max_gib": round(rss_peak_gib, 2),
        "per_block": timings,
        **quality,
    }
    print(
        f"\n=== {label} ===\n"
        f"  weights={active_after_load:.2f} GiB | load={load_s:.2f}s | t5={t5_s:.2f}s (peak={t5_peak_gib:.2f} GiB)\n"
        f"  cold_blk0={cold_s:.2f}s | steady={steady_fps:.2f} FPS | sat={sat_fps:.3f} FPS ({last_blk['total_ms']/1000:.2f}s/12f) | 15s(360f) sat_est={est_15s_sat_s:.1f}s\n"
        f"  block_ms={mean_blk}\n"
        f"  render_peak_mlx={render_peak_gib:.2f} GiB | process_rss_max={rss_peak_gib:.2f} GiB | {quality}",
        flush=True,
    )
    del renderer
    gc.collect()
    mx.clear_cache()
    return stats, all_frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--t5-dir", required=True)
    p.add_argument("--structure", default=str(ROOT / "upstream/examples/coast/structure.mp4"))
    p.add_argument("--first-frame", default=str(ROOT / "upstream/examples/coast/morning.jpg"))
    p.add_argument("--prompt", default=str(ROOT / "upstream/examples/coast/morning.txt"))
    p.add_argument("--max-frames", type=int, default=69, help="69f = block 0 (9f) + 5 steady blocks (60f)")
    p.add_argument("--out-dir", default=str(ROOT / "outputs/bench"))
    p.add_argument("--configs", nargs="+", default=["bf16", "bf16_fast", "q8", "q8_fast", "q4", "q4_fast"])
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = str(out_dir / "prompt_cache")
    prompt = Path(args.prompt).read_text(encoding="utf-8").strip() if args.prompt.endswith(".txt") else args.prompt
    structure, _ = read_video(args.structure, max_frames=args.max_frames, fps=FPS)
    first_frame = read_image(args.first_frame) if args.first_frame else None

    matrix = {
        "bf16": (None, False),
        "bf16_fast": (None, True),
        "q8": (8, False),
        "q8_fast": (8, True),
        "q4": (4, False),
        "q4_fast": (4, True),
    }

    existing_path = out_dir / "benchmark_results.json"
    results = json.loads(existing_path.read_text(encoding="utf-8")) if (existing_path.is_file() and "bf16" not in args.configs) else []
    ref_bf16 = None
    ref_mp4 = out_dir / "coast_bf16.mp4"
    if "bf16" not in args.configs and ref_mp4.is_file():
        # coast_bf16.mp4 is side-by-side 2560x704; extract right half cleanly with cv2
        import cv2
        cap = cv2.VideoCapture(str(ref_mp4))
        rfs = []
        while len(rfs) < args.max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            rfs.append(cv2.cvtColor(bgr[:, 1280:], cv2.COLOR_BGR2RGB))
        cap.release()
        ref_bf16 = np.stack(rfs)
    for name in args.configs:
        bits, fast = matrix[name]
        stats, frames = run_config(
            label=name,
            weights=args.weights,
            t5_dir=args.t5_dir,
            prompt_cache=prompt_cache,
            structure=structure,
            first_frame=first_frame,
            prompt=prompt,
            quantize_bits=bits,
            group_size=64,
            fast=fast,
            seed=args.seed,
            out_video=out_dir / f"coast_{name}.mp4",
            side_by_side=True,
            ref_frames=ref_bf16 if name != "bf16" else None,
        )
        if name == "bf16":
            ref_bf16 = frames
        results.append(stats)
        (out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

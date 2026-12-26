"""Direct real-video-to-video (V2V) demo with Pure-MLX PixRenderer (zero watermark)."""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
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
from mlx_pixrenderer.video import VideoWriter

PORTRAIT_W = 396  # exact 576 * 704 / 1024
LEFT = (WIDTH - PORTRAIT_W) // 2  # 442
RIGHT = LEFT + PORTRAIT_W  # 838

STYLE_PRESETS: dict[str, dict] = {
    "anime3d_rgb": {
        "grayscale": False,
        "strength": 0.68,
        "seed": 42,
        "prompt": (
            "A graceful young woman in an ornate shimmering emerald-and-gold silk cheongsam "
            "with delicate floral hairpins dances joyfully with expressive hand gestures in "
            "front of carved guardian lion statues at a sunlit classical temple courtyard. "
            "High-budget 3D animated feature film, Pixar and Arcane inspired painterly shading, "
            "luminous golden-hour sunlight, floating soft petals, crisp eyes and fingers, "
            "rich cinematic depth of field."
        ),
    },
    "cyber_rgb": {
        "grayscale": False,
        "strength": 0.62,
        "seed": 42,
        "prompt": (
            "A futuristic cyberpunk female dancer wearing a sleek iridescent obsidian-and-cyan "
            "illuminated neo-cheongsam with glowing neon gold trim and holographic hair ornaments "
            "dances gracefully with expressive hand gestures in front of towering chrome-and-stone "
            "cybernetic guardian lions at a neon-lit futuristic temple courtyard at night. "
            "Rain-slicked stone floor, vivid electric blue and magenta neon reflections, "
            "cinematic sci-fi lighting, photorealistic film."
        ),
    },
    "cyber_gray": {
        "grayscale": True,
        "strength": 0.72,
        "seed": 42,
        "prompt": (
            "A futuristic cyberpunk female dancer wearing a sleek iridescent obsidian-and-cyan "
            "illuminated neo-cheongsam with glowing neon gold trim and holographic hair ornaments "
            "dances gracefully with expressive hand gestures in front of towering chrome-and-stone "
            "cybernetic guardian lions at a neon-lit futuristic temple courtyard at night. "
            "Rain-slicked stone floor, vivid electric blue and magenta neon reflections, "
            "cinematic sci-fi lighting, photorealistic film."
        ),
    },
}


def _make_wide_frame(orig_396: np.ndarray, alpha_396: np.ndarray, grayscale: bool) -> np.ndarray:
    """Place 396x704 portrait centered on 1280x704 with blurred mirrored continuation fill."""
    flipped = orig_396[:, ::-1, :]
    # 5 tiles = 1980px wide, middle orig_396 occupies [792:1188], seamless mirror at both edges
    tiled = np.concatenate([orig_396, flipped, orig_396, flipped, orig_396], axis=1)
    start_c = 2 * PORTRAIT_W  # 792
    base = tiled[:, start_c - LEFT : start_c + PORTRAIT_W + (WIDTH - RIGHT)]
    bg = cv2.GaussianBlur(base, (81, 81), 0).astype(np.float32) * 0.88
    comp = bg.copy()
    comp[:, LEFT:RIGHT] = (
        comp[:, LEFT:RIGHT] * (1.0 - alpha_396)
        + orig_396.astype(np.float32) * alpha_396
    )
    out = np.clip(np.round(comp), 0, 255).astype(np.uint8)
    if grayscale:
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return out


def prepare_portrait_on_wide_canvas(
    src_path: str | Path,
    duration_s: float = 14.5,
    max_frames: int | None = None,
    grayscale: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Resample portrait video to 24 fps and build 1280x704 mirrored-blur structure frames."""
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {src_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if max_frames is None:
        raw_max = int(round(duration_s * FPS))
        target_frames = raw_max - ((raw_max - 1) % 4)
    else:
        target_frames = int(max_frames)
    step = src_fps / float(FPS)

    feather = 16
    alpha_396 = np.ones((1, PORTRAIT_W, 1), dtype=np.float32)
    alpha_396[0, :feather, 0] = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    alpha_396[0, -feather:, 0] = np.linspace(1.0, 0.0, feather, dtype=np.float32)

    wide_list: list[np.ndarray] = []
    orig_396_list: list[np.ndarray] = []
    orig_576_list: list[np.ndarray] = []

    idx = 0
    while len(wide_list) < target_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        while round(len(wide_list) * step) == idx and len(wide_list) < target_frames:
            rgb_576 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_396 = cv2.resize(rgb_576, (PORTRAIT_W, HEIGHT), interpolation=cv2.INTER_AREA)
            wide = _make_wide_frame(rgb_396, alpha_396, grayscale=grayscale)
            orig_576_list.append(rgb_576)
            orig_396_list.append(rgb_396)
            wide_list.append(wide)
        idx += 1
    cap.release()

    if not wide_list:
        raise RuntimeError(f"no frames decoded from {src_path}")
    return (
        np.stack(wide_list),
        np.stack(orig_396_list),
        np.stack(orig_576_list),
        float(FPS),
    )


def mux_audio(silent_mp4: Path, src_path: Path, final_mp4: Path) -> None:
    """Mux original AAC audio stream from src_path into silent_mp4 and delete temporary silent file."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(silent_mp4),
        "-i",
        str(src_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed for {final_mp4}: {res.stderr.strip()}")
    silent_mp4.unlink(missing_ok=True)


def run_preview(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = str(out_dir / "prompt_cache")
    src_path = Path(args.src)

    wide_rgb, orig_396, _, _ = prepare_portrait_on_wide_canvas(src_path, max_frames=21, grayscale=False)
    wide_gray, _, _, _ = prepare_portrait_on_wide_canvas(src_path, max_frames=21, grayscale=True)

    # Load renderer once, encode all unique prompts, then unload T5.
    renderer = PixRenderer.from_pretrained(
        args.weights,
        t5_dir=args.t5_dir,
        prompt_cache_dir=prompt_cache,
        dtype="bfloat16",
        readout_dtype="bfloat16",
    )
    unique_prompts = list(dict.fromkeys(cfg["prompt"] for cfg in STYLE_PRESETS.values()))
    prompt_embs: dict[str, mx.array] = {}
    for idx, p_text in enumerate(unique_prompts):
        is_last = idx == len(unique_prompts) - 1
        prompt_embs[p_text] = renderer.encode_prompt(p_text, unload_t5=is_last)

    sample_idxs = [0, 10, 20]
    rows: list[np.ndarray] = []
    for style_name, cfg in STYLE_PRESETS.items():
        struct = wide_gray if cfg["grayscale"] else wide_rgb
        emb = prompt_embs[cfg["prompt"]]
        t0 = time.perf_counter()
        chunks = []
        for i, (frames, timing) in enumerate(
            renderer.iterate(
                struct,
                prompt=emb,
                strength=cfg["strength"],
                seed=cfg["seed"],
                fast=True,
            )
        ):
            chunks.append(frames)
            print(
                f"[preview {style_name} blk {i}] +{len(frames)}f "
                f"dit={timing['dit_ms']:.0f}ms readout={timing['readout_ms']:.0f}ms total={timing['total_ms']:.0f}ms",
                flush=True,
            )
        ren_wide = np.concatenate(chunks, axis=0)
        ren_396 = ren_wide[:, :, LEFT:RIGHT]
        print(f"[preview {style_name}] done in {time.perf_counter() - t0:.2f}s", flush=True)

        # Save single wide frame at f10 for seam inspection as well.
        cv2.imwrite(
            str(out_dir / f"preview_{style_name}_wide_f10.png"),
            cv2.cvtColor(ren_wide[10], cv2.COLOR_RGB2BGR),
        )

        # Row: 3 pairs of (orig_396 | rendered_396)
        tiles = []
        for si in sample_idxs:
            sep = np.full((HEIGHT, 4, 3), 235, dtype=np.uint8)
            pair = np.concatenate([orig_396[si], sep, ren_396[si]], axis=1)
            # Resize each pair down slightly for readable sheet (597 -> 520px wide)
            tile = cv2.resize(pair, (520, int(round(HEIGHT * 520 / pair.shape[1]))), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (64, 24), (0, 0, 0), -1)
            cv2.putText(tile, f"f{si:02d}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        row_img = np.concatenate(tiles, axis=1)
        bar = np.zeros((36, row_img.shape[1], 3), dtype=np.uint8)
        label = (
            f"{style_name} | gray={cfg['grayscale']} | strength={cfg['strength']} | "
            f"seed={cfg['seed']} | (orig | rendered)"
        )
        cv2.putText(bar, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row_img], axis=0))

    sheet = np.concatenate(rows, axis=0)
    sheet_path = out_dir / "preview_3styles_qa.png"
    cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"[preview] Wrote QA sheet {sheet_path} shape={sheet.shape}", flush=True)


def run_full(args: argparse.Namespace) -> None:
    if not args.style or args.style not in STYLE_PRESETS:
        raise ValueError(f"--style must be one of {list(STYLE_PRESETS.keys())}")
    cfg = STYLE_PRESETS[args.style]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = str(out_dir / "prompt_cache")
    src_path = Path(args.src)

    wide_struct, orig_396, orig_576, fps = prepare_portrait_on_wide_canvas(
        src_path, duration_s=args.duration, max_frames=None, grayscale=cfg["grayscale"]
    )
    print(
        f"[full {args.style}] prepared {len(wide_struct)} frames ({len(wide_struct)/fps:.3f}s @ {fps}fps), "
        f"gray={cfg['grayscale']}, strength={cfg['strength']}, seed={cfg['seed']}",
        flush=True,
    )

    mx.clear_cache()
    mx.reset_peak_memory()
    t_all0 = time.perf_counter()
    renderer = PixRenderer.from_pretrained(
        args.weights,
        t5_dir=args.t5_dir,
        prompt_cache_dir=prompt_cache,
        dtype="bfloat16",
        readout_dtype="bfloat16",
    )
    emb = renderer.encode_prompt(cfg["prompt"], unload_t5=True)
    mx.eval(emb)
    mx.clear_cache()
    mx.reset_peak_memory()

    rendered_chunks: list[np.ndarray] = []
    timings: list[dict] = []
    done = 0
    tr0 = time.perf_counter()
    for i, (frames, timing) in enumerate(
        renderer.iterate(
            wide_struct,
            prompt=emb,
            strength=cfg["strength"],
            seed=cfg["seed"],
            fast=True,
        )
    ):
        rendered_chunks.append(frames)
        timings.append({"frames": int(len(frames)), **timing})
        done += len(frames)
        print(
            f"[full {args.style} blk {i}] +{len(frames):2d}f ({done}/{len(wide_struct)}) | "
            f"struct={timing['structure_ms']:.0f}ms dit={timing['dit_ms']:.0f}ms "
            f"readout={timing['readout_ms']:.0f}ms total={timing['total_ms']:.0f}ms",
            flush=True,
        )
    render_s = time.perf_counter() - tr0
    peak_mlx_gib = mx.get_peak_memory() / 1024**3
    rss_max_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
    ren_wide = np.concatenate(rendered_chunks, axis=0)
    n = min(len(ren_wide), len(orig_396), len(orig_576))
    ren_396 = ren_wide[:n, :, LEFT:RIGHT]

    # Temporary silent MP4s
    tmp_796 = out_dir / f".tmp_real_{args.style}_split_796x704.mp4"
    tmp_1156 = out_dir / f".tmp_real_{args.style}_split_1156x1024.mp4"
    tmp_wide = out_dir / f".tmp_real_{args.style}_wide_1280x704.mp4"

    final_796 = out_dir / f"real_{args.style}_split_796x704.mp4"
    final_1156 = out_dir / f"real_{args.style}_split_1156x1024.mp4"
    final_wide = out_dir / f"real_{args.style}_wide_1280x704.mp4"

    sep_704 = np.full((HEIGHT, 4, 3), 210, dtype=np.uint8)
    sep_1024 = np.full((1024, 4, 3), 210, dtype=np.uint8)

    with VideoWriter(tmp_796, fps=fps, crf=16) as w796, \
         VideoWriter(tmp_1156, fps=fps, crf=16) as w1156, \
         VideoWriter(tmp_wide, fps=fps, crf=16) as wwide:
        for i in range(n):
            f_796 = np.concatenate([orig_396[i], sep_704, ren_396[i]], axis=1)
            ren_576 = cv2.resize(ren_396[i], (576, 1024), interpolation=cv2.INTER_LANCZOS4)
            f_1156 = np.concatenate([orig_576[i], sep_1024, ren_576], axis=1)
            w796.write(f_796)
            w1156.write(f_1156)
            wwide.write(ren_wide[i])

    mux_audio(tmp_796, src_path, final_796)
    mux_audio(tmp_1156, src_path, final_1156)
    mux_audio(tmp_wide, src_path, final_wide)

    # 8-frame temporal QA sheet from the 796x704 split-screen.
    idxs = np.linspace(0, n - 1, 8, dtype=int)
    tiles = []
    for ix in idxs:
        f_796 = np.concatenate([orig_396[ix], sep_704, ren_396[ix]], axis=1)
        t = cv2.resize(f_796, (480, int(round(HEIGHT * 480 / f_796.shape[1]))), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (88, 26), (0, 0, 0), -1)
        cv2.putText(t, f"f{ix:03d}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    qa_grid = np.concatenate([np.concatenate(tiles[:4], axis=1), np.concatenate(tiles[4:], axis=1)], axis=0)
    qa_path = out_dir / f"real_{args.style}_8frame_qa.png"
    cv2.imwrite(str(qa_path), cv2.cvtColor(qa_grid, cv2.COLOR_RGB2BGR))

    steady = timings[1:]
    steady_fps = (
        sum(t["frames"] for t in steady) / (sum(t["total_ms"] for t in steady) / 1000.0)
        if steady
        else 0.0
    )
    meta = {
        "style": args.style,
        "grayscale": cfg["grayscale"],
        "strength": cfg["strength"],
        "seed": cfg["seed"],
        "prompt": cfg["prompt"],
        "frames": int(n),
        "fps": fps,
        "duration_s": round(n / fps, 3),
        "render_s": round(render_s, 2),
        "avg_fps": round(n / render_s, 3),
        "steady_fps": round(steady_fps, 3),
        "peak_mlx_gib": round(peak_mlx_gib, 2),
        "rss_max_gib": round(rss_max_gib, 2),
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
        "outputs": {
            "split_796x704": str(final_796),
            "split_1156x1024": str(final_1156),
            "wide_1280x704": str(final_wide),
            "qa_sheet": str(qa_path),
        },
        "per_block": timings,
    }
    meta_path = out_dir / f"real_{args.style}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[full {args.style}] DONE: {json.dumps({k: v for k, v in meta.items() if k != 'per_block'})}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--t5-dir", required=True)
    p.add_argument("--out-dir", default=str(ROOT / "outputs/real_demo"))
    p.add_argument("--mode", choices=("preview", "full"), required=True)
    p.add_argument("--style", choices=tuple(STYLE_PRESETS.keys()))
    p.add_argument("--duration", type=float, default=14.5)
    args = p.parse_args()

    if args.mode == "preview":
        run_preview(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()

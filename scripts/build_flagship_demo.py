"""Build flagship zero-watermark Pure-MLX PixRenderer showcase (full 4+4 BF16, 1280x704 @ 24fps).

Showcases PixRenderer's two signature capabilities:
  1. Multi-World Reference Rendering: 1 grey 3D coast road -> morning, sunset, painted (177f, 7.375s)
  2. Stand-In Character Build Preservation: 1 blocky cube -> bear & robot (121f, 5.042s)
"""
from __future__ import annotations

import argparse
import gc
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

EXAMPLES = ROOT / "upstream" / "examples"

JOBS = [
    {
        "name": "coast_morning_bf16",
        "structure": EXAMPLES / "coast" / "structure.mp4",
        "first_frame": EXAMPLES / "coast" / "morning.jpg",
        "prompt": EXAMPLES / "coast" / "morning.txt",
        "max_frames": 177,
        "seed": 13,
    },
    {
        "name": "coast_sunset_bf16",
        "structure": EXAMPLES / "coast" / "structure.mp4",
        "first_frame": EXAMPLES / "coast" / "sunset.jpg",
        "prompt": EXAMPLES / "coast" / "sunset.txt",
        "max_frames": 177,
        "seed": 13,
    },
    {
        "name": "coast_painted_bf16",
        "structure": EXAMPLES / "coast" / "structure.mp4",
        "first_frame": EXAMPLES / "coast" / "painted.jpg",
        "prompt": EXAMPLES / "coast" / "painted.txt",
        "max_frames": 177,
        "seed": 13,
    },
    {
        "name": "walk_bear_bf16",
        "structure": EXAMPLES / "walk" / "structure.mp4",
        "first_frame": EXAMPLES / "walk" / "bear.jpg",
        "prompt": EXAMPLES / "walk" / "bear.txt",
        "max_frames": 121,
        "seed": 2,
    },
    {
        "name": "walk_robot_bf16",
        "structure": EXAMPLES / "walk" / "structure.mp4",
        "first_frame": EXAMPLES / "walk" / "robot.jpg",
        "prompt": EXAMPLES / "walk" / "robot.txt",
        "max_frames": 121,
        "seed": 13,
    },
]


def count_video_frames(path: Path) -> int:
    if not path.is_file():
        return 0
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def load_rgb_video(path: Path, max_frames: int) -> np.ndarray:
    arr, _ = read_video(path, max_frames=max_frames, fit_mode="stretch", fps=FPS)
    return arr


def apply_vertical_wipe(frame_a: np.ndarray, frame_b: np.ndarray, t: float) -> np.ndarray:
    """Smoothstep vertical wipe revealing frame_b from left over frame_a with a 3px white divider."""
    tc = float(np.clip(t, 0.0, 1.0))
    p = tc * tc * (3.0 - 2.0 * tc)
    x = int(round(p * WIDTH))
    out = frame_a.copy()
    if x > 0:
        out[:, :x] = frame_b[:, :x]
    if 0 < x < WIDTH:
        x0 = max(0, x - 1)
        x1 = min(WIDTH, x + 2)
        out[:, x0:x1] = 255
    return out


def make_quad_1280x704(tl: np.ndarray, tr: np.ndarray, bl: np.ndarray, br: np.ndarray) -> np.ndarray:
    """2x2 synchronized quad with crisp 2px white hairlines: 639+2+639=1280, 351+2+351=704."""
    canvas = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    canvas[0:351, 0:639] = cv2.resize(tl, (639, 351), interpolation=cv2.INTER_AREA)
    canvas[0:351, 641:1280] = cv2.resize(tr, (639, 351), interpolation=cv2.INTER_AREA)
    canvas[353:704, 0:639] = cv2.resize(bl, (639, 351), interpolation=cv2.INTER_AREA)
    canvas[353:704, 641:1280] = cv2.resize(br, (639, 351), interpolation=cv2.INTER_AREA)
    return canvas


def make_walk_dual_pip(struct_f: np.ndarray, bear_f: np.ndarray, robot_f: np.ndarray) -> np.ndarray:
    """Bear (left 638x704) | 4px white divider | Robot (right 638x704) + live structure PiP bottom-center."""
    x0, x1 = 321, 959  # center 638px crop (fits full width of both bear and robot)
    canvas = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    canvas[:, 0:638] = bear_f[:, x0:x1]
    canvas[:, 642:1280] = robot_f[:, x0:x1]

    pip_w, pip_h = 288, 158
    pip_x = (WIDTH - pip_w) // 2  # 496
    pip_y = HEIGHT - pip_h - 16   # 530
    canvas[pip_y - 2 : pip_y + pip_h + 2, pip_x - 2 : pip_x + pip_w + 2] = 255
    canvas[pip_y : pip_y + pip_h, pip_x : pip_x + pip_w] = cv2.resize(
        struct_f, (pip_w, pip_h), interpolation=cv2.INTER_AREA
    )
    return canvas


def render_missing_jobs(weights: str, t5_dir: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "flagship_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"clips": {}}

    pending = []
    for job in JOBS:
        mp4 = out_dir / f"{job['name']}.mp4"
        existing = count_video_frames(mp4)
        if existing == job["max_frames"]:
            print(f"[SKIP] {job['name']} already complete ({existing}f) -> {mp4}", flush=True)
        else:
            pending.append(job)

    if not pending:
        print("[RENDER] All 5 master BF16 clips already complete.", flush=True)
        return meta

    prompt_cache = str(out_dir / "prompt_cache")
    t_load0 = time.perf_counter()
    renderer = PixRenderer.from_pretrained(
        weights,
        t5_dir=t5_dir,
        prompt_cache_dir=prompt_cache,
        dtype="bfloat16",
        readout_dtype="bfloat16",
    )
    print(f"[LOAD] Pure-MLX PixRenderer loaded in {time.perf_counter() - t_load0:.2f}s", flush=True)

    # Encode all needed prompts first, then unload T5 before heavy BF16 rendering.
    prompt_embs: dict[str, mx.array] = {}
    for idx, job in enumerate(pending):
        p_text = Path(job["prompt"]).read_text(encoding="utf-8").strip()
        is_last = idx == len(pending) - 1
        prompt_embs[job["name"]] = renderer.encode_prompt(p_text, unload_t5=is_last)
    mx.clear_cache()

    for job in pending:
        name = job["name"]
        mp4 = out_dir / f"{name}.mp4"
        structure = load_rgb_video(Path(job["structure"]), max_frames=job["max_frames"])
        first_img = read_image(job["first_frame"], fit_mode="stretch")
        emb = prompt_embs[name]

        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        tr0 = time.perf_counter()
        timings = []
        done = 0
        with VideoWriter(mp4, fps=FPS, crf=15) as writer:
            for i, (frames, timing) in enumerate(
                renderer.iterate(
                    structure,
                    prompt=emb,
                    first_frame=first_img,
                    strength=1.0,
                    seed=job["seed"],
                    fast=False,
                )
            ):
                writer.write(frames)
                timings.append({"frames": int(len(frames)), **timing})
                done += len(frames)
                print(
                    f"[{name} blk {i:2d}] +{len(frames):2d}f ({done:3d}/{len(structure)}) | "
                    f"struct={timing['structure_ms']:.0f}ms dit={timing['dit_ms']:.0f}ms "
                    f"readout={timing['readout_ms']:.0f}ms total={timing['total_ms']:.0f}ms",
                    flush=True,
                )
        render_s = time.perf_counter() - tr0
        peak_mlx_gib = mx.get_peak_memory() / 1024**3
        rss_max_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
        steady = timings[1:]
        steady_fps = (
            sum(t["frames"] for t in steady) / (sum(t["total_ms"] for t in steady) / 1000.0)
            if steady
            else 0.0
        )
        clip_meta = {
            "name": name,
            "frames": int(done),
            "duration_s": round(done / FPS, 3),
            "seed": job["seed"],
            "fast": False,
            "strength": 1.0,
            "render_s": round(render_s, 2),
            "avg_fps": round(done / render_s, 3),
            "steady_fps": round(steady_fps, 3),
            "peak_mlx_gib": round(peak_mlx_gib, 2),
            "rss_max_gib": round(rss_max_gib, 2),
            "mp4": str(mp4),
            "per_block": timings,
        }
        meta["clips"][name] = clip_meta
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[DONE] {name}: {done}f in {render_s:.1f}s "
            f"(avg={done/render_s:.3f} FPS, steady={steady_fps:.3f} FPS, peak={peak_mlx_gib:.2f} GiB)",
            flush=True,
        )
        gc.collect()
        mx.clear_cache()

    del renderer
    gc.collect()
    mx.clear_cache()
    return meta


def label_tile(img: np.ndarray, text: str) -> np.ndarray:
    """Apply label ONLY to QA PNG contact sheets (never to final MP4s)."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (max(120, len(text) * 11 + 16), 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose_flagship_videos(out_dir: Path) -> None:
    print("[COMPOSE] Loading master clips...", flush=True)
    coast_s = load_rgb_video(EXAMPLES / "coast" / "structure.mp4", 177)
    morning = load_rgb_video(out_dir / "coast_morning_bf16.mp4", 177)
    sunset = load_rgb_video(out_dir / "coast_sunset_bf16.mp4", 177)
    painted = load_rgb_video(out_dir / "coast_painted_bf16.mp4", 177)

    walk_s = load_rgb_video(EXAMPLES / "walk" / "structure.mp4", 121)
    bear = load_rgb_video(out_dir / "walk_bear_bf16.mp4", 121)
    robot = load_rgb_video(out_dir / "walk_robot_bf16.mp4", 121)

    # Composite 1: 4-World Coast Quad (177f, 7.375s)
    quad_path = out_dir / "coast_4world_quad_1280x704.mp4"
    quad_frames = []
    with VideoWriter(quad_path, fps=FPS, crf=15) as writer:
        for i in range(177):
            q = make_quad_1280x704(coast_s[i], morning[i], sunset[i], painted[i])
            quad_frames.append(q)
            writer.write(q)
    print(f"[COMPOSE] Wrote {quad_path} (177f)", flush=True)

    # Composite 2: Walk Contrasting Builds + Live Structure PiP (121f, 5.042s)
    walk_comp_path = out_dir / "walk_builds_compare_1280x704.mp4"
    walk_comp_frames = []
    with VideoWriter(walk_comp_path, fps=FPS, crf=15) as writer:
        for i in range(121):
            wc = make_walk_dual_pip(walk_s[i], bear[i], robot[i])
            walk_comp_frames.append(wc)
            writer.write(wc)
    print(f"[COMPOSE] Wrote {walk_comp_path} (121f)", flush=True)

    # Composite 3: Flagship Hero Reel (298f, 12.417s, native 1280x704 @ 24fps)
    hero_path = out_dir / "pixrenderer_mlx_flagship_12s.mp4"
    hero_frames: list[np.ndarray] = []
    with VideoWriter(hero_path, fps=FPS, crf=15) as writer:
        for i in range(298):
            if i <= 11:
                f = coast_s[i]
            elif i <= 35:
                f = apply_vertical_wipe(coast_s[i], morning[i], (i - 12) / 23.0)
            elif i <= 41:
                f = morning[i]
            elif i <= 65:
                f = apply_vertical_wipe(morning[i], sunset[i], (i - 42) / 23.0)
            elif i <= 71:
                f = sunset[i]
            elif i <= 95:
                f = apply_vertical_wipe(sunset[i], painted[i], (i - 72) / 23.0)
            elif i <= 101:
                f = painted[i]
            elif i <= 111:
                alpha = (i - 102) / 9.0
                f = np.clip(
                    np.round(painted[i].astype(np.float32) * (1.0 - alpha) + quad_frames[i].astype(np.float32) * alpha),
                    0,
                    255,
                ).astype(np.uint8)
            elif i <= 176:
                f = quad_frames[i]
            elif i <= 216:
                w = i - 177  # 0..39
                if w < 8:
                    f = walk_s[w]
                elif w < 28:
                    f = apply_vertical_wipe(walk_s[w], bear[w], (w - 8) / 19.0)
                else:
                    f = bear[w]
            elif i <= 256:
                w = i - 177  # 40..79
                k = w - 40
                if k < 6:
                    f = walk_s[w]
                elif k < 26:
                    f = apply_vertical_wipe(walk_s[w], robot[w], (k - 6) / 19.0)
                else:
                    f = robot[w]
            else:
                w = i - 177  # 80..120
                f = walk_comp_frames[w]
            hero_frames.append(f)
            writer.write(f)
    print(f"[COMPOSE] Wrote {hero_path} ({len(hero_frames)}f)", flush=True)

    # QA Sheet 1: Coast 4-worlds (f120 2x2 quad + f176 2x2 quad -> 1280x1408)
    q120 = quad_frames[120].copy()
    q176 = quad_frames[176].copy()
    cv2.putText(q120, "f120: structure | morning / sunset | painted", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(q176, "f176: structure | morning / sunset | painted", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    qa_coast = np.concatenate([q120, q176], axis=0)
    cv2.imwrite(str(out_dir / "qa_coast_4worlds.png"), cv2.cvtColor(qa_coast, cv2.COLOR_RGB2BGR))

    # QA Sheet 2: Walk builds (f0, f40, f80, f120 in 2x2 grid -> 1280x704)
    w_tiles = [
        label_tile(cv2.resize(walk_comp_frames[ix], (640, 352), interpolation=cv2.INTER_AREA), f"walk f{ix:03d} (bear | robot + PiP)")
        for ix in (0, 40, 80, 120)
    ]
    qa_walk = np.concatenate([np.concatenate(w_tiles[:2], axis=1), np.concatenate(w_tiles[2:], axis=1)], axis=0)
    cv2.imwrite(str(out_dir / "qa_walk_builds.png"), cv2.cvtColor(qa_walk, cv2.COLOR_RGB2BGR))

    # QA Sheet 3: Hero timeline (8 key moments -> 4x2 grid, 2560x704)
    key_moments = [
        (0, "f000 structure"),
        (24, "f024 wipe->morning"),
        (54, "f054 wipe->sunset"),
        (84, "f084 wipe->painted"),
        (140, "f140 4-world quad"),
        (195, "f195 wipe->bear"),
        (235, "f235 wipe->robot"),
        (280, "f280 dual+PiP"),
    ]
    h_tiles = [
        label_tile(cv2.resize(hero_frames[idx], (640, 352), interpolation=cv2.INTER_AREA), lbl)
        for idx, lbl in key_moments
    ]
    qa_hero = np.concatenate([np.concatenate(h_tiles[:4], axis=1), np.concatenate(h_tiles[4:], axis=1)], axis=0)
    cv2.imwrite(str(out_dir / "qa_flagship_timeline.png"), cv2.cvtColor(qa_hero, cv2.COLOR_RGB2BGR))
    print("[COMPOSE] Wrote QA sheets: qa_coast_4worlds.png, qa_walk_builds.png, qa_flagship_timeline.png", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--t5-dir", required=True)
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "flagship"))
    p.add_argument("--compose-only", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if not args.compose_only:
        render_missing_jobs(args.weights, args.t5_dir, out_dir)
    compose_flagship_videos(out_dir)


if __name__ == "__main__":
    main()

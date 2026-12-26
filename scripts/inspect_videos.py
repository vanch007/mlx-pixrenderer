"""Build visual contact sheets (PNG) from one or more MP4 files for quick QA inspection."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def sample_frames(video_path: Path, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(0, total - 1), count, dtype=int)
    out = []
    for ix in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ix))
        ok, frame = cap.read()
        if ok:
            out.append(frame)
    cap.release()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--labels", nargs="*", default=[])
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--tile-width", type=int, default=480)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = []
    for i, vp in enumerate(args.videos):
        frames = sample_frames(Path(vp), args.frames)
        if not frames:
            continue
        label = args.labels[i] if i < len(args.labels) else Path(vp).stem
        tiles = []
        for f in frames:
            h, w = f.shape[:2]
            tw = args.tile_width
            th = max(1, int(round(h * tw / w)))
            tile = cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA)
            tiles.append(tile)
        row = np.concatenate(tiles, axis=1)
        bar = np.zeros((30, row.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row], axis=0))

    grid = np.concatenate(rows, axis=0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, grid)
    print(f"Wrote contact sheet {args.out} shape={grid.shape}")


if __name__ == "__main__":
    main()

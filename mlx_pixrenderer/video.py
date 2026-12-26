"""Video & image I/O helpers (1280x704 @ 24 fps) with stretch, crop, and pad modes."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import HEIGHT, WIDTH


def fit_frame(image: np.ndarray, mode: str = "stretch", pad_color: tuple[int, int, int] = (24, 24, 26)) -> np.ndarray:
    """Resize RGB/BGR image to (HEIGHT, WIDTH) via 'stretch', 'crop', or 'pad'."""
    h, w = image.shape[:2]
    if (h, w) == (HEIGHT, WIDTH):
        return image
    if mode == "crop":
        ch, cw = min(h, round(w * HEIGHT / WIDTH)), min(w, round(h * WIDTH / HEIGHT))
        top, left = (h - ch) // 2, (w - cw) // 2
        image = image[top : top + ch, left : left + cw]
        return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    if mode == "pad":
        scale = min(WIDTH / w, HEIGHT / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        canvas = np.empty((HEIGHT, WIDTH, image.shape[2]), dtype=image.dtype)
        canvas[:, :] = pad_color
        top = (HEIGHT - nh) // 2
        left = (WIDTH - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        return canvas
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def read_image(path: str | Path, fit_mode: str = "stretch", pad_color: tuple[int, int, int] = (24, 24, 26)) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return fit_frame(rgb, mode=fit_mode, pad_color=pad_color)


def read_video(
    path: str | Path,
    max_frames: int | None = None,
    fit_mode: str = "stretch",
    fps: float | None = 24.0,
    pad_color: tuple[int, int, int] = (24, 24, 26),
) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(path))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step = source_fps / fps if fps else 1.0
    frames: list[np.ndarray] = []
    index = 0
    while max_frames is None or len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        while round(len(frames) * step) == index and (max_frames is None or len(frames) < max_frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(fit_frame(rgb, mode=fit_mode, pad_color=pad_color))
        index += 1
    cap.release()
    if not frames:
        raise FileNotFoundError(f"cannot read video {path}")
    return np.stack(frames), float(fps or source_fps)


class VideoWriter:
    """Streams uint8 RGB frames into H.264 MP4 via system ffmpeg (zero extra pip deps)."""

    def __init__(self, path: str | Path, fps: float = 24.0, crf: int = 16):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps
        self._crf = crf
        self._path = str(path)
        self._proc: subprocess.Popen[bytes] | None = None

    def write(self, frames: np.ndarray) -> None:
        if frames.ndim == 3:
            frames = frames[None]
        if self._proc is None:
            w, h = int(frames.shape[2]), int(frames.shape[1])
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{self._fps}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                str(self._crf),
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                self._path,
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frames, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait()
            self._proc = None
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with status {rc} writing {self._path}")

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

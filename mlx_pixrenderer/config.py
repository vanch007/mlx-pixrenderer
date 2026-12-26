"""Configuration helpers for mlx-pixrenderer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx

HEIGHT = 704
WIDTH = 1280
FPS = 24
MIN_STRENGTH = 0.25

DEFAULT_WEIGHTS_REPO = "vanch007/PixRenderer-MLX-Q8"
DEFAULT_UPSTREAM_REPO = "Enderfga/PixRenderer"
DEFAULT_T5_REPO = "vanch007/WearAct-480p-MLX"


def resolve_repo_or_dir(path_or_repo: str | Path, allow_patterns: list[str] | None = None) -> Path:
    """Return local folder as-is, or download matching files from a Hugging Face repo."""
    p = Path(path_or_repo).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(path_or_repo), allow_patterns=allow_patterns))


def resolve_dtype(name: str) -> mx.Dtype:
    key = name.lower()
    if key in ("bf16", "bfloat16"):
        return mx.bfloat16
    if key in ("fp16", "float16"):
        return mx.float16
    if key in ("fp32", "float32"):
        return mx.float32
    raise ValueError(f"Unsupported dtype: {name!r}")


def load_variant_config(folder: str | Path, variant: str = "streaming") -> dict[str, Any]:
    cfg = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    if variant not in cfg:
        raise ValueError(f"Variant {variant!r} not in config.json (available: {list(cfg.keys())})")
    merged = {**cfg["common"], **cfg[variant]}
    if "mlx_quantization" in cfg:
        merged["mlx_quantization"] = cfg["mlx_quantization"]
    return merged

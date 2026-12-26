"""Pure MLX RendererTransformer (Wan2.2-TI2V-5B + role embeddings + IntervalHead)."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .interval_head import Head
from .layers import Block, RotaryEmbedding, sinusoidal_embedding

# Token roles (exact match to upstream).
FIRST_FRAME, STRUCTURE, VIDEO, NO_REFERENCE, NO_STRUCTURE, REFERENCE_IMAGE = range(6)

# Time positions (reference sits at 0, first video frame at 16).
REFERENCE_POSITION, VIDEO_POSITION = 0, 16


class RendererTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 14336,
        num_heads: int = 24,
        num_layers: int = 30,
        latent_dim: int = 48,
        text_dim: int = 4096,
        text_tokens: int = 512,
        time_dim: int = 256,
        eps: float = 1e-6,
        latent_size: tuple[int, int] = (44, 80),
        num_basis: int = 128,
        shift: float = 5.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.text_tokens = text_tokens
        self.time_dim = time_dim
        self.latent_size = (int(latent_size[0]), int(latent_size[1]))
        self.grid = (self.latent_size[0] // 2, self.latent_size[1] // 2)
        self.frame_tokens = self.grid[0] * self.grid[1]

        # (1, 2, 2) patch Conv3d expressed natively as stride-2 Conv2d over NTHWC frames.
        self.patch_embedding = nn.Conv2d(latent_dim, dim, kernel_size=2, stride=2, padding=0, bias=True)
        self.text_fc1 = nn.Linear(text_dim, dim, bias=True)
        self.text_fc2 = nn.Linear(dim, dim, bias=True)
        self.time_fc1 = nn.Linear(time_dim, dim, bias=True)
        self.time_fc2 = nn.Linear(dim, dim, bias=True)
        self.time_proj = nn.Linear(dim, dim * 6, bias=True)
        self.role_embedding = nn.Embedding(6, dim)
        # Native NTHWC layout: [1, 1, H, W, 48]
        self.no_reference = mx.zeros((1, 1, self.latent_size[0], self.latent_size[1], latent_dim))
        self.no_structure = mx.zeros((1, 1, self.latent_size[0], self.latent_size[1], latent_dim))
        self.blocks = [Block(dim, ffn_dim, num_heads, eps) for _ in range(num_layers)]
        self.head = Head(dim, latent_dim * 4, eps, num_basis, shift)
        self.rotary = RotaryEmbedding(dim // num_heads, *self.grid)

    @property
    def dtype(self) -> mx.Dtype:
        return self.patch_embedding.weight.dtype

    def patchify(self, latent: mx.array, role: int) -> mx.array:
        """latent [B, F, H, W, 48] -> tokens [B, F * frame_tokens, dim]."""
        b, f, h, w, c = latent.shape
        x = self.patch_embedding(latent.astype(self.dtype).reshape(b * f, h, w, c))
        x = x.reshape(b, f * self.frame_tokens, self.dim)
        return x + self.role_embedding.weight[role].astype(self.dtype)

    def unpatchify(self, x: mx.array) -> mx.array:
        """head output [B, F, frame_tokens, 192] -> latent [B, F, H, W, 48]."""
        b, f = x.shape[:2]
        gh, gw = self.grid
        y = x.reshape(b, f, gh, gw, 2, 2, self.latent_dim)
        return y.transpose(0, 1, 2, 4, 3, 5, 6).reshape(b, f, self.latent_size[0], self.latent_size[1], self.latent_dim)

    def embed_time(self, time: np.ndarray | mx.array) -> tuple[mx.array, mx.array]:
        """time [B, F] in [0, 1000] -> (modulation [B, F, 6, dim], embedding [B, F, dim])."""
        t_np = np.asarray(time.astype(mx.float32) if isinstance(time, mx.array) else time, dtype=np.float64)
        shape = t_np.shape
        x = sinusoidal_embedding(self.time_dim, t_np.reshape(-1)).astype(self.dtype)
        x = self.time_fc2(nn.silu(self.time_fc1(x)))
        mod = self.time_proj(nn.silu(x)).reshape(*shape, 6, self.dim)
        return mod, x.reshape(*shape, self.dim)

    def embed_text(self, text: mx.array) -> list[tuple[mx.array, mx.array]]:
        """text [L, 4096] -> per-block cross-attention (k, v) tuple list."""
        t = text.astype(self.dtype)
        if t.shape[0] < self.text_tokens:
            pad = mx.zeros((self.text_tokens - t.shape[0], t.shape[1]), dtype=self.dtype)
            t = mx.concatenate([t, pad], axis=0)
        elif t.shape[0] > self.text_tokens:
            t = t[: self.text_tokens]
        x = self.text_fc2(nn.gelu_approx(self.text_fc1(t[None])))
        out = [block.cross_attn.keys_values(x) for block in self.blocks]
        mx.eval(*[arr for pair in out for arr in pair])
        return out

    def __call__(
        self,
        tokens: mx.array,
        modulation: mx.array,
        positions: list[int] | np.ndarray | mx.array,
        text: list[tuple[mx.array, mx.array]],
        memory: Any,
        *,
        keys_only: bool = False,
    ) -> mx.array | None:
        if isinstance(positions, mx.array):
            end = int(mx.max(positions).item()) + 1
        else:
            end = int(np.max(positions)) + 1
        table = self.rotary(positions, end)
        for layer, block in enumerate(self.blocks):
            q, k, v, rest = block.project(tokens, modulation, table)
            keys, values = memory.attend(layer, k, v)
            if keys_only and layer == len(self.blocks) - 1:
                mx.eval(keys, values)
                return None
            attn = mx.fast.scaled_dot_product_attention(q, keys, values, scale=block.self_attn.scale)
            tokens = block.apply_update(tokens, attn, rest, text[layer])
            # Split long 30-layer forwards into smaller Metal command buffers to prevent GPU hang watchdog.
            if (layer + 1) % 3 == 0:
                mx.eval(tokens)
        return tokens

    def velocity(
        self,
        hidden: mx.array,
        embedding: mx.array,
        start: np.ndarray | mx.array,
        end: np.ndarray | mx.array,
    ) -> mx.array:
        return self.unpatchify(self.head(hidden, embedding, start, end)).astype(mx.float32)


def _map_transformer_key(k: str) -> tuple[str, str]:
    """Map upstream PyTorch RendererTransformer key -> (mlx_key, kind)."""
    if k == "patch_embedding.weight":
        return k, "conv2d_from_122"
    if k in ("no_reference", "no_structure"):
        return k, "ncthw_to_nthwc"
    if k.startswith("text_embedding.0."):
        return k.replace("text_embedding.0.", "text_fc1.", 1), "plain"
    if k.startswith("text_embedding.2."):
        return k.replace("text_embedding.2.", "text_fc2.", 1), "plain"
    if k.startswith("time_embedding.0."):
        return k.replace("time_embedding.0.", "time_fc1.", 1), "plain"
    if k.startswith("time_embedding.2."):
        return k.replace("time_embedding.2.", "time_fc2.", 1), "plain"
    if k.startswith("time_projection.1."):
        return k.replace("time_projection.1.", "time_proj.", 1), "plain"
    k2 = re.sub(r"^(blocks\.\d+)\.ffn\.0\.", r"\1.ffn.fc1.", k)
    k2 = re.sub(r"^(blocks\.\d+)\.ffn\.2\.", r"\1.ffn.fc2.", k2)
    return k2, "plain"


def load_transformer_weights(
    model: RendererTransformer,
    folder: str | Path,
    dtype: mx.Dtype = mx.bfloat16,
) -> None:
    """Load upstream transformer-0000*.safetensors shards directly into MLX without duplicating on disk."""
    shards = sorted(Path(folder).glob("transformer*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No transformer*.safetensors found in {folder}")
    mapped: list[tuple[str, mx.array]] = []
    for shard in shards:
        raw = mx.load(str(shard))
        for k_raw, v in raw.items():
            k, kind = _map_transformer_key(k_raw)
            if kind == "conv2d_from_122":
                # PyTorch (O, I, 1, 2, 2) -> MLX (O, 2, 2, I)
                arr = mx.transpose(v[:, :, 0, :, :], (0, 2, 3, 1)).astype(dtype)
            elif kind == "ncthw_to_nthwc":
                # PyTorch (1, 48, 1, H, W) -> MLX (1, 1, H, W, 48)
                arr = mx.transpose(v, (0, 2, 3, 4, 1)).astype(dtype)
            else:
                arr = v.astype(dtype)
            mapped.append((k, arr))
    model.load_weights(mapped, strict=True)


def quantize_transformer_blocks(
    model: RendererTransformer,
    bits: int = 8,
    group_size: int = 64,
) -> None:
    """Selectively quantize only transformer blocks' Linear layers (97.5% of weights).

    Keeps IntervalHead.basis_proj, patch_embedding, text/time/role embeddings, and norms in BF16.
    """
    def predicate(path: str, module: nn.Module) -> bool:
        return isinstance(module, nn.Linear) and path.startswith("blocks.")

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=predicate)

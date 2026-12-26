"""Pure MLX UMT5-XXL text encoder (zero PyTorch dependency) + prompt embedding cache."""
from __future__ import annotations

import hashlib
import html
import math
from pathlib import Path
import re

import ftfy
import mlx.core as mx
import mlx.nn as nn
import numpy as np


from .config import resolve_repo_or_dir


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text)))).strip()


class T5LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        variance = mx.mean(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True)
        normed = x.astype(mx.float32) * mx.rsqrt(variance + self.eps)
        return self.weight * normed.astype(self.weight.dtype)


class T5RelativeEmbedding(nn.Module):
    def __init__(self, num_buckets: int = 32, num_heads: int = 64, bidirectional: bool = True, max_dist: int = 128):
        super().__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_dist = max_dist
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def _bucket(self, rel_pos: np.ndarray) -> np.ndarray:
        if self.bidirectional:
            half = self.num_buckets // 2
            buckets = (rel_pos > 0).astype(np.int64) * half
            rel_pos = np.abs(rel_pos)
        else:
            half = self.num_buckets
            buckets = np.zeros_like(rel_pos, dtype=np.int64)
            rel_pos = -np.minimum(rel_pos, 0)
        exact = half // 2
        safe = np.maximum(rel_pos, 1).astype(np.float64)
        far = exact + (np.log(safe / exact) / math.log(self.max_dist / exact) * (half - exact)).astype(np.int64)
        far = np.minimum(far, half - 1)
        return buckets + np.where(rel_pos < exact, rel_pos, far)

    def __call__(self, length: int) -> mx.array:
        rel_pos = np.arange(length, dtype=np.int64)[None, :] - np.arange(length, dtype=np.int64)[:, None]
        idx = mx.array(self._bucket(rel_pos), dtype=mx.int32)
        emb = self.embedding(idx)  # [L, L, H]
        return mx.transpose(emb, (2, 0, 1))[None]  # [1, H, L, L]


class T5Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array, mask: mx.array, pos_bias: mx.array) -> mx.array:
        b, l, _ = x.shape
        n, d = self.num_heads, self.head_dim
        q = self.q(x).reshape(b, l, n, d).transpose(0, 2, 1, 3)
        k = self.k(x).reshape(b, l, n, d).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(b, l, n, d).transpose(0, 2, 1, 3)
        attn_bias = pos_bias.astype(x.dtype)
        m = mask.reshape(b, 1, 1, l)
        neg_inf = mx.array(-1e9, dtype=mx.float32).astype(x.dtype)
        attn_bias = mx.where(m == 0, neg_inf, attn_bias)
        # T5 uses unscaled attention logits (scale=1.0).
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attn_bias)
        return self.o(out.transpose(0, 2, 1, 3).reshape(b, l, n * d))


class T5FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.fc1(x) * nn.gelu_approx(self.gate_proj(x)))


class T5Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, num_heads: int, num_buckets: int):
        super().__init__()
        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, num_heads)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, ffn_dim)
        self.pos_embedding = T5RelativeEmbedding(num_buckets, num_heads)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), mask, self.pos_embedding(x.shape[1]))
        return x + self.ffn(self.norm2(x))


class UMT5Encoder(nn.Module):
    max_tokens = 512

    def __init__(
        self,
        vocab_size: int = 256384,
        dim: int = 4096,
        ffn_dim: int = 10240,
        num_heads: int = 64,
        num_layers: int = 24,
        num_buckets: int = 32,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [T5Block(dim, ffn_dim, num_heads, num_buckets) for _ in range(num_layers)]
        self.norm = T5LayerNorm(dim)

    def __call__(self, ids: mx.array, mask: mx.array) -> mx.array:
        x = self.token_embedding(ids)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class PixTextEncoder:
    """Lazy-loading pure MLX UMT5-XXL encoder matching PixRenderer TextEncoder output `[L, 4096]`."""

    def __init__(self, weights_dir: str | Path, tokenizer_dir: str | Path | None = None, cache_dir: str | Path | None = None):
        self._weights_source = str(weights_dir)
        self._tokenizer_source = str(tokenizer_dir) if tokenizer_dir else None
        self.weights_dir: Path | None = Path(weights_dir) if Path(weights_dir).expanduser().is_dir() else None
        self.tokenizer_dir: Path | None = (
            Path(tokenizer_dir) if (tokenizer_dir and Path(tokenizer_dir).expanduser().is_dir()) else None
        )
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tokenizer = None
        self._encoder: UMT5Encoder | None = None

    def _ensure_local_dirs(self) -> tuple[Path, Path]:
        if self.weights_dir is None:
            self.weights_dir = resolve_repo_or_dir(
                self._weights_source, allow_patterns=["t5.safetensors", "tokenizer/*"]
            )
        if self.tokenizer_dir is None:
            self.tokenizer_dir = Path(self._tokenizer_source) if self._tokenizer_source else (self.weights_dir / "tokenizer")
        return self.weights_dir, self.tokenizer_dir

    def _cache_path(self, prompt: str) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(clean_text(prompt).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"prompt_{key}.safetensors"

    def encode(self, prompt: str, unload: bool = True) -> mx.array:
        cp = self._cache_path(prompt)
        if cp and cp.is_file():
            return mx.load(str(cp))["embed"]

        weights_dir, tokenizer_dir = self._ensure_local_dirs()
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        if self._encoder is None:
            enc = UMT5Encoder()
            weights_file = weights_dir / "t5.safetensors"
            if not weights_file.is_file():
                raise FileNotFoundError(f"Expected MLX T5 weights at {weights_file}")
            enc.load_weights(list(mx.load(str(weights_file)).items()), strict=True)
            mx.eval(enc.parameters())
            self._encoder = enc

        batch = self._tokenizer(
            [clean_text(prompt)],
            return_tensors="np",
            padding="max_length",
            truncation=True,
            max_length=UMT5Encoder.max_tokens,
            add_special_tokens=True,
        )
        ids = mx.array(batch["input_ids"], dtype=mx.int32)
        mask = mx.array(batch["attention_mask"], dtype=mx.int32)
        valid_len = int(batch["attention_mask"].sum())
        hidden = self._encoder(ids, mask)[0, :valid_len]
        mx.eval(hidden)

        if cp:
            mx.save_safetensors(str(cp), {"embed": hidden})
        if unload:
            self._encoder = None
            mx.clear_cache()
        return hidden

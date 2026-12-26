"""Core MLX building blocks for Wan2.2-TI2V-5B / PixRenderer transformer."""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def sinusoidal_embedding(dim: int, positions: np.ndarray | mx.array) -> mx.array:
    """Sinusoidal embedding of 1D positions [N] -> [N, dim] computed in float64 (NumPy)."""
    if isinstance(positions, mx.array):
        pos = np.asarray(positions.astype(mx.float32), dtype=np.float64).reshape(-1)
    else:
        pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    half = dim // 2
    freqs = np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    angle = np.outer(pos, freqs)
    emb = np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
    return mx.array(emb)


def _rotary_cos_sin(length: int, dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    step = 1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float64) / dim)
    angle = np.outer(np.arange(length, dtype=np.float64), step)
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


class RotaryEmbedding:
    """3D rotary embedding (time, height, width) indexed by explicit frame positions."""

    def __init__(self, head_dim: int, height: int, width: int, theta: float = 10000.0):
        self.head_dim = head_dim
        self.space_dim = 2 * (head_dim // 6)
        self.time_dim = head_dim - 2 * self.space_dim
        self.height = height
        self.width = width
        self.theta = theta
        self._time_len = 0
        self._time_cos: mx.array | None = None
        self._time_sin: mx.array | None = None
        self._space_cos: mx.array | None = None
        self._space_sin: mx.array | None = None

    def time_tables(self, end: int) -> tuple[mx.array, mx.array]:
        if self._time_cos is None or end > self._time_len:
            length = 1024 if self._time_len == 0 else self._time_len
            while length < end:
                length *= 2
            cos_t, sin_t = _rotary_cos_sin(length, self.time_dim, self.theta)
            self._time_cos = mx.array(cos_t)
            self._time_sin = mx.array(sin_t)
            self._time_len = length
        return self._time_cos, self._time_sin

    def space_tables(self) -> tuple[mx.array, mx.array]:
        if self._space_cos is None:
            h, w = self.height, self.width
            cos_a, sin_a = _rotary_cos_sin(max(h, w), self.space_dim, self.theta)
            cos_r = np.broadcast_to(cos_a[:h, None, :], (h, w, cos_a.shape[-1]))
            cos_c = np.broadcast_to(cos_a[None, :w, :], (h, w, cos_a.shape[-1]))
            sin_r = np.broadcast_to(sin_a[:h, None, :], (h, w, sin_a.shape[-1]))
            sin_c = np.broadcast_to(sin_a[None, :w, :], (h, w, sin_a.shape[-1]))
            self._space_cos = mx.array(np.concatenate([cos_r, cos_c], axis=-1).reshape(h * w, -1))
            self._space_sin = mx.array(np.concatenate([sin_r, sin_c], axis=-1).reshape(h * w, -1))
        return self._space_cos, self._space_sin

    def __call__(self, frames: list[int] | np.ndarray | mx.array, end: int) -> tuple[mx.array, mx.array]:
        """Return (cos, sin) of shape [1, 1, len(frames)*H*W, head_dim//2] for [B, H, L, D]."""
        if isinstance(frames, mx.array):
            idx = frames.astype(mx.int32)
            n = idx.shape[0]
        else:
            arr = np.asarray(frames, dtype=np.int32).reshape(-1)
            idx = mx.array(arr)
            n = int(arr.shape[0])
        tc, ts = self.time_tables(end)
        sc, ss = self.space_tables()
        s = sc.shape[0]
        ct = mx.broadcast_to(tc[idx][:, None, :], (n, s, tc.shape[-1]))
        st = mx.broadcast_to(ts[idx][:, None, :], (n, s, ts.shape[-1]))
        cs = mx.broadcast_to(sc[None, :, :], (n, s, sc.shape[-1]))
        sn = mx.broadcast_to(ss[None, :, :], (n, s, ss.shape[-1]))
        cos = mx.concatenate([ct, cs], axis=-1).reshape(1, 1, n * s, -1)
        sin = mx.concatenate([st, sn], axis=-1).reshape(1, 1, n * s, -1)
        return cos, sin


def rotate_pairs(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply complex rotary multiplication in float32 to [B, H, L, D] or [B, L, H, D]."""
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    xr = xf[..., 0::2]
    xi = xf[..., 1::2]
    yr = xr * cos - xi * sin
    yi = xr * sin + xi * cos
    out = mx.stack([yr, yi], axis=-1).reshape(x.shape)
    return out.astype(orig_dtype)


def rotate_time_prefix(x: mx.array, cos_vec: mx.array, sin_vec: mx.array) -> mx.array:
    """Rotate only the time channels (first 2 * len(cos_vec) dims) of [B, H, L, D] keys."""
    orig_dtype = x.dtype
    c = cos_vec.shape[-1]
    n = 2 * c
    head = x[..., :n].astype(mx.float32)
    xr = head[..., 0::2]
    xi = head[..., 1::2]
    cv = cos_vec.reshape(1, 1, 1, c)
    sv = sin_vec.reshape(1, 1, 1, c)
    yr = xr * cv - xi * sv
    yi = xr * sv + xi * cv
    rotated = mx.stack([yr, yi], axis=-1).reshape(head.shape).astype(orig_dtype)
    return mx.concatenate([rotated, x[..., n:]], axis=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class LayerNorm(nn.Module):
    """LayerNorm computed via Metal fused kernel in float32 semantics, preserving input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = mx.ones((dim,))
            self.bias = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype = x.dtype
        if self.elementwise_affine:
            y = mx.fast.layer_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.bias.astype(mx.float32), self.eps)
        else:
            y = mx.fast.layer_norm(x.astype(mx.float32), None, None, self.eps)
        return y.astype(orig_dtype)


class Attention(nn.Module):
    """Multi-head attention projections returning [B, H, L, D]."""

    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q = RMSNorm(dim, eps)
        self.norm_k = RMSNorm(dim, eps)

    def _to_heads(self, x: mx.array) -> mx.array:
        b, l, _ = x.shape
        return x.reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def queries(self, x: mx.array, table: tuple[mx.array, mx.array] | None = None) -> mx.array:
        q = self._to_heads(self.norm_q(self.q(x)))
        if table is not None:
            q = rotate_pairs(q, table[0], table[1])
        return q

    def keys_values(self, x: mx.array, table: tuple[mx.array, mx.array] | None = None) -> tuple[mx.array, mx.array]:
        k = self._to_heads(self.norm_k(self.k(x)))
        v = self._to_heads(self.v(x))
        if table is not None:
            k = rotate_pairs(k, table[0], table[1])
        return k, v

    def output(self, x: mx.array) -> mx.array:
        b, h, l, d = x.shape
        return self.o(x.transpose(0, 2, 1, 3).reshape(b, l, h * d))


def modulate(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    """Shift/scale tokens per frame: x [B, L, C], shift/scale [B, F, C]."""
    b, l, c = x.shape
    f = shift.shape[1]
    y = x.reshape(b, f, l // f, c)
    return (y * (1.0 + scale[:, :, None, :]) + shift[:, :, None, :]).reshape(b, l, c)


def gated(x: mx.array, gate: mx.array) -> mx.array:
    b, l, c = x.shape
    f = gate.shape[1]
    return (x.reshape(b, f, l // f, c) * gate[:, :, None, :]).reshape(b, l, c)


class FFN(nn.Module):
    """Matches Wan2.2 Sequential(Linear, GELU(tanh), Linear) parameter indices ffn.0 / ffn.2."""

    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, dim, bias=True)

    def __call__(self, x: mx.array, chunk_size: int = 8192) -> mx.array:
        if x.shape[1] <= chunk_size:
            return self.fc2(nn.gelu_approx(self.fc1(x)))
        parts = []
        for s in range(0, x.shape[1], chunk_size):
            chunk = x[:, s : s + chunk_size]
            parts.append(self.fc2(nn.gelu_approx(self.fc1(chunk))))
        return mx.concatenate(parts, axis=1)


class Block(nn.Module):
    """Split Wan2.2 transformer block supporting keys_only early exit & external KV memory."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float):
        super().__init__()
        self.norm1 = LayerNorm(dim, eps, elementwise_affine=False)
        self.self_attn = Attention(dim, num_heads, eps)
        self.norm3 = LayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = Attention(dim, num_heads, eps)
        self.norm2 = LayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = FFN(dim, ffn_dim)
        self.modulation = mx.zeros((1, 6, dim))

    def project(
        self, x: mx.array, time: mx.array, table: tuple[mx.array, mx.array]
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
        # time: [B, F, 6, C]
        mod = self.modulation[:, None, :, :] + time
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = [
            t.squeeze(2) for t in mx.split(mod, 6, axis=2)
        ]
        y = modulate(self.norm1(x), shift, scale)
        q = self.self_attn.queries(y, table)
        k, v = self.self_attn.keys_values(y, table)
        return q, k, v, (gate, ffn_shift, ffn_scale, ffn_gate)

    def apply_update(
        self,
        x: mx.array,
        attended: mx.array,
        rest: tuple[mx.array, mx.array, mx.array, mx.array],
        text: tuple[mx.array, mx.array],
    ) -> mx.array:
        gate, ffn_shift, ffn_scale, ffn_gate = rest
        x = x + gated(self.self_attn.output(attended), gate)
        q_cross = self.cross_attn.queries(self.norm3(x))
        cross_out = mx.fast.scaled_dot_product_attention(
            q_cross, text[0], text[1], scale=self.cross_attn.scale
        )
        x = x + self.cross_attn.output(cross_out)
        return x + gated(self.ffn(modulate(self.norm2(x), ffn_shift, ffn_scale)), ffn_gate)

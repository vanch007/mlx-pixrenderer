"""Closed-form AnyFlow 2.0 IntervalHead & modulated output Head in pure MLX."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .layers import LayerNorm, modulate


class IntervalHead(nn.Module):
    """Mean velocity projection parameterized by `num_basis` triangular basis linear maps."""

    def __init__(self, dim: int, out_dim: int, num_basis: int = 128, shift: float = 5.0):
        super().__init__()
        self.num_basis = num_basis
        self.shift = float(shift)
        self.in_features = dim
        self.out_features = out_dim
        self.basis_proj = nn.Linear(dim, out_dim * num_basis, bias=True)

    def _progress(self, time_np: np.ndarray) -> np.ndarray:
        sigma = time_np.astype(np.float64) / 1000.0
        return np.clip(1.0 - sigma / (self.shift - (self.shift - 1.0) * sigma), 0.0, 1.0)

    def coefficients(self, start: np.ndarray | mx.array, end: np.ndarray | mx.array) -> mx.array:
        """Compute exact float64 basis weights for interval start -> end, shape [..., num_basis]."""
        s_np = np.asarray(start.astype(mx.float32) if isinstance(start, mx.array) else start, dtype=np.float64)
        e_np = np.asarray(end.astype(mx.float32) if isinstance(end, mx.array) else end, dtype=np.float64)
        a, b = np.broadcast_arrays(self._progress(s_np), self._progress(e_np))
        gap = 1.0 / (self.num_basis - 1)
        centers = np.linspace(0.0, 1.0, self.num_basis, dtype=np.float64)
        k = self.shift - 1.0

        def segment(left: np.ndarray, right: np.ndarray, slope: float, at_left: np.ndarray) -> np.ndarray:
            length = np.maximum(right - left, 0.0)
            z = 1.0 + k * (1.0 - left)
            mass = self.shift * length / (z * (z - k * length))
            beta = k * length / z
            small = np.abs(beta) < 1e-3
            safe = np.where(small, 0.5, beta)
            mean = (safe + (1.0 - safe) * np.log1p(-safe)) / np.square(safe)
            mean = np.where(small, 0.5 + beta / 6.0 + np.square(beta) / 12.0 + np.power(beta, 3) / 20.0, mean)
            return mass * (at_left + slope * length * mean)

        left = np.maximum(a[..., None], centers - gap)
        right = np.minimum(b[..., None], centers)
        rising = segment(left, right, 1.0 / gap, 1.0 + (left - centers) / gap)

        left = np.maximum(a[..., None], centers)
        right = np.minimum(b[..., None], centers + gap)
        falling = segment(left, right, -1.0 / gap, 1.0 - (left - centers) / gap)

        total = self.shift * (b - a) / ((1.0 + k * (1.0 - a)) * (1.0 + k * (1.0 - b)))
        safe_total = np.where(total == 0.0, 1.0, total)[..., None]
        average = (rising + falling) / safe_total
        point = np.maximum(
            1.0 - np.abs(a.astype(np.float32)[..., None] - centers.astype(np.float32)) * (self.num_basis - 1),
            0.0,
        ).astype(np.float64)
        out = np.where(((b - a) < 1e-6)[..., None], point, average).astype(np.float32)
        return mx.array(out)

    def __call__(self, hidden: mx.array, start: np.ndarray | mx.array, end: np.ndarray | mx.array) -> mx.array:
        """hidden: [B, F, S, C], start/end: [B, F] -> [B, F, S, out_features]."""
        w_dtype = self.basis_proj.weight.dtype
        c = self.coefficients(start, end).astype(w_dtype)  # [B, F, K]
        b, f, s, dim = hidden.shape
        k, d = self.num_basis, self.out_features

        # Contract basis maps cleanly via batched matmul: [B*F, K] @ [K, D*C] -> [B, F, D, C]
        w_flat = self.basis_proj.weight.reshape(k, d * dim)
        b_flat = self.basis_proj.bias.reshape(k, d)
        c_flat = c.reshape(b * f, k)
        w = mx.matmul(c_flat, w_flat).reshape(b, f, d, dim)
        bias = mx.matmul(c_flat, b_flat).reshape(b, f, 1, d)

        h = hidden.astype(w_dtype)
        return mx.matmul(h, mx.swapaxes(w, -1, -2)) + bias


class Head(nn.Module):
    """Wan2.2 modulated output layer with IntervalHead."""

    def __init__(self, dim: int, out_dim: int, eps: float = 1e-6, num_basis: int = 128, shift: float = 5.0):
        super().__init__()
        self.eps = eps
        self.norm = LayerNorm(dim, eps, elementwise_affine=False)
        self.head = IntervalHead(dim, out_dim, num_basis, shift)
        self.modulation = mx.zeros((1, 2, dim))

    def __call__(
        self,
        x: mx.array,
        time: mx.array,
        start: np.ndarray | mx.array,
        end: np.ndarray | mx.array,
    ) -> mx.array:
        # x: [B, F*S, C], time: [B, F, C]
        mod = self.modulation[:, None, :, :] + time[:, :, None, :]
        shift, scale = [t.squeeze(2) for t in mx.split(mod, 2, axis=2)]
        h = modulate(self.norm(x), shift, scale)
        b, f = time.shape[:2]
        h = h.reshape(b, f, -1, x.shape[-1])
        return self.head(h, start, end)

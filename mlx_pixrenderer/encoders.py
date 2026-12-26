"""Pure MLX lightweight pixel encoders (StructureEncoder & AppearanceEncoder) in native NTHWC."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def pixel_unshuffle_nthwc(x: mx.array, factor: int = 4) -> mx.array:
    """[B, T, H, W, C] -> [B, T, H/f, W/f, C*f*f] matching PyTorch pixel_unshuffle channel order.

    PyTorch orders output channels as (C, fh, fw) because it permutes (b, c, fh, fw, t, h/f, w/f).
    We match that exact channel layout so pretrained weights load identically.
    """
    b, t, h, w, c = x.shape
    f = factor
    y = x.reshape(b, t, h // f, f, w // f, f, c)
    # Match (c, fh, fw) ordering -> [B, T, H/f, W/f, C, fh, fw]
    return y.transpose(0, 1, 2, 4, 6, 3, 5).reshape(b, t, h // f, w // f, c * f * f)


class ChannelNorm(nn.Module):
    """RMS normalization over channels (last axis in NTHWC). Frame-independent for streaming."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class TemporalCache:
    """Per-layer streaming frame cache (matches upstream fixed-order slot protocol)."""

    def __init__(self):
        self.slots: list[mx.array] = []
        self.cursor = 0
        self.first = True

    def extend(self, x: mx.array, keep: int) -> mx.array:
        """x: [B, T, H, W, C]. Prepend 2 copies of frame 0 on first chunk, else cached tail."""
        if self.first:
            pad = mx.broadcast_to(x[:, :1], (x.shape[0], 2, x.shape[2], x.shape[3], x.shape[4]))
            out = mx.concatenate([pad, x], axis=1)
            self.slots.append(out[:, -keep:])
        else:
            out = mx.concatenate([self.slots[self.cursor], x], axis=1)
            self.slots[self.cursor] = out[:, -keep:]
        self.cursor += 1
        return out

    def end_chunk(self) -> None:
        self.cursor = 0
        self.first = False

    def materialize(self) -> None:
        if self.slots:
            mx.eval(*self.slots)


class SpatialConv3d(nn.Module):
    """Decomposed (1, 3, 3) Conv3d implemented as fast Metal Conv2d on flattened [B*T, H, W, C]."""

    def __init__(self, in_ch: int, out_ch: int, padding: int = 1, bias: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=padding, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        y = self.conv(x.reshape(b * t, h, w, c))
        return y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])


class TemporalMix(nn.Module):
    """Depthwise causal Conv3d (3, 1, 1) + pointwise Linear (1, 1, 1)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.dw_time_weight = mx.zeros((dim, 3))  # [C, kT]
        self.dw_time_bias = mx.zeros((dim,))
        self.pw = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array, cache: TemporalCache) -> mx.array:
        ext = cache.extend(x, keep=2)  # [B, T+2, H, W, C]
        t_out = x.shape[1]
        w = self.dw_time_weight
        b = self.dw_time_bias
        y = (
            ext[:, :t_out] * w[:, 0]
            + ext[:, 1 : t_out + 1] * w[:, 1]
            + ext[:, 2 : t_out + 2] * w[:, 2]
            + b
        )
        return self.pw(nn.silu(y))


class Downsample(nn.Module):
    """Halves H, W (stride-2 Conv2d with asymmetric right/bottom pad) and T (stride-2 causal Conv3d)."""

    def __init__(self, dim: int, out_dim: int, shortcut: bool):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.has_shortcut = shortcut
        self.spatial_conv = nn.Conv2d(dim, out_dim, kernel_size=3, stride=2, padding=0, bias=True)
        # Decomposed (3, 1, 1) dense stride-2 temporal conv -> 3 matrices [out_dim, out_dim]
        self.time_conv_w0 = mx.zeros((out_dim, out_dim))
        self.time_conv_w1 = mx.zeros((out_dim, out_dim))
        self.time_conv_w2 = mx.zeros((out_dim, out_dim))
        self.time_conv_bias = mx.zeros((out_dim,))

    def _shortcut(self, pairs: mx.array) -> mx.array:
        # Mean of consecutive frame pairs: [B, 2*T_out, H, W, C] -> [B, T_out, H, W, C]
        avg = 0.5 * (pairs[:, 0::2] + pairs[:, 1::2])
        b, t, h, w, c = avg.shape
        # Match PyTorch: view(b, c, t, h/2, 2, w/2, 2).permute(0, 1, 4, 6, 2, 3, 5)
        #   .reshape(b, out_dim, group, t, h/2, w/2).mean(dim=2)
        g = avg.reshape(b, t, h // 2, 2, w // 2, 2, c)
        g = g.transpose(0, 1, 2, 4, 6, 3, 5).reshape(b, t, h // 2, w // 2, c * 4)
        # Reshape last dim as (out_dim, group) where group = (c*4)//out_dim
        return g.reshape(b, t, h // 2, w // 2, self.out_dim, -1).mean(axis=-1)

    def __call__(self, x: mx.array, cache: TemporalCache) -> mx.array:
        b, t, h, w, c = x.shape
        x_pad = mx.pad(x.reshape(b * t, h, w, c), [(0, 0), (0, 1), (0, 1), (0, 0)])
        y = self.spatial_conv(x_pad)
        y = y.reshape(b, t, y.shape[1], y.shape[2], self.out_dim)

        pairs = mx.concatenate([x[:, :1], x], axis=1) if cache.first else x
        ext = cache.extend(y, keep=1)
        t_out = (ext.shape[1] - 3) // 2 + 1
        s0 = ext[:, 0 : 2 * t_out : 2]
        s1 = ext[:, 1 : 2 * t_out + 1 : 2]
        s2 = ext[:, 2 : 2 * t_out + 2 : 2]
        out = (
            mx.matmul(s0, self.time_conv_w0.T)
            + mx.matmul(s1, self.time_conv_w1.T)
            + mx.matmul(s2, self.time_conv_w2.T)
            + self.time_conv_bias
        )
        if self.has_shortcut:
            out = out + self._shortcut(pairs)
        return out


class SpatialBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.conv1 = SpatialConv3d(dim, dim)
        self.norm2 = ChannelNorm(dim)
        self.conv2 = SpatialConv3d(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv1(nn.silu(self.norm1(x)))
        h = self.conv2(nn.silu(self.norm2(h)))
        return x + h


class CausalBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.spatial1 = SpatialConv3d(dim, dim)
        self.norm2 = ChannelNorm(dim)
        self.spatial2 = SpatialConv3d(dim, dim)
        self.time_mix = TemporalMix(dim)
        self.film = nn.Linear(cond_dim, dim * 2, bias=True)

    def __call__(self, x: mx.array, embedding: mx.array, cache: TemporalCache) -> mx.array:
        fs = self.film(embedding)
        scale, shift = mx.split(fs, 2, axis=-1)
        scale = scale[:, None, None, None, :]
        shift = shift[:, None, None, None, :]
        y = self.spatial1(nn.silu(self.norm1(x) * (1.0 + scale) + shift))
        y = self.spatial2(nn.silu(self.norm2(y)))
        return x + self.time_mix(y, cache)


class PixelEncoder(nn.Module):
    def __init__(self, dims: tuple[int, int, int], shortcut: bool, cond_dim: int = 64):
        super().__init__()
        c0, c1, c2 = dims
        self.mode_emb = mx.zeros((1, cond_dim))
        self.stem_in = SpatialConv3d(48, c0)
        self.stage0 = [SpatialBlock(c0) for _ in range(2)]
        self.down1 = Downsample(c0, c1, shortcut)
        self.stage1 = [CausalBlock(c1, cond_dim) for _ in range(2)]
        self.down2 = Downsample(c1, c2, shortcut)
        self.stage2 = [CausalBlock(c2, cond_dim) for _ in range(3)]
        self.out_norm = ChannelNorm(c2)

    def trunk(self, pixels: mx.array, cache: TemporalCache) -> mx.array:
        # pixels: [B, T, H, W, 3] in [-1, 1]
        w_dtype = self.stem_in.conv.weight.dtype
        x = self.stem_in(pixel_unshuffle_nthwc(pixels.astype(w_dtype), 4))
        emb = mx.broadcast_to(self.mode_emb.astype(w_dtype), (x.shape[0], self.mode_emb.shape[-1]))
        for block in self.stage0:
            x = block(x)
        x = self.down1(x, cache)
        for block in self.stage1:
            x = block(x, emb, cache)
        x = self.down2(x, cache)
        for block in self.stage2:
            x = block(x, emb, cache)
        return nn.silu(self.out_norm(x))


class StructureEncoder(PixelEncoder):
    """[B, 1+4n, H, W, 3] -> [B, 1+n, H/16, W/16, 48] (streaming with TemporalCache)."""

    def __init__(self, dims: tuple[int, int, int] = (64, 128, 256)):
        super().__init__(dims, shortcut=True)
        self.head_time = TemporalMix(dims[-1])
        self.head_ctrl = SpatialConv3d(dims[-1], 48)

    def __call__(self, pixels: mx.array, cache: TemporalCache | None = None) -> mx.array:
        cache = TemporalCache() if cache is None else cache
        x = self.head_time(self.trunk(pixels, cache), cache)
        cache.end_chunk()
        return mx.clip(self.head_ctrl(x), -8.0, 8.0)


class AppearanceEncoder(PixelEncoder):
    """[B, 1, H, W, 3] -> [B, 1, H/16, W/16, 48]."""

    def __init__(self, dims: tuple[int, int, int] = (96, 192, 384)):
        super().__init__(dims, shortcut=False)
        self.head_ref = SpatialConv3d(dims[-1], 48)

    def __call__(self, pixels: mx.array) -> mx.array:
        return self.head_ref(self.trunk(pixels, TemporalCache()))


def load_encoder_weights(model: PixelEncoder, safetensors_path: str, dtype: mx.Dtype = mx.bfloat16) -> None:
    """Load upstream PyTorch encoder safetensors into NTHWC MLX StructureEncoder/AppearanceEncoder."""
    raw = mx.load(safetensors_path)

    def to_conv2d(w: mx.array) -> mx.array:
        # PyTorch (O, I, 1, kH, kW) or (O, I, kH, kW) -> MLX (O, kH, kW, I)
        if w.ndim == 5:
            w = w[:, :, 0, :, :]
        return mx.transpose(w, (0, 2, 3, 1)).astype(dtype)

    mapped: dict[str, mx.array] = {}
    for k, v in raw.items():
        if "short_time.weight" in k:
            continue  # analytic 0.5 average implemented directly
        if k == "mode_emb":
            mapped[k] = v.astype(dtype)
        elif k.endswith(".weight") and ("norm" in k):
            mapped[k] = v.reshape(-1).astype(dtype)
        elif ".dw_time.weight" in k:
            # PyTorch (dim, 1, 3, 1, 1) -> (dim, 3)
            mapped[k.replace(".dw_time.weight", ".dw_time_weight")] = v.reshape(v.shape[0], 3).astype(dtype)
        elif ".dw_time.bias" in k:
            mapped[k.replace(".dw_time.bias", ".dw_time_bias")] = v.astype(dtype)
        elif ".pw.weight" in k:
            mapped[k] = v.reshape(v.shape[0], v.shape[1]).astype(dtype)
        elif ".pw.bias" in k or ".film." in k:
            mapped[k] = v.astype(dtype)
        elif ".time_conv.weight" in k:
            # PyTorch (O, I, 3, 1, 1) -> 3 separate [O, I] matrices
            base = k.replace(".time_conv.weight", "")
            w = v.reshape(v.shape[0], v.shape[1], 3).astype(dtype)
            mapped[f"{base}.time_conv_w0"] = w[:, :, 0]
            mapped[f"{base}.time_conv_w1"] = w[:, :, 1]
            mapped[f"{base}.time_conv_w2"] = w[:, :, 2]
        elif ".time_conv.bias" in k:
            mapped[k.replace(".time_conv.bias", ".time_conv_bias")] = v.astype(dtype)
        elif ".spatial_conv.weight" in k:
            mapped[k] = to_conv2d(v)
        elif ".spatial_conv.bias" in k:
            mapped[k] = v.astype(dtype)
        elif any(tag in k for tag in ("stem_in.", ".conv1.", ".conv2.", ".spatial1.", ".spatial2.", "head_ctrl.", "head_ref.")):
            base, leaf = k.rsplit(".", 1)
            mapped[f"{base}.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        else:
            raise ValueError(f"Unmapped encoder key: {k} shape={v.shape}")

    model.load_weights(list(mapped.items()), strict=True)

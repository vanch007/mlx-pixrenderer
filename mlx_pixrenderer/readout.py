"""Pure MLX PixelReadout (feature-coupled streaming decoder) in native NHWC."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def replicate_pad2d(x: mx.array, pad: int) -> mx.array:
    """Replicate edge padding on NHWC tensor [N, H, W, C]."""
    if pad <= 0:
        return x
    top = mx.broadcast_to(x[:, :1, :, :], (x.shape[0], pad, x.shape[2], x.shape[3]))
    bot = mx.broadcast_to(x[:, -1:, :, :], (x.shape[0], pad, x.shape[2], x.shape[3]))
    y = mx.concatenate([top, x, bot], axis=1)
    left = mx.broadcast_to(y[:, :, :1, :], (y.shape[0], y.shape[1], pad, y.shape[3]))
    right = mx.broadcast_to(y[:, :, -1:, :], (y.shape[0], y.shape[1], pad, y.shape[3]))
    return mx.concatenate([left, y, right], axis=2)


def upsample_2x_bilinear(x: mx.array) -> mx.array:
    """Exact bilinear 2x upsample on NHWC [N, H, W, C] matching PyTorch align_corners=False."""
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    _, h, w, _ = xf.shape

    def interp_1d(arr: mx.array, axis: int, size: int) -> mx.array:
        # For output indices 0..2S-1, source u = clamp(i*0.5 - 0.25, 0, S-1)
        # Paired into even (0, 2, 4, ...) and odd (1, 3, 5, ...):
        #   even: k=0 -> (0,0,1.0); k>=1 -> (k-1, k, 0.25/0.75)
        #   odd:  k<S-1 -> (k, k+1, 0.75/0.25); k=S-1 -> (S-1, S-1, 1.0)
        if axis == 1:
            prev_h = mx.concatenate([arr[:, :1], arr[:, :-1]], axis=1)
            next_h = mx.concatenate([arr[:, 1:], arr[:, -1:]], axis=1)
            even = 0.25 * prev_h + 0.75 * arr
            odd = 0.75 * arr + 0.25 * next_h
            return mx.stack([even, odd], axis=2).reshape(arr.shape[0], size * 2, arr.shape[2], arr.shape[3])
        prev_w = mx.concatenate([arr[:, :, :1], arr[:, :, :-1]], axis=2)
        next_w = mx.concatenate([arr[:, :, 1:], arr[:, :, -1:]], axis=2)
        even = 0.25 * prev_w + 0.75 * arr
        odd = 0.75 * arr + 0.25 * next_w
        return mx.stack([even, odd], axis=3).reshape(arr.shape[0], arr.shape[1], size * 2, arr.shape[3])

    out = interp_1d(xf, axis=1, size=h)
    out = interp_1d(out, axis=2, size=w)
    return out.astype(orig_dtype)


def warp_nhwc(x: mx.array, flow: mx.array) -> mx.array:
    """Exact bilinear grid_sample(padding_mode='border', align_corners=False) in FP32.

    x:    [N, H, W, C]
    flow: [N, H, W, 2] (dx, dy in feature pixels)
    """
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    ff = flow.astype(mx.float32)
    n, h, w, c = xf.shape

    row = mx.arange(h, dtype=mx.float32).reshape(1, h, 1)
    col = mx.arange(w, dtype=mx.float32).reshape(1, 1, w)
    ix = mx.clip(col + ff[..., 0], 0.0, float(w - 1))
    iy = mx.clip(row + ff[..., 1], 0.0, float(h - 1))

    x0 = mx.floor(ix).astype(mx.int32)
    y0 = mx.floor(iy).astype(mx.int32)
    x1 = mx.minimum(x0 + 1, w - 1)
    y1 = mx.minimum(y0 + 1, h - 1)

    wx = (ix - x0.astype(mx.float32))[..., None]
    wy = (iy - y0.astype(mx.float32))[..., None]

    # Flatten H*W per batch element for fast Metal gather.
    flat = xf.reshape(n, h * w, c)
    b_idx = mx.arange(n, dtype=mx.int32).reshape(n, 1, 1)
    idx00 = y0 * w + x0
    idx01 = y0 * w + x1
    idx10 = y1 * w + x0
    idx11 = y1 * w + x1

    v00 = flat[b_idx, idx00]
    v01 = flat[b_idx, idx01]
    v10 = flat[b_idx, idx10]
    v11 = flat[b_idx, idx11]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    out = top * (1.0 - wy) + bot * wy
    return out.astype(orig_dtype)


class RepConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=0, dilation=dilation, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(replicate_pad2d(x, self.dilation))


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        self.conv1 = RepConv2d(dim, dim, dilation=dilation)
        self.conv2 = RepConv2d(dim, dim, dilation=1)

    def __call__(self, x: mx.array) -> mx.array:
        return x + 0.25 * self.conv2(nn.silu(self.conv1(x)))


class Stage(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.stem = RepConv2d(dim, out_dim)
        self.res0 = ResidualBlock(out_dim)
        self.res1 = ResidualBlock(out_dim)
        self.res2 = ResidualBlock(out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.res2(self.res1(self.res0(self.stem(x))))


class PixelReadout(nn.Module):
    """Feature-coupled streaming pixel decoder (26.7M params).

    Input tokens: [B, T, H, W, dim]
    Output frames: [B, N, H*4*side, W*4*side, 3] in [-1, 1] (unclamped, matching upstream).
    """

    def __init__(self, dim: int = 3072, patch_dim: int = 32, grid_dim: int = 96, half_dim: int = 64, side: int = 8):
        super().__init__()
        self.dim = dim
        self.patch_dim = patch_dim
        self.side = side
        self.norm = nn.LayerNorm(dim)
        self.project = nn.Linear(dim, 4 * side * side * patch_dim, bias=True)
        self.enc_stem = RepConv2d(patch_dim, grid_dim)
        self.enc_res0 = ResidualBlock(grid_dim)
        self.enc_res1 = ResidualBlock(grid_dim)
        self.enc_res2 = ResidualBlock(grid_dim, dilation=2)
        self.mot_c0 = RepConv2d(grid_dim * 2, grid_dim // 2)
        self.mot_c1 = RepConv2d(grid_dim // 2, grid_dim // 2, dilation=2)
        self.mot_c2 = RepConv2d(grid_dim // 2, 3)
        self.align = RepConv2d(grid_dim, grid_dim)
        self.mix0 = ResidualBlock(grid_dim)
        self.mix1 = ResidualBlock(grid_dim)
        self.mix2 = ResidualBlock(grid_dim)
        self.half_grid = Stage(grid_dim, half_dim)
        self.native = Stage(half_dim, patch_dim)
        self.rgb = RepConv2d(patch_dim, 3)

    def _patches(self, tokens: mx.array) -> mx.array:
        # [B, T, H, W, dim] -> [B, 4T, s*H, s*W, patch_dim]
        b, t, h, w, _ = tokens.shape
        s = self.side
        p = self.project(self.norm(tokens))
        p = p.reshape(b, t, h, w, 4, self.patch_dim, s, s)
        return p.transpose(0, 1, 4, 2, 6, 3, 7, 5).reshape(b, 4 * t, s * h, s * w, self.patch_dim)

    def _encode(self, x: mx.array) -> mx.array:
        return self.enc_res2(self.enc_res1(self.enc_res0(self.enc_stem(x))))

    def _motion(self, x: mx.array) -> mx.array:
        return self.mot_c2(nn.silu(self.mot_c1(nn.silu(self.mot_c0(x)))))

    def _mix(self, x: mx.array) -> mx.array:
        return self.mix2(self.mix1(self.mix0(x)))

    def _upsample(self, frame: mx.array) -> mx.array:
        h = self.half_grid(upsample_2x_bilinear(frame))
        return self.rgb(self.native(upsample_2x_bilinear(h)))

    def __call__(
        self,
        tokens: mx.array,
        previous: mx.array | None = None,
        start: bool | None = None,
    ) -> tuple[mx.array, mx.array]:
        x = self._patches(tokens)
        if previous is None and start is not False:
            x = x[:, 3:]
        b, n, hh, ww, _ = x.shape
        current = self._encode(x.reshape(b * n, hh, ww, self.patch_dim))
        seq = current.reshape(b, n, hh, ww, current.shape[-1])
        before = seq[:, 0] if previous is None else previous
        old = mx.concatenate([before[:, None], seq[:, :-1]], axis=1).reshape(b * n, hh, ww, current.shape[-1])

        # Motion & warping strictly in float32 matching upstream readout.py
        motion = self._motion(mx.concatenate([current, old], axis=-1)).astype(mx.float32)
        flow = 24.0 * mx.tanh(motion[..., :2] / 24.0)
        warped = warp_nhwc(old, flow)
        update = self.align(warped - current)
        gate = mx.sigmoid(motion[..., 2:])
        if previous is None:
            idx = mx.arange(n, dtype=mx.float32) > 0
            mask = mx.tile(idx, (b,)).reshape(b * n, 1, 1, 1)
            gate = gate * mask
        mixed = self._mix(current + gate.astype(update.dtype) * update)

        # Upsample one frame at a time to cap peak memory.
        outs = []
        for i in range(mixed.shape[0]):
            f_out = self._upsample(mixed[i : i + 1]).astype(mx.float32)
            outs.append(f_out)
        frames = mx.concatenate(outs, axis=0).reshape(b, n, f_out.shape[1], f_out.shape[2], 3)
        return frames, seq[:, -1]

    def decode(self, tokens: mx.array, previous: mx.array | None = None) -> tuple[mx.array, mx.array]:
        """Decode [1, T, H, W, dim] latent-frame by latent-frame -> ([N, H_px, W_px, 3], prev)."""
        frames = []
        w_dtype = self.project.weight.dtype
        tok = tokens.astype(w_dtype)
        for i in range(tok.shape[1]):
            video, previous = self(tok[:, i : i + 1], previous)
            mx.eval(video, previous)
            frames.append(video[0])
        return mx.concatenate(frames, axis=0), previous


def load_readout_weights(model: PixelReadout, safetensors_path: str, dtype: mx.Dtype = mx.bfloat16) -> None:
    """Load upstream FP32 readout.safetensors into NHWC MLX PixelReadout."""
    raw = mx.load(safetensors_path)

    def to_conv2d(w: mx.array) -> mx.array:
        return mx.transpose(w, (0, 2, 3, 1)).astype(dtype)

    mapped: dict[str, mx.array] = {}
    for k, v in raw.items():
        if k.startswith("norm.") or k.startswith("project."):
            mapped[k] = v.astype(dtype)
        elif k.startswith("encode.0."):
            leaf = k.rsplit(".", 1)[1]
            mapped[f"enc_stem.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        elif k.startswith("encode."):
            parts = k.split(".")
            res_idx = int(parts[1]) - 1
            conv_idx = 1 if parts[3] == "0" else 2
            leaf = parts[4]
            mapped[f"enc_res{res_idx}.conv{conv_idx}.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        elif k.startswith("motion."):
            parts = k.split(".")
            c_idx = {"0": 0, "2": 1, "4": 2}[parts[1]]
            leaf = parts[2]
            mapped[f"mot_c{c_idx}.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        elif k.startswith("align."):
            leaf = k.rsplit(".", 1)[1]
            mapped[f"align.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        elif k.startswith("mix."):
            parts = k.split(".")
            m_idx = int(parts[1])
            conv_idx = 1 if parts[3] == "0" else 2
            leaf = parts[4]
            mapped[f"mix{m_idx}.conv{conv_idx}.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        elif k.startswith("half_grid.") or k.startswith("native."):
            stage, sub = k.split(".", 1)
            parts = sub.split(".")
            if parts[0] == "0":
                leaf = parts[1]
                mapped[f"{stage}.stem.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
            else:
                r_idx = int(parts[0]) - 1
                conv_idx = 1 if parts[2] == "0" else 2
                leaf = parts[3]
                mapped[f"{stage}.res{r_idx}.conv{conv_idx}.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        elif k.startswith("rgb."):
            leaf = k.rsplit(".", 1)[1]
            mapped[f"rgb.conv.{leaf}"] = to_conv2d(v) if leaf == "weight" else v.astype(dtype)
        else:
            raise ValueError(f"Unmapped readout key: {k} shape={v.shape}")

    model.load_weights(list(mapped.items()), strict=True)

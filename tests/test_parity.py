"""Synthetic PyTorch-vs-MLX numerical parity test suite for ALL PixRenderer modules."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream"))

from pixrenderer.memory import StreamMemory as PTStreamMemory
from pixrenderer.models.encoders import (
    AppearanceEncoder as PTAppearanceEncoder,
    StructureEncoder as PTStructureEncoder,
    TemporalCache as PTTemporalCache,
)
from pixrenderer.models.interval_head import IntervalHead as PTIntervalHead
from pixrenderer.models.layers import RotaryEmbedding as PTRotaryEmbedding, rotate as pt_rotate
from pixrenderer.models.readout import PixelReadout as PTPixelReadout, _warp as pt_warp
from pixrenderer.models.transformer import (
    FIRST_FRAME,
    STRUCTURE,
    VIDEO,
    VIDEO_POSITION,
    RendererTransformer as PTRendererTransformer,
)
from pixrenderer.schedule import interval_times as pt_interval_times

from mlx_pixrenderer.encoders import (
    AppearanceEncoder as MXAppearanceEncoder,
    StructureEncoder as MXStructureEncoder,
    TemporalCache as MXTemporalCache,
)
from mlx_pixrenderer.interval_head import IntervalHead as MXIntervalHead
from mlx_pixrenderer.layers import RotaryEmbedding as MXRotaryEmbedding, rotate_pairs as mx_rotate_pairs
from mlx_pixrenderer.memory import StreamMemory as MXStreamMemory
from mlx_pixrenderer.readout import PixelReadout as MXPixelReadout, upsample_2x_bilinear, warp_nhwc
from mlx_pixrenderer.schedule import interval_times as mx_interval_times
from mlx_pixrenderer.transformer import RendererTransformer as MXRendererTransformer, _map_transformer_key


def report(name: str, pt_arr: torch.Tensor, mx_arr: mx.array, atol: float) -> None:
    a = pt_arr.detach().cpu().float().numpy().reshape(-1)
    b = np.asarray(mx_arr.astype(mx.float32)).reshape(-1)
    max_abs = float(np.max(np.abs(a - b)))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    status = "PASS" if max_abs <= atol else "FAIL"
    print(f"[{status}] {name:42s} max_abs={max_abs:.3e}  cos={cos:.8f}  (atol={atol:.1e})")
    assert max_abs <= atol, f"{name} exceeded atol={atol}: max_abs={max_abs}"


def _sync_encoder(pt_enc, mx_enc) -> None:
    def to_conv2d(w: torch.Tensor) -> mx.array:
        if w.ndim == 5:
            w = w[:, :, 0, :, :]
        return mx.array(w.detach().cpu().numpy()).transpose(0, 2, 3, 1)

    mapped = []
    for k, v in pt_enc.state_dict().items():
        if "short_time.weight" in k:
            continue
        if k == "mode_emb":
            mapped.append((k, mx.array(v.detach().numpy())))
        elif k.endswith(".weight") and "norm" in k:
            mapped.append((k, mx.array(v.detach().numpy().reshape(-1))))
        elif ".dw_time.weight" in k:
            mapped.append((k.replace(".dw_time.weight", ".dw_time_weight"), mx.array(v.detach().numpy().reshape(v.shape[0], 3))))
        elif ".dw_time.bias" in k:
            mapped.append((k.replace(".dw_time.bias", ".dw_time_bias"), mx.array(v.detach().numpy())))
        elif ".pw.weight" in k:
            mapped.append((k, mx.array(v.detach().numpy().reshape(v.shape[0], v.shape[1]))))
        elif ".pw.bias" in k or ".film." in k:
            mapped.append((k, mx.array(v.detach().numpy())))
        elif ".time_conv.weight" in k:
            base = k.replace(".time_conv.weight", "")
            w = mx.array(v.detach().numpy().reshape(v.shape[0], v.shape[1], 3))
            mapped.append((f"{base}.time_conv_w0", w[:, :, 0]))
            mapped.append((f"{base}.time_conv_w1", w[:, :, 1]))
            mapped.append((f"{base}.time_conv_w2", w[:, :, 2]))
        elif ".time_conv.bias" in k:
            mapped.append((k.replace(".time_conv.bias", ".time_conv_bias"), mx.array(v.detach().numpy())))
        elif ".spatial_conv.weight" in k:
            mapped.append((k, to_conv2d(v)))
        elif ".spatial_conv.bias" in k:
            mapped.append((k, mx.array(v.detach().numpy())))
        else:
            base, leaf = k.rsplit(".", 1)
            mapped.append((f"{base}.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
    mx_enc.load_weights(mapped, strict=True)


def _sync_readout(pt_ro, mx_ro) -> None:
    def to_conv2d(w: torch.Tensor) -> mx.array:
        return mx.array(w.detach().numpy()).transpose(0, 2, 3, 1)

    mapped = []
    for k, v in pt_ro.state_dict().items():
        if k.startswith("norm.") or k.startswith("project."):
            mapped.append((k, mx.array(v.detach().numpy())))
        elif k.startswith("encode.0."):
            leaf = k.rsplit(".", 1)[1]
            mapped.append((f"enc_stem.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
        elif k.startswith("encode."):
            parts = k.split(".")
            res_idx = int(parts[1]) - 1
            conv_idx = 1 if parts[3] == "0" else 2
            leaf = parts[4]
            mapped.append((f"enc_res{res_idx}.conv{conv_idx}.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
        elif k.startswith("motion."):
            parts = k.split(".")
            c_idx = {"0": 0, "2": 1, "4": 2}[parts[1]]
            leaf = parts[2]
            mapped.append((f"mot_c{c_idx}.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
        elif k.startswith("align."):
            leaf = k.rsplit(".", 1)[1]
            mapped.append((f"align.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
        elif k.startswith("mix."):
            parts = k.split(".")
            m_idx = int(parts[1])
            conv_idx = 1 if parts[3] == "0" else 2
            leaf = parts[4]
            mapped.append((f"mix{m_idx}.conv{conv_idx}.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
        elif k.startswith("half_grid.") or k.startswith("native."):
            stage, sub = k.split(".", 1)
            parts = sub.split(".")
            if parts[0] == "0":
                leaf = parts[1]
                mapped.append((f"{stage}.stem.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
            else:
                r_idx = int(parts[0]) - 1
                conv_idx = 1 if parts[2] == "0" else 2
                leaf = parts[3]
                mapped.append((f"{stage}.res{r_idx}.conv{conv_idx}.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
        elif k.startswith("rgb."):
            leaf = k.rsplit(".", 1)[1]
            mapped.append((f"rgb.conv.{leaf}", to_conv2d(v) if leaf == "weight" else mx.array(v.detach().numpy())))
    mx_ro.load_weights(mapped, strict=True)


def _sync_transformer(pt_t, mx_t) -> None:
    mapped = []
    for k_raw, v in pt_t.state_dict().items():
        k, kind = _map_transformer_key(k_raw)
        arr = mx.array(v.detach().cpu().numpy())
        if kind == "conv2d_from_122":
            arr = mx.transpose(arr[:, :, 0, :, :], (0, 2, 3, 1))
        elif kind == "ncthw_to_nthwc":
            arr = mx.transpose(arr, (0, 2, 3, 4, 1))
        mapped.append((k, arr))
    mx_t.load_weights(mapped, strict=True)


@torch.no_grad()
def main() -> None:
    torch.manual_seed(0)

    # 1. Schedule
    for n, s, ls in ((4, 5.0, 0.1), (3, 5.0, 0.1), (4, 5.0, 0.3)):
        a = pt_interval_times(n, s, ls)
        b = mx_interval_times(n, s, ls)
        diff = max(abs(x - y) for x, y in zip(a, b))
        assert diff < 1e-7, f"schedule diff={diff}"
    print("[PASS] schedule.interval_times                    max_abs<1e-7")

    # 2. RotaryEmbedding
    pt_r = PTRotaryEmbedding(128, 6, 8)
    mx_r = MXRotaryEmbedding(128, 6, 8)
    x_pt = torch.randn(1, 3 * 48, 4, 128)
    pos = torch.tensor([0, 16, 45])
    out_pt = pt_rotate(x_pt, pt_r(pos, 100)).transpose(1, 2)
    x_mx = mx.array(x_pt.transpose(1, 2).numpy())
    cos, sin = mx_r(pos.numpy(), 100)
    out_mx = mx_rotate_pairs(x_mx, cos, sin)
    report("RotaryEmbedding 3D (head_dim=128)", out_pt, out_mx, atol=2e-5)

    # 3. IntervalHead
    pt_ih = PTIntervalHead(16, 12, num_basis=32, shift=5.0).eval()
    mx_ih = MXIntervalHead(16, 12, num_basis=32, shift=5.0)
    mx_ih.basis_proj.weight = mx.array(pt_ih.basis_proj.weight.detach().numpy())
    mx_ih.basis_proj.bias = mx.array(pt_ih.basis_proj.bias.detach().numpy())
    h_pt = torch.randn(2, 3, 5, 16)
    st_pt = torch.tensor([[1000.0, 750.0, 0.0], [913.0, 500.0, 120.0]])
    en_pt = torch.tensor([[500.0, 100.0, 0.0], [733.0, 499.9, 120.0]])
    report("IntervalHead.coefficients", pt_ih.coefficients(st_pt, en_pt), mx_ih.coefficients(st_pt.numpy(), en_pt.numpy()), atol=1e-5)
    report("IntervalHead.forward", pt_ih(h_pt, st_pt, en_pt), mx_ih(mx.array(h_pt.numpy()), st_pt.numpy(), en_pt.numpy()), atol=2e-5)

    # 4. StructureEncoder streaming parity
    pt_se = PTStructureEncoder(dims=(8, 16, 32)).eval()
    mx_se = MXStructureEncoder(dims=(8, 16, 32))
    _sync_encoder(pt_se, mx_se)
    vid = torch.rand(1, 3, 33, 32, 48) * 2 - 1
    pt_c, mx_c = PTTemporalCache(), MXTemporalCache()
    pt_parts, mx_parts = [], []
    for chunk in vid.split([9, 12, 12], dim=2):
        pt_parts.append(pt_se(chunk, pt_c))
        mx_parts.append(mx_se(mx.array(chunk.permute(0, 2, 3, 4, 1).numpy()), mx_c))
    pt_out = torch.cat(pt_parts, dim=2).permute(0, 2, 3, 4, 1)
    mx_out = mx.concatenate(mx_parts, axis=1)
    report("StructureEncoder streaming 3 chunks", pt_out, mx_out, atol=2e-5)

    # 5. AppearanceEncoder
    pt_ae = PTAppearanceEncoder(dims=(8, 16, 32)).eval()
    mx_ae = MXAppearanceEncoder(dims=(8, 16, 32))
    _sync_encoder(pt_ae, mx_ae)
    img = torch.rand(1, 3, 1, 64, 96) * 2 - 1
    report("AppearanceEncoder", pt_ae(img).permute(0, 2, 3, 4, 1), mx_ae(mx.array(img.permute(0, 2, 3, 4, 1).numpy())), atol=2e-5)

    # 6. Warp & Upsample2x
    xw = torch.randn(2, 16, 20, 12)
    fl = torch.randn(2, 16, 20, 2) * 5.0
    report("readout.warp (grid_sample border)", pt_warp(xw.permute(0, 3, 1, 2), fl.permute(0, 3, 1, 2)).permute(0, 2, 3, 1), warp_nhwc(mx.array(xw.numpy()), mx.array(fl.numpy())), atol=1e-5)
    pt_up = torch.nn.functional.interpolate(xw.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    report("readout.upsample_2x_bilinear", pt_up, upsample_2x_bilinear(mx.array(xw.numpy())), atol=1e-5)

    # 7. PixelReadout streaming parity
    pt_ro = PTPixelReadout(dim=24, patch_dim=4, grid_dim=12, half_dim=8).eval()
    torch.nn.init.normal_(pt_ro.motion[-1].weight, std=0.1)
    mx_ro = MXPixelReadout(dim=24, patch_dim=4, grid_dim=12, half_dim=8)
    _sync_readout(pt_ro, mx_ro)
    tok = torch.randn(1, 6, 2, 3, 24)
    pt_s, mx_s = None, None
    pt_fs, mx_fs = [], []
    for i in range(6):
        f_pt, pt_s = pt_ro(tok[:, i : i + 1], pt_s)
        f_mx, mx_s = mx_ro(mx.array(tok[:, i : i + 1].numpy()), mx_s)
        pt_fs.append(f_pt)
        mx_fs.append(f_mx)
    report("PixelReadout streaming 6 latents", torch.cat(pt_fs, dim=1).permute(0, 1, 3, 4, 2), mx.concatenate(mx_fs, axis=1), atol=2e-5)

    # 8. RendererTransformer + StreamMemory (including far-key rotation + short last block!)
    cfg = dict(dim=48, ffn_dim=96, num_heads=4, num_layers=3, latent_dim=8, text_dim=16, text_tokens=8, time_dim=16, latent_size=(4, 6), num_basis=8, shift=5.0)
    pt_m = PTRendererTransformer(**cfg).eval()
    mx_m = MXRendererTransformer(**cfg)
    _sync_transformer(pt_m, mx_m)
    text_in = torch.randn(5, 16)
    pt_txt = pt_m.embed_text(text_in)
    mx_txt = mx_m.embed_text(mx.array(text_in.numpy()))

    for recent in (4, 9):
        pt_mem = PTStreamMemory(3, 4, 12, pt_m.frame_tokens, pt_m.rotary, block_frames=3, recent_frames=recent, max_distance=12, dtype=torch.float32, device="cpu")
        mx_mem = MXStreamMemory(3, 4, 12, mx_m.frame_tokens, mx_m.rotary, block_frames=3, recent_frames=recent, max_distance=12)

        ref_lat = torch.randn(1, 8, 1, 4, 6)
        pt_m(pt_m.patchify(ref_lat, FIRST_FRAME), pt_m.embed_time(torch.zeros(1, 1))[0], torch.tensor([0]), pt_txt, pt_mem.reference(), keys_only=True)
        mx_m(mx_m.patchify(mx.array(ref_lat.permute(0, 2, 3, 4, 1).numpy()), FIRST_FRAME), mx_m.embed_time(np.zeros((1, 1)))[0], np.array([0]), mx_txt, mx_mem.reference(), keys_only=True)

        # Run 8 blocks (triggers ring overwrite AND max_distance=12 far-key rotation!) + 1 short final block
        last_pt = last_mx = None
        for blk in range(9):
            nf = 1 if blk == 8 else 3
            s_lat = torch.randn(1, 8, nf, 4, 6)
            v_lat = torch.randn(1, 8, nf, 4, 6)
            c_lat = torch.randn(1, 8, nf, 4, 6)
            pos = torch.arange(3 * blk, 3 * blk + nf) + 16
            t_s = torch.full((1, nf), 150.0)
            t_v = torch.full((1, nf), 600.0)
            t_c = torch.zeros(1, nf)

            pt_m(pt_m.patchify(s_lat, STRUCTURE), pt_m.embed_time(t_s)[0], pos, pt_txt, pt_mem.structure(blk, nf), keys_only=True)
            mx_m(mx_m.patchify(mx.array(s_lat.permute(0, 2, 3, 4, 1).numpy()), STRUCTURE), mx_m.embed_time(t_s.numpy())[0], pos.numpy(), mx_txt, mx_mem.structure(blk, nf), keys_only=True)

            h_pt = pt_m(pt_m.patchify(v_lat, VIDEO), pt_m.embed_time(t_v)[0], pos, pt_txt, pt_mem.video(blk, nf))
            h_mx = mx_m(mx_m.patchify(mx.array(v_lat.permute(0, 2, 3, 4, 1).numpy()), VIDEO), mx_m.embed_time(t_v.numpy())[0], pos.numpy(), mx_txt, mx_mem.video(blk, nf))
            pt_emb = pt_m.embed_time(t_v)[1]
            mx_emb = mx_m.embed_time(t_v.numpy())[1]
            last_pt = pt_m.velocity(h_pt, pt_emb, t_v, torch.full((1, nf), 300.0)).permute(0, 2, 3, 4, 1)
            last_mx = mx_m.velocity(h_mx, mx_emb, t_v.numpy(), np.full((1, nf), 300.0))

            pt_m(pt_m.patchify(c_lat, VIDEO), pt_m.embed_time(t_c)[0], pos, pt_txt, pt_mem.video(blk, nf), keys_only=True)
            mx_m(mx_m.patchify(mx.array(c_lat.permute(0, 2, 3, 4, 1).numpy()), VIDEO), mx_m.embed_time(t_c.numpy())[0], pos.numpy(), mx_txt, mx_mem.video(blk, nf), keys_only=True)

        report(f"Transformer+StreamMem(recent={recent},9blk)", last_pt, last_mx, atol=5e-5)

    print("\nALL SYNTHETIC PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()

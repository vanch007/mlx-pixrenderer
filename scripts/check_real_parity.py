"""Real-weight parity check: upstream PyTorch vs pure MLX on Enderfga/PixRenderer weights."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream"))

from pixrenderer.models.encoders import AppearanceEncoder as PTAppearanceEncoder, StructureEncoder as PTStructureEncoder
from pixrenderer.models.readout import PixelReadout as PTPixelReadout
from mlx_pixrenderer.encoders import AppearanceEncoder as MXAppearanceEncoder, StructureEncoder as MXStructureEncoder, load_encoder_weights
from mlx_pixrenderer.readout import PixelReadout as MXPixelReadout, load_readout_weights
from mlx_pixrenderer.video import read_image, read_video


def metric(name: str, pt: torch.Tensor, mx_a: mx.array) -> dict:
    a = pt.detach().cpu().float().numpy().reshape(-1)
    b = np.asarray(mx_a.astype(mx.float32)).reshape(-1)
    diff = np.abs(a - b)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff**2)))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"[REAL] {name:38s} cos={cos:.6f} rmse={rmse:.3e} max_abs={max_abs:.3e}")
    return {"name": name, "cos": cos, "rmse": rmse, "max_abs": max_abs}


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    args = p.parse_args()
    wdir = Path(args.weights)

    # 1. AppearanceEncoder (real weights, BF16 vs BF16 and FP32 vs FP32)
    img_np = read_image(ROOT / "upstream/examples/coast/morning.jpg")
    pix_pt = torch.from_numpy(img_np).float().div(127.5).sub(1.0).permute(2, 0, 1)[None, :, None]
    pix_mx = mx.array(img_np).astype(mx.float32)[None, None] / 127.5 - 1.0

    pt_ae = PTAppearanceEncoder().eval()
    pt_ae.load_state_dict(load_file(str(wdir / "encoders/appearance_encoder.safetensors")), strict=True)
    mx_ae = MXAppearanceEncoder()
    load_encoder_weights(mx_ae, str(wdir / "encoders/appearance_encoder.safetensors"), dtype=mx.float32)
    out_pt = pt_ae(pix_pt).permute(0, 2, 3, 4, 1)
    out_mx = mx_ae(pix_mx)
    metric("AppearanceEncoder (fp32 real)", out_pt, out_mx)

    mx_ae_bf = MXAppearanceEncoder()
    load_encoder_weights(mx_ae_bf, str(wdir / "encoders/appearance_encoder.safetensors"), dtype=mx.bfloat16)
    metric("AppearanceEncoder (bf16 vs pt fp32)", out_pt, mx_ae_bf(pix_mx.astype(mx.bfloat16)))

    # 2. StructureEncoder (real weights, 9 frames)
    vid_np, _ = read_video(ROOT / "upstream/examples/coast/structure.mp4", max_frames=9, fps=24.0)
    v_pt = torch.from_numpy(vid_np).float().div(127.5).sub(1.0).permute(3, 0, 1, 2)[None]
    v_mx = mx.array(vid_np).astype(mx.float32)[None] / 127.5 - 1.0

    pt_se = PTStructureEncoder().eval()
    pt_se.load_state_dict(load_file(str(wdir / "streaming/structure_encoder.safetensors")), strict=True)
    mx_se = MXStructureEncoder()
    load_encoder_weights(mx_se, str(wdir / "streaming/structure_encoder.safetensors"), dtype=mx.float32)
    out_se_pt = pt_se(v_pt).permute(0, 2, 3, 4, 1)
    metric("StructureEncoder (fp32 real, 9f)", out_se_pt, mx_se(v_mx))

    mx_se_bf = MXStructureEncoder()
    load_encoder_weights(mx_se_bf, str(wdir / "streaming/structure_encoder.safetensors"), dtype=mx.bfloat16)
    metric("StructureEncoder (bf16 vs pt fp32)", out_se_pt, mx_se_bf(v_mx.astype(mx.bfloat16)))

    # 3. PixelReadout (real weights, 1 latent frame = 1 video frame at full 1280x704!)
    torch.manual_seed(0)
    tok_pt = torch.randn(1, 1, 22, 40, 3072) * 0.5
    tok_mx = mx.array(tok_pt.numpy())

    pt_ro = PTPixelReadout(3072).eval()
    pt_ro.load_state_dict(load_file(str(wdir / "streaming/readout.safetensors")), strict=True)
    mx_ro = MXPixelReadout(3072)
    load_readout_weights(mx_ro, str(wdir / "streaming/readout.safetensors"), dtype=mx.float32)
    out_ro_pt, _ = pt_ro(tok_pt)
    out_ro_pt = out_ro_pt.permute(0, 1, 3, 4, 2)
    out_ro_mx, _ = mx_ro(tok_mx)
    metric("PixelReadout (fp32 real, 1280x704)", out_ro_pt, out_ro_mx)

    mx_ro_bf = MXPixelReadout(3072)
    load_readout_weights(mx_ro_bf, str(wdir / "streaming/readout.safetensors"), dtype=mx.bfloat16)
    out_ro_bf, _ = mx_ro_bf(tok_mx.astype(mx.bfloat16))
    metric("PixelReadout (bf16 vs pt fp32)", out_ro_pt, out_ro_bf)

    # 4. Also check 1 full Transformer layer (block 0) against upstream safetensors in fp32
    #    (to avoid loading 10 GB twice in CPU RAM on top of everything else)
    from safetensors import safe_open
    from pixrenderer.models.layers import Block as PTBlock, RotaryEmbedding as PTRotary
    from mlx_pixrenderer.layers import Block as MXBlock, RotaryEmbedding as MXRotary

    shard0 = str(wdir / "streaming/transformer-00001-of-00003.safetensors")
    pt_blk = PTBlock(3072, 14336, 24, 1e-6).eval()
    mx_blk = MXBlock(3072, 14336, 24, 1e-6)
    blk_state = {}
    mx_mapped = []
    with safe_open(shard0, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("blocks.0."):
                sub = k[len("blocks.0."):]
                t = f.get_tensor(k).float()
                blk_state[sub] = t
                mk = sub.replace("ffn.0.", "ffn.fc1.").replace("ffn.2.", "ffn.fc2.")
                mx_mapped.append((mk, mx.array(t.numpy())))
    pt_blk.load_state_dict(blk_state, strict=True)
    mx_blk.load_weights(mx_mapped, strict=True)

    # Test with 1 latent frame (880 tokens)
    x_pt = torch.randn(1, 880, 3072) * 0.1
    t_pt = torch.randn(1, 1, 6, 3072) * 0.1
    txt_pt = torch.randn(1, 64, 3072) * 0.1
    pt_rot = PTRotary(128, 22, 40)
    mx_rot = MXRotary(128, 22, 40)
    pos = torch.tensor([16])
    q_p, k_p, v_p, r_p = pt_blk.project(x_pt, t_pt, pt_rot(pos, 17))
    att_p = torch.nn.functional.scaled_dot_product_attention(q_p, k_p, v_p)
    tk_p, tv_p = pt_blk.cross_attn.keys_values(txt_pt)
    y_pt = pt_blk.update(x_pt, att_p, r_p, (tk_p, tv_p))

    x_m, t_m, txt_m = mx.array(x_pt.numpy()), mx.array(t_pt.numpy()), mx.array(txt_pt.numpy())
    q_m, k_m, v_m, r_m = mx_blk.project(x_m, t_m, mx_rot(pos.numpy(), 17))
    att_m = mx.fast.scaled_dot_product_attention(q_m, k_m, v_m, scale=mx_blk.self_attn.scale)
    tk_m, tv_m = mx_blk.cross_attn.keys_values(txt_m)
    y_mx = mx_blk.apply_update(x_m, att_m, r_m, (tk_m, tv_m))
    metric("Transformer Block 0 (fp32 real, 880t)", y_pt, y_mx)


if __name__ == "__main__":
    main()

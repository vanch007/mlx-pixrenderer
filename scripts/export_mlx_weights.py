"""Export upstream Enderfga/PixRenderer BF16 weights into native pre-quantized MLX packages.

Keeps IntervalHead.basis_proj, patch_embedding, text/time/role embeddings, and norms in BF16,
while quantizing only transformer blocks' Linear layers (97.5% of DiT parameters).
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_pixrenderer.config import load_variant_config
from mlx_pixrenderer.encoders import AppearanceEncoder, StructureEncoder, load_encoder_weights
from mlx_pixrenderer.memory import StreamMemory
from mlx_pixrenderer.pipeline import PixRenderer
from mlx_pixrenderer.readout import PixelReadout, load_readout_weights
from mlx_pixrenderer.transformer import (
    FIRST_FRAME,
    RendererTransformer,
    load_transformer_weights,
    quantize_transformer_blocks,
)

MAX_SHARD_BYTES = int(4.2 * 1024**3)


def _save_sharded(items: list[tuple[str, mx.array]], out_dir: Path, prefix: str) -> list[str]:
    shards: list[dict[str, mx.array]] = []
    cur: dict[str, mx.array] = {}
    cur_bytes = 0
    for k, arr in items:
        nb = int(arr.nbytes)
        if cur and cur_bytes + nb > MAX_SHARD_BYTES:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = arr
        cur_bytes += nb
    if cur:
        shards.append(cur)

    written: list[str] = []
    n = len(shards)
    for idx, shard_dict in enumerate(shards, start=1):
        fname = f"{prefix}.safetensors" if n == 1 else f"{prefix}-{idx:05d}-of-{n:05d}.safetensors"
        path = out_dir / fname
        mx.save_safetensors(str(path), shard_dict)
        sz_gb = path.stat().st_size / 1024**3
        print(f"  saved {fname} ({len(shard_dict)} tensors, {sz_gb:.2f} GiB)", flush=True)
        written.append(fname)
    return written


def _model_card(repo_id: str, bits: int, group_size: int) -> str:
    if bits == 8:
        ram_note = "`5.25 GiB` DiT weights · **`18.61 GiB`** peak MLX (full `4+4, r=9`) · **`16.79 GiB`** peak MLX (`fast 4+3, r=4`)"
        qual_note = "**`35.76 dB` PSNR (`cos 0.99949`)** vs BF16 (`4+4, r=9`, `coast` 69f)"
        speed_note = "`0.267 FPS` (`44.95s / 12f` default) · `0.352 FPS` (`34.06s / 12f` fast)"
        tier_line = "Recommended for **24 GB** (fast mode, apps closed) and **32–36 GB+** Macs (near-lossless default mode)."
    else:
        ram_note = "`3.06 GiB` DiT weights · **`16.32 GiB`** peak MLX (full `4+4, r=9`) · **`14.45 GiB`** peak MLX (`fast 4+3, r=4`)"
        qual_note = "**`26.56 dB` PSNR (`cos 0.99733`)** vs BF16 (`fast 4+3, r=4`, `coast` 69f)"
        speed_note = "`0.228 FPS` (`52.58s / 12f` default) · `0.376 FPS` (`31.91s / 12f` fast)"
        tier_line = "Recommended for **24 GB** Macs (`q4_fast` breaks the 21–24 GiB CUDA VRAM wall). **16 GB** Macs still swap at `14.45 GiB` peak unless KV cache is quantized."

    return f"""---
license: apache-2.0
base_model: Enderfga/PixRenderer
base_model_relation: quantized
library_name: mlx
pipeline_tag: video-to-video
tags:
- mlx
- apple-silicon
- video-generation
- streaming
- quantized
- {bits}bit
---

# {repo_id}

Pre-quantized **native Apple Silicon MLX ({bits}-bit, `group_size={group_size}`)** streaming weights for [`Enderfga/PixRenderer`](https://huggingface.co/Enderfga/PixRenderer) (`arXiv:2612.41443`).

- **Zero PyTorch, zero CUDA, zero FlashAttention, zero Triton, zero 3D VAE** at inference time.
- **Selective quantization**: only the 30 transformer `blocks.*` Linear layers (97.5% of DiT parameters) are quantized to {bits}-bit. `IntervalHead.basis_proj`, `patch_embedding`, embeddings, norms, `structure_encoder`, `appearance_encoder`, and `readout` remain in `bfloat16`.
- **Native layout**: Conv3d patch/encoder kernels are pre-transposed to MLX `NTHWC`/`NHWC` layout for fast instant loading.

## M3 Max 128GB Measurements (1280×704 @ 24 fps)

- **Footprint**: {ram_note}
- **Quality vs BF16**: {qual_note}
- **Throughput**: {speed_note}
- **Mac RAM Tier**: {tier_line}

> **Text Encoder**: Pair with [`vanch007/WearAct-480p-MLX`](https://huggingface.co/vanch007/WearAct-480p-MLX) (`t5.safetensors` + `tokenizer/`, shared Wan2.2-TI2V-5B UMT5-XXL). Encodes in `0.51–0.67s` on M3 Max and unloads immediately before DiT rendering.

## Quick Start

```bash
git clone https://github.com/vanch007/mlx-pixrenderer.git
cd mlx-pixrenderer
pip install -e .

mlx-pixrenderer \\
  --weights {repo_id} \\
  --t5-dir vanch007/WearAct-480p-MLX \\
  --structure structure.mp4 \\
  --first-frame first.jpg \\
  --prompt "Your scene description here." \\
  --fast \\
  --out render.mp4
```

## Provenance & License

- Code & pure MLX port: [vanch007/mlx-pixrenderer](https://github.com/vanch007/mlx-pixrenderer) (`Apache-2.0`)
- Upstream model & paper: [Enderfga/PixRenderer](https://github.com/Enderfga/PixRenderer) (`Apache-2.0`, `arXiv:2612.41443`)
- Base backbone: `Wan-AI/Wan2.2-TI2V-5B` (`Apache-2.0`)
"""


def _verify_roundtrip(
    out_dir: Path,
    ref_t: RendererTransformer,
    ref_se: StructureEncoder,
    ref_ae: AppearanceEncoder,
    ref_ro: PixelReadout,
    variant: str,
) -> None:
    print("[VERIFY] Reloading exported native MLX package and checking bit-exact parity...", flush=True)
    reloaded = PixRenderer.from_pretrained(out_dir, variant=variant)

    def check(name: str, a: mx.array, b: mx.array) -> None:
        mx.eval(a, b)
        diff = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
        print(f"  [CHECK] {name:30s} max_abs={diff:.3e}", flush=True)
        if diff > 0.0:
            raise AssertionError(f"{name} round-trip mismatch: max_abs={diff}")

    mx.random.seed(0)
    img = mx.random.normal((1, 1, 64, 64, 3), dtype=mx.bfloat16)
    vid = mx.random.normal((1, 5, 64, 64, 3), dtype=mx.bfloat16)
    check("AppearanceEncoder", ref_ae(img), reloaded.appearance_encoder(img))
    check("StructureEncoder", ref_se(vid), reloaded.structure_encoder(vid))

    lat = mx.random.normal((1, 1, ref_t.latent_size[0], ref_t.latent_size[1], ref_t.latent_dim), dtype=mx.bfloat16)
    txt = mx.random.normal((16, 4096), dtype=mx.bfloat16)
    t_arr = np.full((1, 1), 500.0, dtype=np.float32)
    t_end = np.full((1, 1), 250.0, dtype=np.float32)
    pos = np.array([16], dtype=np.int32)

    def run_dit(model: RendererTransformer) -> mx.array:
        mem = StreamMemory(model.num_layers, model.num_heads, model.dim // model.num_heads, model.frame_tokens, model.rotary)
        ctx = model.embed_text(txt)
        mod, emb = model.embed_time(t_arr)
        tok = model.patchify(lat, FIRST_FRAME)
        h = model(tok, mod, pos, ctx, mem.reference())
        assert h is not None
        return model.velocity(h, emb, t_arr, t_end)

    check("Transformer+IntervalHead", run_dit(ref_t), run_dit(reloaded.transformer))

    ro_tok = mx.random.normal((1, 1, 22, 40, ref_t.dim), dtype=mx.bfloat16) * 0.25
    ro_a, _ = ref_ro(ro_tok)
    ro_b, _ = reloaded.readout(ro_tok)
    check("PixelReadout", ro_a, ro_b)

    del reloaded
    gc.collect()
    mx.clear_cache()
    print("[VERIFY] PASS: all exported tensors match bit-exact (max_abs=0.000e+00).", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Export pre-quantized native MLX PixRenderer weights.")
    p.add_argument("--src", required=True, help="Path to upstream Enderfga/PixRenderer folder (read-only)")
    p.add_argument("--out", required=True, help="Output directory for exported MLX package")
    p.add_argument("--variant", default="streaming")
    p.add_argument("--bits", type=int, choices=(4, 8), required=True)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--repo-id", required=True, help="Target Hugging Face repo ID for README metadata")
    p.add_argument("--verify", action="store_true", help="Reload exported checkpoint and assert bit-exact parity")
    args = p.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    t0 = time.perf_counter()

    config_raw = json.loads((src / "config.json").read_text(encoding="utf-8"))
    variant_cfg = load_variant_config(src, args.variant)
    t_cfg = dict(variant_cfg["transformer"])
    t_cfg["latent_size"] = tuple(t_cfg["latent_size"])

    print(f"[EXPORT] Loading BF16 source from {src} (read-only)...", flush=True)
    transformer = RendererTransformer(**t_cfg)
    load_transformer_weights(transformer, src / args.variant, dtype=mx.bfloat16)
    print(f"[EXPORT] Quantizing blocks.* Linear layers -> {args.bits}-bit (group_size={args.group_size})...", flush=True)
    quantize_transformer_blocks(transformer, bits=args.bits, group_size=args.group_size)
    mx.eval(transformer.parameters())

    structure_encoder = StructureEncoder()
    load_encoder_weights(structure_encoder, str(src / args.variant / "structure_encoder.safetensors"), dtype=mx.bfloat16)
    mx.eval(structure_encoder.parameters())

    appearance_encoder = AppearanceEncoder()
    load_encoder_weights(appearance_encoder, str(src / "encoders" / "appearance_encoder.safetensors"), dtype=mx.bfloat16)
    mx.eval(appearance_encoder.parameters())

    readout = PixelReadout(t_cfg["dim"])
    load_readout_weights(readout, str(src / args.variant / "readout.safetensors"), dtype=mx.bfloat16)
    mx.eval(readout.parameters())

    (out / args.variant).mkdir(parents=True, exist_ok=True)
    (out / "encoders").mkdir(parents=True, exist_ok=True)

    print(f"[EXPORT] Saving native MLX weights -> {out}...", flush=True)
    t_items = list(tree_flatten(transformer.parameters()))
    _save_sharded(t_items, out / args.variant, "transformer")
    mx.save_safetensors(str(out / args.variant / "structure_encoder.safetensors"), dict(tree_flatten(structure_encoder.parameters())))
    mx.save_safetensors(str(out / args.variant / "readout.safetensors"), dict(tree_flatten(readout.parameters())))
    mx.save_safetensors(str(out / "encoders" / "appearance_encoder.safetensors"), dict(tree_flatten(appearance_encoder.parameters())))

    out_cfg = dict(config_raw)
    out_cfg["mlx_quantization"] = {
        "format": "mlx_native",
        "bits": args.bits,
        "group_size": args.group_size,
        "quantized_prefix": "blocks.",
        "dtype": "bfloat16",
        "readout_dtype": "bfloat16",
    }
    (out / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(_model_card(args.repo_id, args.bits, args.group_size), encoding="utf-8")
    for fname in ("LICENSE", "NOTICE"):
        fpath = ROOT / fname
        if fpath.is_file():
            shutil.copy2(fpath, out / fname)

    if args.verify:
        _verify_roundtrip(out, transformer, structure_encoder, appearance_encoder, readout, args.variant)

    print(f"[EXPORT] DONE {args.repo_id} in {time.perf_counter() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()

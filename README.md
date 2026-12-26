# mlx-pixrenderer

Pure **Apple Silicon MLX** port of [Enderfga/PixRenderer](https://github.com/Enderfga/PixRenderer) — **VAE-free streaming generative reference video rendering** at `1280×704 @ 24 fps`, running locally with **zero PyTorch, zero CUDA, zero FlashAttention, zero Triton, and zero 3D VAE** at inference time.

- **Pre-quantized MLX Weights**:
  - Q8 (near-lossless, `35.76 dB` PSNR): [`vanch007/PixRenderer-MLX-Q8`](https://huggingface.co/vanch007/PixRenderer-MLX-Q8)
  - Q4 (memory-saver, `14.45 GiB` peak MLX): [`vanch007/PixRenderer-MLX-Q4`](https://huggingface.co/vanch007/PixRenderer-MLX-Q4)
- **Shared UMT5-XXL Text Encoder**: [`vanch007/WearAct-480p-MLX`](https://huggingface.co/vanch007/WearAct-480p-MLX)
- **Upstream Model & Paper**: [`Enderfga/PixRenderer`](https://github.com/Enderfga/PixRenderer) (`Apache-2.0`, [`arXiv:2612.41443`](https://arxiv.org/abs/2612.41443))

---

## Showcase (M3 Max 128GB, Full 4+4 BF16, Zero Watermarks)

### 1. One Grey 3D World → Three Distinct Worlds (`177f`, `7.375s`, Pixel-Locked)
![One grey 3D coast road rendered into morning, sunset, and hand-painted gouache worlds](assets/coast_4worlds.jpg)

### 2. One Blocky Stand-In → Two Contrasting Character Builds (`121f`, `5.042s`)
![Blocky stand-in cube driving a fluffy alpine bear and a tall botanical robot in lockstep](assets/walk_builds.jpg)

### 3. Six-Way Precision Comparison (`1280×704`, Frame 60)
![6-way visual comparison across BF16, BF16-Fast, Q8, Q8-Fast, Q4, and Q4-Fast](assets/coast_6way_f60.jpg)

### 4. M3 Max 128GB Verified Benchmark Summary
![M3 Max 128GB benchmark summary card](assets/verdict_card.jpg)

---

## Benchmarks (Apple M3 Max 128GB, `1280×704 @ 24 fps`, `coast` 69f)

Official CUDA inference requires **21–24 GiB VRAM** (and up to 39 GiB in community reports). Selective MLX quantization keeps `IntervalHead.basis_proj`, `patch_embedding`, embeddings, norms, encoders, and `PixelReadout` in `bfloat16`, quantizing only the 30 DiT `blocks.*` linear layers (97.5% of parameters).

| Profile | DiT Weights | Peak MLX RAM | Steady FPS | Block (12f) | PSNR vs BF16 | MAE | Cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (`4+4, r=9`) | 9.54 GiB | 22.89 GiB | 0.275 FPS\* | 43.7s\* | Reference | — | — |
| `bf16_fast` (`4+3, r=4`) | 9.63 GiB | 21.05 GiB | **0.422 FPS** | **28.5s** | 29.76 dB | 4.41 | 0.99849 |
| `q8` (`g64, 4+4, r=9`) | 5.25 GiB | 18.61 GiB | 0.267 FPS | 45.0s | **35.76 dB** | **2.85** | **0.99949** |
| `q8_fast` (`g64, 4+3, r=4`) | 5.25 GiB | 16.79 GiB | 0.352 FPS | 34.1s | 29.64 dB | 4.52 | 0.99847 |
| `q4` (`g64, 4+4, r=9`) | 3.06 GiB | 16.32 GiB | 0.228 FPS | 52.6s | 27.20 dB | 6.57 | 0.99773 |
| `q4_fast` (`g64, 4+3, r=4`) | **3.06 GiB** | **14.45 GiB** | 0.376 FPS | 31.9s | 26.56 dB | 6.73 | 0.99733 |

*\*After adding the 3-layer `mx.eval(tokens)` command-buffer split fix in `mlx_pixrenderer/transformer.py` (which eliminated macOS `kIOGPUCommandBufferCallbackErrorHang` watchdogs on `recent_frames=9`), full `4+4` BF16 flagship rendering (`coast_morning_bf16`, `177f`) reached **`0.382 FPS` (`32.4s / 12f`, `23.85 GiB` peak MLX)** — a **+39% speedup** over the unchunked baseline.*

### UMT5-XXL Text Encoder (Unloaded Immediately Before DiT Render)

| Precision | Weights | Peak MLX | Encode Time | Cos vs BF16 |
|---|---:|---:|---:|---:|
| `bf16` | 10.58 GiB | 10.98 GiB | 0.67s | 1.000000 |
| `q8_g64` | 7.58 GiB | 8.30 GiB | 0.51s | 0.998486 |
| `q4_g64` (linears only) | 4.39 GiB | 5.31 GiB | 0.53s | 0.976285 |

### Mac Unified Memory Guide (Honest Tiers)

| Mac Unified RAM | Status | Recommendation |
|---|---|---|
| **16 GB** | Swaps / tight | `q4_fast` still peaks at **`14.45 GiB`** because BF16 KV cache holds `6.81 GiB` (`fast`) / `10.05 GiB` (`r=9`); KV-cache quantization (8-bit) is needed for swap-free 16 GB runs. |
| **24 GB** | **Runs cleanly** | `q4_fast` (`14.45 GiB`) fits comfortably; `q8_fast` (`16.79 GiB`) runs tight with heavy apps closed. |
| **32–36 GB** | **Sweet spot** | `q8` (`18.61 GiB`, `35.76 dB`), `bf16_fast` (`21.05 GiB`), and full `bf16` (`22.89–23.85 GiB`) all run cleanly with sequential UMT5 offload. |
| **48–64 GB+** | **Full BF16** | Zero swap even with resident UMT5-XXL (~`33.5 GiB`). |
| **128 GB+** | **Unrestricted** | Full BF16 + long streams + concurrent local workloads. |

### Honest Limitations
- **Offline throughput, not real-time**: On M3 Max (40-core GPU), streaming throughput is `0.28–0.42 FPS` (~`5–10 min` per 5–7s clip) — great for local zero-cloud-cost rendering and research, slower than RTX 4090/H100.
- **4K FlashVSR refiner excluded**: Only the optional 4K `refiner` depends on `torch.compile(flex_attention)` + 36 GB CPU-offloaded history and is outside the pure MLX streaming core.

---

## Numerical Parity vs Upstream PyTorch (`fp32`)

- **Synthetic suite** (`python3 tests/test_parity.py`): **11/11 passed** (`max_abs <= 3.82e-6`, `cos >= 0.99999976`), covering `interval_times`, 3D `RotaryEmbedding`, AnyFlow 2.0 `IntervalHead`, streaming `StructureEncoder`, `AppearanceEncoder`, `PixelReadout` warp/upsample, and 9-block `StreamMemory` (ring overwrite, `max_distance` far-key rotation, and short final blocks).
- **Real upstream weights** (`scripts/check_real_parity.py`):

| Module | Real-Weight FP32 Parity | BF16 vs PyTorch FP32 |
|---|---|---|
| `AppearanceEncoder` | `cos=1.000000`, `rmse=1.006e-6`, `max_abs=7.331e-6` | `cos=0.999937` |
| `StructureEncoder` (9f) | `cos=1.000000`, `rmse=1.326e-6`, `max_abs=1.836e-5` | `cos=0.999928` |
| `PixelReadout` (1280×704) | `cos=1.000000`, `rmse=1.115e-7`, `max_abs=1.281e-6` | `cos=0.999986` |
| `Transformer Block 0` (880t) | `cos=1.000000`, `rmse=1.248e-6`, `max_abs=5.913e-5` | — |

---

## Installation

```bash
git clone https://github.com/vanch007/mlx-pixrenderer.git
cd mlx-pixrenderer
pip install -e .
```

Requires macOS on Apple Silicon, Python `>= 3.10`, `mlx >= 0.24.0`, and `ffmpeg` on `PATH` (for H.264 MP4 output).

## Quick Start

### 1. Pre-Quantized Q8 (Default — `35.76 dB` PSNR, `18.61 GiB` Peak)
```bash
mlx-pixrenderer \
  --weights vanch007/PixRenderer-MLX-Q8 \
  --t5-dir vanch007/WearAct-480p-MLX \
  --structure structure.mp4 \
  --first-frame first.jpg \
  --prompt "A restored classic camper van drives along a winding coast road on a bright clear summer morning." \
  --side-by-side \
  --out render_q8.mp4
```

### 2. Pre-Quantized Q4-Fast (`14.45 GiB` Peak MLX, `3.06 GiB` DiT Weights)
```bash
mlx-pixrenderer \
  --weights vanch007/PixRenderer-MLX-Q4 \
  --t5-dir vanch007/WearAct-480p-MLX \
  --structure structure.mp4 \
  --first-frame first.jpg \
  --prompt "Your scene description." \
  --fast \
  --out render_q4_fast.mp4
```

### 3. Upstream BF16 Weights (On-the-Fly Conv3d→Conv2d Transpose, Optional Quantization)
```bash
mlx-pixrenderer \
  --weights Enderfga/PixRenderer \
  --t5-dir vanch007/WearAct-480p-MLX \
  --structure structure.mp4 \
  --first-frame first.jpg \
  --prompt "Your scene description." \
  --fast \
  --out render_bf16_fast.mp4
```

### 4. Export Your Own Native MLX Quantized Checkpoints
```bash
python3 scripts/export_mlx_weights.py \
  --src /path/to/Enderfga-PixRenderer \
  --out /path/to/PixRenderer-MLX-Q8 \
  --bits 8 --group-size 64 \
  --repo-id vanch007/PixRenderer-MLX-Q8 \
  --verify
```

---

## Key Implementation Notes
- **Native `NTHWC`/`NHWC` layout**: `Conv3d` patch/encoder kernels are decomposed into Metal `Conv2d`, depthwise temporal sums, and 3-matrix temporal `matmul` ops.
- **Bounded-memory streaming KV cache (`StreamMemory`)**: immutable slot-dictionary references (`O(1)` updates) with `max_distance=38` far-key RoPE rotation and immediate `materialize()` cleanup.
- **Metal watchdog fix**: chunking `mx.eval(tokens)` every 3 layers across the 30-layer DiT prevents `kIOGPUCommandBufferCallbackErrorHang` on long `recent_frames=9` streams and speeds up saturated BF16 throughput by ~39%.
- **MLX `Block.update` collision fix**: upstream's `Block.update(...)` shadows `nn.Module.update(...)` and was renamed to `Block.apply_update(...)`.

## Acknowledgements & License

- **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Upstream model & research: [Enderfga/PixRenderer](https://github.com/Enderfga/PixRenderer) (`arXiv:2612.41443`)
- Base backbone: [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- Interval head: [AnyFlow 2.0](https://github.com/NVlabs/AnyFlow)
- Framework: [Apple MLX](https://github.com/ml-explore/mlx)

```bibtex
@misc{fang2026pixrenderer,
  title  = {PixRenderer: VAE-Free Streaming Generative Reference Rendering},
  author = {Fang, Guian and Lu, Dongyue and Qian, Shengju and
            Chen, Hanlin and Lin, Dixuan and Huang, Junchao and
            Jiang, Lutao and Gu, Yuchao and Wang, Xin and
            Shou, Mike Zheng},
  year   = {2026},
  eprint = {2612.41443},
  archivePrefix = {arXiv}
}
```

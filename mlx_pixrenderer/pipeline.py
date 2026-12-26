"""Pure MLX PixRenderer streaming pipeline."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from .config import HEIGHT, MIN_STRENGTH, WIDTH, load_variant_config, resolve_dtype, resolve_repo_or_dir
from .encoders import AppearanceEncoder, StructureEncoder, TemporalCache, load_encoder_weights
from .memory import StreamMemory
from .readout import PixelReadout, load_readout_weights
from .schedule import interval_times
from .text_encoder import PixTextEncoder
from .transformer import (
    FIRST_FRAME,
    NO_REFERENCE,
    NO_STRUCTURE,
    REFERENCE_IMAGE,
    REFERENCE_POSITION,
    STRUCTURE,
    VIDEO,
    VIDEO_POSITION,
    RendererTransformer,
    load_transformer_weights,
    quantize_transformer_blocks,
)


def structure_relaxation(strength: float) -> float:
    if strength <= 0.0:
        return 0.0
    return float(np.clip(1.0 - float(strength), 0.0, 0.85))


def _full(frames: int) -> int:
    return frames + (1 - frames) % 4


def _cut(frames: np.ndarray, start: int, stop: int) -> np.ndarray:
    part = frames[start:stop]
    missing = stop - start - len(part)
    if missing <= 0:
        return part
    return np.concatenate([part, np.repeat(frames[-1:], missing, axis=0)], axis=0)


class Stream:
    """One streaming video session with fixed-size slot KV cache."""

    def __init__(
        self,
        renderer: PixRenderer,
        *,
        text: mx.array,
        reference: mx.array | None,
        reference_role: int,
        strength: float,
        seed: int,
        num_frames: int | None,
        steps: tuple[int, int],
        recent_frames: int,
    ):
        self.renderer = renderer
        self.model = renderer.transformer
        self.block_frames = int(renderer.config["block_frames"])
        self.times = [
            interval_times(n, float(renderer.config["shift"]), float(renderer.config["last_step"]))
            for n in steps
        ]
        self.anchor = reference if reference_role == FIRST_FRAME else None
        self.block = 0
        self.latents = 0
        self.ended = False
        self.structure_cache = TemporalCache()
        self.readout_state: mx.array | None = None
        self.unsaved: tuple[int, int, mx.array] | None = None

        model = self.model
        latents = None if num_frames is None else (num_frames + 2) // 4 + 1
        short = latents is not None and latents <= int(renderer.config["window_latents"])
        self.memory = StreamMemory(
            num_layers=model.num_layers,
            num_heads=model.num_heads,
            head_dim=model.dim // model.num_heads,
            frame_tokens=model.frame_tokens,
            rotary=model.rotary,
            block_frames=self.block_frames,
            recent_frames=recent_frames,
            max_distance=None if short else int(renderer.config["max_distance"]),
        )
        self.text = model.embed_text(text)

        self.use_structure = strength > 0.0
        self.relax = structure_relaxation(strength)

        self.rng_key = mx.random.key(int(seed))
        self.noise: mx.array | None = None
        self.structure_noise: mx.array | None = None
        if latents is not None:
            self.noise = self._randn(latents)
            if self.relax > 0.0:
                self.structure_noise = self._randn(latents)

        # Reference pass (keys_only)
        ref_lat = model.no_reference if reference is None else reference
        mod, _ = model.embed_time(np.zeros((1, 1), dtype=np.float32))
        tokens = model.patchify(ref_lat, reference_role)
        model(tokens, mod, np.array([REFERENCE_POSITION], dtype=np.int32), self.text, self.memory.reference(), keys_only=True)
        self.memory.materialize()

    def _randn(self, frames: int) -> mx.array:
        self.rng_key, sub = mx.random.split(self.rng_key)
        shape = (1, frames, self.model.latent_size[0], self.model.latent_size[1], self.model.latent_dim)
        arr = mx.random.normal(shape, dtype=mx.float32, key=sub)
        mx.eval(arr)
        return arr

    def _draw(self, tape: mx.array | None, frames: int) -> mx.array:
        return self._randn(frames) if tape is None else tape[:, self.latents : self.latents + frames]

    def _check(self, frames: int) -> None:
        if self.ended:
            raise ValueError("a short block has ended this stream, open a new one to go on")
        if not 0 < frames <= self.next_frames or (self.next_frames - frames) % 4 != 0:
            raise ValueError(
                f"this block takes {self.next_frames} structure frames, or 4 or 8 fewer to end the video. Got {frames}"
            )
        if self.noise is not None and self.latents + (frames + 3) // 4 > self.noise.shape[1]:
            raise ValueError("this block goes beyond the num_frames that the stream was opened with")

    @property
    def next_frames(self) -> int:
        return 4 * self.block_frames - (3 if self.block == 0 else 0)

    def _positions(self, first: int, frames: int) -> np.ndarray:
        return np.arange(first, first + frames, dtype=np.int32) + VIDEO_POSITION

    def _times(self, value: float, frames: int) -> np.ndarray:
        t = np.full((1, frames), float(value) * 1000.0, dtype=np.float32)
        if self.anchor is not None and self.block == 0:
            t[:, 0] = 0.0
        return t

    def _pin(self, latent: mx.array) -> mx.array:
        if self.anchor is None or self.block > 0:
            return latent
        return mx.concatenate([self.anchor.astype(latent.dtype), latent[:, 1:]], axis=1)

    def _read_structure(self, frames: np.ndarray) -> int:
        n = (len(frames) + 3) // 4
        if self.use_structure:
            pixels = self.renderer.to_pixels(frames)[None]  # [1, T, H, W, 3]
            latent = self.renderer.structure_encoder(pixels, self.structure_cache)
            self.structure_cache.materialize()
            if self.relax > 0.0:
                noise = self._draw(self.structure_noise, n)
                latent = (1.0 - self.relax) * latent.astype(mx.float32) + self.relax * noise
            role = STRUCTURE
        else:
            latent = mx.broadcast_to(
                self.model.no_structure,
                (1, n, self.model.latent_size[0], self.model.latent_size[1], self.model.latent_dim),
            )
            role = NO_STRUCTURE
        t = np.full((1, n), self.relax * 1000.0, dtype=np.float32)
        mod, _ = self.model.embed_time(t)
        tokens = self.model.patchify(latent, role)
        pos = self._positions(self.latents, n)
        self.model(tokens, mod, pos, self.text, self.memory.structure(self.block, n), keys_only=True)
        self.memory.materialize()
        return n

    def save(self) -> None:
        if self.unsaved is None:
            return
        block, first, latent = self.unsaved
        self.unsaved = None
        n = latent.shape[1]
        mod, _ = self.model.embed_time(np.zeros((1, n), dtype=np.float32))
        tokens = self.model.patchify(latent, VIDEO)
        pos = self._positions(first, n)
        self.model(tokens, mod, pos, self.text, self.memory.video(block, n), keys_only=True)
        self.memory.materialize()

    def render(self, structure: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Render the next block (`structure` uint8 [N, 704, 1280, 3]). Returns (uint8 frames, timings ms)."""
        t0 = time.perf_counter()
        self._check(len(structure))
        self.save()
        t_save = time.perf_counter()
        n = self._read_structure(structure)
        t_struct = time.perf_counter()

        x = self._draw(self.noise, n)
        pos = self._positions(self.latents, n)
        hidden = None
        for start, end in pairwise(self.times[min(self.block, 1)]):
            x = self._pin(x)
            t_start = self._times(start, n)
            t_end = self._times(end, n)
            mod, emb = self.model.embed_time(t_start)
            mem = self.memory.video(self.block, n)
            hidden = self.model(self.model.patchify(x, VIDEO), mod, pos, self.text, mem)
            vel = self.model.velocity(hidden, emb, t_start, t_end)
            x = x + (end - start) * vel
            mx.eval(x, hidden)
        x = self._pin(x).astype(self.model.dtype)
        mx.eval(x)
        t_dit = time.perf_counter()

        assert hidden is not None
        tokens = hidden.reshape(1, n, self.model.grid[0], self.model.grid[1], self.model.dim)
        frames_mx, self.readout_state = self.renderer.readout.decode(tokens, self.readout_state)
        out_u8 = self.renderer.to_uint8(frames_mx)
        mx.eval(out_u8)
        out_np = np.asarray(out_u8, dtype=np.uint8)
        t_dec = time.perf_counter()

        self.unsaved = (self.block, self.latents, x)
        self.ended = len(structure) < self.next_frames
        self.block += 1
        self.latents += n

        timings = {
            "save_ms": (t_save - t0) * 1000.0,
            "structure_ms": (t_struct - t_save) * 1000.0,
            "dit_ms": (t_dit - t_struct) * 1000.0,
            "readout_ms": (t_dec - t_dit) * 1000.0,
            "total_ms": (t_dec - t0) * 1000.0,
        }
        return out_np, timings


class PixRenderer:
    """Pure MLX PixRenderer streaming pipeline."""

    def __init__(
        self,
        config: dict,
        transformer: RendererTransformer,
        structure_encoder: StructureEncoder,
        appearance_encoder: AppearanceEncoder,
        readout: PixelReadout,
        text_encoder: PixTextEncoder | None = None,
    ):
        self.config = config
        self.transformer = transformer
        self.structure_encoder = structure_encoder
        self.appearance_encoder = appearance_encoder
        self.readout = readout
        self.text_encoder = text_encoder
        self.last_text: tuple[str, mx.array] | None = None

    @classmethod
    def from_pretrained(
        cls,
        weights_dir: str | Path,
        *,
        variant: str = "streaming",
        t5_dir: str | Path | None = None,
        prompt_cache_dir: str | Path | None = None,
        dtype: str = "bfloat16",
        quantize_bits: int | None = None,
        quantize_group_size: int = 64,
        readout_dtype: str = "bfloat16",
        cache_limit_gb: float = 4.0,
    ) -> PixRenderer:
        if cache_limit_gb is not None and cache_limit_gb > 0:
            mx.set_cache_limit(int(cache_limit_gb * 1024**3))
        folder = resolve_repo_or_dir(weights_dir, allow_patterns=[f"{variant}/*", "encoders/*", "config.json"])
        config = load_variant_config(folder, variant)
        dt = resolve_dtype(dtype)
        rd_dt = resolve_dtype(readout_dtype)

        t_cfg = dict(config["transformer"])
        t_cfg["latent_size"] = tuple(t_cfg["latent_size"])
        transformer = RendererTransformer(**t_cfg)
        structure_encoder = StructureEncoder()
        appearance_encoder = AppearanceEncoder()
        readout = PixelReadout(t_cfg["dim"])

        mlx_q = config.get("mlx_quantization")
        if mlx_q and mlx_q.get("format") == "mlx_native":
            if quantize_bits is not None:
                raise ValueError(
                    "Loaded checkpoint is already pre-quantized (mlx_native); omit quantize_bits."
                )
            quantize_transformer_blocks(
                transformer,
                bits=int(mlx_q["bits"]),
                group_size=int(mlx_q["group_size"]),
            )
            t_items: list[tuple[str, mx.array]] = []
            for shard in sorted((folder / variant).glob("transformer*.safetensors")):
                t_items.extend(mx.load(str(shard)).items())
            if not t_items:
                raise FileNotFoundError(f"No transformer*.safetensors found in {folder / variant}")
            transformer.load_weights(t_items, strict=True)
            structure_encoder.load_weights(
                list(mx.load(str(folder / variant / "structure_encoder.safetensors")).items()), strict=True
            )
            appearance_encoder.load_weights(
                list(mx.load(str(folder / "encoders" / "appearance_encoder.safetensors")).items()), strict=True
            )
            readout.load_weights(
                list(mx.load(str(folder / variant / "readout.safetensors")).items()), strict=True
            )
        else:
            load_transformer_weights(transformer, folder / variant, dtype=dt)
            if quantize_bits is not None:
                quantize_transformer_blocks(transformer, bits=int(quantize_bits), group_size=int(quantize_group_size))
            load_encoder_weights(structure_encoder, str(folder / variant / "structure_encoder.safetensors"), dtype=dt)
            load_encoder_weights(appearance_encoder, str(folder / "encoders" / "appearance_encoder.safetensors"), dtype=dt)
            load_readout_weights(readout, str(folder / variant / "readout.safetensors"), dtype=rd_dt)

        mx.eval(transformer.parameters())
        mx.eval(structure_encoder.parameters())
        mx.eval(appearance_encoder.parameters())
        mx.eval(readout.parameters())

        text_encoder = PixTextEncoder(t5_dir, cache_dir=prompt_cache_dir) if t5_dir else None
        mx.clear_cache()
        return cls(config, transformer, structure_encoder, appearance_encoder, readout, text_encoder)

    def to_pixels(self, frames: np.ndarray) -> mx.array:
        if frames.shape[-3:] != (HEIGHT, WIDTH, 3) or frames.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB frames of {HEIGHT}x{WIDTH}, got {frames.dtype} {frames.shape}")
        arr = mx.array(np.ascontiguousarray(frames)).astype(mx.float32)
        return (arr / 127.5 - 1.0).astype(self.transformer.dtype)

    @staticmethod
    def to_uint8(frames: mx.array) -> mx.array:
        return mx.round((mx.clip(frames.astype(mx.float32), -1.0, 1.0) + 1.0) * 127.5).astype(mx.uint8)

    def encode_image(self, image: np.ndarray) -> mx.array:
        pix = self.to_pixels(image)[None, None]  # [1, 1, H, W, 3]
        lat = self.appearance_encoder(pix)
        mx.eval(lat)
        return lat

    def encode_prompt(self, prompt: str | mx.array, unload_t5: bool = True) -> mx.array:
        if not isinstance(prompt, str):
            return prompt
        if self.last_text is not None and self.last_text[0] == prompt:
            return self.last_text[1]
        if self.text_encoder is None:
            raise ValueError("renderer loaded without t5_dir; pass prompt embedding array")
        emb = self.text_encoder.encode(prompt, unload=unload_t5)
        self.last_text = (prompt, emb)
        return emb

    def _reference(self, first_frame: np.ndarray | None, reference_image: np.ndarray | None) -> tuple[mx.array | None, int]:
        if first_frame is not None and reference_image is not None:
            raise ValueError("give first_frame or reference_image, not both")
        if first_frame is not None:
            return self.encode_image(first_frame), FIRST_FRAME
        if reference_image is not None:
            return self.encode_image(reference_image), REFERENCE_IMAGE
        return None, NO_REFERENCE

    def stream(
        self,
        *,
        prompt: str | mx.array,
        first_frame: np.ndarray | None = None,
        reference_image: np.ndarray | None = None,
        strength: float = 1.0,
        seed: int = 0,
        num_frames: int | None = None,
        fast: bool = False,
    ) -> Stream:
        if self.config["mode"] != "streaming":
            raise ValueError("stream() requires variant='streaming'")
        if strength != 0.0 and not MIN_STRENGTH <= strength <= 1.0:
            raise ValueError(f"strength must be 0 or in [{MIN_STRENGTH}, 1.0], got {strength}")
        preset = self.config["fast"] if fast else self.config
        ref_lat, role = self._reference(first_frame, reference_image)
        text_emb = self.encode_prompt(prompt)
        return Stream(
            self,
            text=text_emb,
            reference=ref_lat,
            reference_role=role,
            strength=strength,
            seed=seed,
            num_frames=num_frames,
            steps=tuple(int(x) for x in preset["num_steps"]),
            recent_frames=int(preset["recent_frames"]),
        )

    def iterate(self, structure: np.ndarray, **options) -> Iterator[tuple[np.ndarray, dict[str, float]]]:
        if not len(structure):
            raise ValueError("empty structure video")
        st = self.stream(num_frames=len(structure), **options)
        start, end, done = 0, _full(len(structure)), 0
        while start < end:
            stop = min(start + st.next_frames, end)
            frames, timing = st.render(_cut(structure, start, stop))
            trimmed = frames[: len(structure) - done]
            done += len(trimmed)
            start = stop
            yield trimmed, timing
        st.save()

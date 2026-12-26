"""Fixed-size ring-buffer KV memory for streaming PixRenderer (zero-copy slot references)."""
from __future__ import annotations

import math

import mlx.core as mx

from .layers import RotaryEmbedding, rotate_time_prefix


def _join(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    joined: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if joined and joined[-1][1] == start:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


class StreamMemory:
    """Slot-based bounded KV memory matching upstream `StreamMemory` semantics exactly.

    Each slot holds `slot_frames = gcd(block_frames, recent_frames)` latent frames (either
    structure or video role) as an immutable MLX array `[1, H, n*S, D]`. Updating a slot
    simply replaces the reference (O(1), zero large buffer copy), and bounded memory is
    enforced because only `1 + 2*block_frames + 2*(recent_frames + block_frames)` slots exist.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        frame_tokens: int,
        rotary: RotaryEmbedding,
        *,
        block_frames: int = 3,
        recent_frames: int = 9,
        max_distance: int | None = 38,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.frame_tokens = frame_tokens
        self.rotary = rotary
        self.block_frames = block_frames
        self.recent_frames = recent_frames
        self.max_distance = max_distance
        self.slot_frames = math.gcd(block_frames, recent_frames)
        self.ring = recent_frames + block_frames
        self.num_unit_slots = 1 + 2 * block_frames + 2 * self.ring
        assert self.slot_frames >= 1

        # Store per-layer slot tables keyed by logical slot start `at` (unit: latent frames).
        self.keys: list[dict[int, mx.array]] = [{} for _ in range(num_layers)]
        self.values: list[dict[int, mx.array]] = [{} for _ in range(num_layers)]

        # Originals of reference + block 0 (for far-key rotation when max_distance is active).
        self.offset = 0
        self.originals: list[dict[int, mx.array]] = [{} for _ in range(num_layers)] if max_distance is not None else []
        self._pinned_end = 1 + 2 * block_frames

        self.write: list[tuple[int, int]] = []
        self.read: list[tuple[int, int]] = []

    def _places(self, start: int, end: int, video: bool) -> list[tuple[int, int]]:
        n = self.slot_frames
        places = []
        for frame in range(start, end, n):
            kept = frame if frame < self.block_frames else self.block_frames + (frame - self.block_frames) % self.ring
            at = 1 + 2 * kept + n * (1 if video else 0)
            places.append((at, at + min(n, end - frame)))
        return places

    def reference(self) -> StreamMemory:
        self.write = self.read = [(0, 1)]
        return self

    def structure(self, block: int, frames: int) -> StreamMemory:
        self._follow(block)
        first = block * self.block_frames
        self.write = self._places(first, first + frames, video=False)
        self.read = _join([(0, 1), *self.write])
        return self

    def video(self, block: int, frames: int) -> StreamMemory:
        n = self.block_frames
        first = block * n
        self.write = self._places(first, first + frames, video=True)
        ranges = [(0, 1), *self._places(first, first + frames, video=False), *self.write]
        for start, end in ((0, min(n, first)), (max(n, first - self.recent_frames), first)):
            ranges += self._places(start, end, video=False) + self._places(start, end, video=True)
        self.read = _join(ranges)
        return self

    def _follow(self, block: int) -> None:
        offset = 0 if self.max_distance is None else max(0, block * self.block_frames - self.max_distance)
        if offset == self.offset:
            return
        if self.offset == 0:
            for layer in range(self.num_layers):
                for at, arr in self.keys[layer].items():
                    if at < self._pinned_end:
                        self.originals[layer][at] = arr
        tc, ts = self.rotary.time_tables(offset + 1)
        cos_vec = tc[offset]
        sin_vec = ts[offset]
        for layer in range(self.num_layers):
            for at, orig in self.originals[layer].items():
                self.keys[layer][at] = rotate_time_prefix(orig, cos_vec, sin_vec)
        self.offset = offset

    def _slice_read(self, table: dict[int, mx.array], a: int, b: int) -> list[mx.array]:
        """Collect contiguous chunks covering unit latent-frame range [a, b)."""
        out = []
        cur = a
        # Map each slot key to its end frame.
        sorted_keys = sorted(table.keys())
        s = self.frame_tokens
        for k_start in sorted_keys:
            arr = table[k_start]
            k_len = arr.shape[2] // s
            k_end = k_start + k_len
            if k_end <= cur:
                continue
            if k_start >= b:
                break
            lo = max(cur, k_start)
            hi = min(b, k_end)
            if lo == k_start and hi == k_end:
                out.append(arr)
            else:
                out.append(arr[:, :, (lo - k_start) * s : (hi - k_start) * s, :])
            cur = hi
            if cur == b:
                break
        if cur != b:
            raise RuntimeError(f"KV cache missing frames in range [{a}, {b}), stopped at {cur}")
        return out

    def attend(self, layer: int, key: mx.array, value: mx.array) -> tuple[mx.array, mx.array]:
        s = self.frame_tokens
        done = 0
        k_tab = self.keys[layer]
        v_tab = self.values[layer]
        for a, b in self.write:
            seg_len = (b - a) * s
            k_part = key[:, :, done : done + seg_len, :]
            v_part = value[:, :, done : done + seg_len, :]
            k_tab[a] = k_part
            v_tab[a] = v_part
            # Drop any stale overlapping key starting inside (a, b) (e.g. shorter final block).
            for stale in [sk for sk in list(k_tab.keys()) if a < sk < b]:
                del k_tab[stale]
                del v_tab[stale]
            done += seg_len

        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        for a, b in self.read:
            parts_k.extend(self._slice_read(k_tab, a, b))
            parts_v.extend(self._slice_read(v_tab, a, b))
        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def materialize(self) -> None:
        """Evaluate all cached KV arrays so computation graphs are freed immediately."""
        arrays: list[mx.array] = []
        for k_tab, v_tab in zip(self.keys, self.values):
            arrays.extend(k_tab.values())
            arrays.extend(v_tab.values())
        if arrays:
            mx.eval(*arrays)


class ClipMemory:
    """Offline bidirectional memory keeping reference + structure KVs only."""

    def __init__(self, num_layers: int):
        self.prefix: list[list[tuple[mx.array, mx.array]]] = [[] for _ in range(num_layers)]
        self.keep = False

    def condition(self) -> ClipMemory:
        self.keep = True
        return self

    def video(self) -> ClipMemory:
        self.keep = False
        return self

    def attend(self, layer: int, key: mx.array, value: mx.array) -> tuple[mx.array, mx.array]:
        pairs = [*self.prefix[layer], (key, value)]
        if self.keep:
            self.prefix[layer].append((key, value))
        if len(pairs) == 1:
            return key, value
        return mx.concatenate([k for k, _ in pairs], axis=2), mx.concatenate([v for _, v in pairs], axis=2)

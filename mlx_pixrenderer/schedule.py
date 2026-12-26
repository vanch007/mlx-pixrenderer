"""Few-step shifted interval sampling schedule (exact float64 matching upstream)."""
from __future__ import annotations

import numpy as np


def interval_times(num_steps: int = 4, shift: float = 5.0, last_step: float = 0.1) -> list[float]:
    """Return times 1.0 = t_0 > ... > t_n = 0.0 whose intervals the renderer steps through."""
    raw = 1.0 - np.arange(num_steps, dtype=np.float64) / (num_steps - 1 + last_step)
    raw = np.concatenate([raw, np.zeros(1, dtype=np.float64)]).astype(np.float32)
    shifted = shift * raw / (1.0 + (shift - 1.0) * raw)
    return [float(x) for x in shifted]

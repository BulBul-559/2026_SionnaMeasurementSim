"""Stable synthetic payloads for the transmitter and independent evaluator."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Seed = int | Sequence[int] | np.ndarray


def draw_bits(records: int, tb_size: int, seed: Seed) -> np.ndarray:
    if not isinstance(records, (int, np.integer)) or records < 1:
        raise ValueError("positive record count required")

    def draw(key: int, count: int) -> np.ndarray:
        if not isinstance(key, (int, np.integer)) or key < 0:
            raise ValueError("nonnegative integer seed required")
        return (
            np.random.default_rng(int(key))
            .integers(
                2,
                size=(count, tb_size),
                dtype=np.int8,
            )
            .astype(np.uint8)
        )

    if isinstance(seed, (int, np.integer)):
        return draw(seed, records)
    if (
        not isinstance(seed, (Sequence, np.ndarray))
        or isinstance(seed, np.ndarray)
        and seed.ndim != 1
        or len(seed) != records
    ):
        raise ValueError("one payload seed per record required")
    return np.concatenate([draw(key, 1) for key in seed], axis=0)

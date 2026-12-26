"""Frequency sampling of a physical channel. All frequencies are in Hz."""

from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np

from sionna_measurement_sim.domain.frequency import FrequencyGrid

GridLayout = Literal["centered_fft", "legacy_symmetric"]


def payload_seeds(
    seed: int, scenes: np.ndarray, links: np.ndarray, snapshots: np.ndarray
) -> list[int]:
    """Transmit payload is paired across noise trials, independent of work order."""
    return [
        int.from_bytes(
            hashlib.sha256(f"payload_v1/{seed}/{scene}/{int(link)}/{int(snap)}".encode()).digest()[
                :8
            ],
            "big",
        )
        for scene, link, snap in zip(scenes, links, snapshots, strict=True)
    ]


def sample_grid(
    carrier_hz: float, count: int, spacing_hz: float, layout: GridLayout
) -> FrequencyGrid:
    """Keep the legacy half-bin convention available only by explicit choice."""
    if count < 1 or not np.isfinite([carrier_hz, spacing_hz]).all() or spacing_hz <= 0:
        raise ValueError("invalid carrier or sampling grid")
    if layout == "legacy_symmetric":
        return FrequencyGrid.from_center_bandwidth(carrier_hz, count * spacing_hz, count)
    if layout != "centered_fft":
        raise ValueError(f"unsupported grid layout: {layout}")
    bins = np.arange(count) - count // 2
    return FrequencyGrid(carrier_hz, count * spacing_hz, carrier_hz + bins * spacing_hz)


def frequency_indices(source_hz: np.ndarray, target_hz: np.ndarray) -> np.ndarray:
    """Match actual physical frequencies, never by count or fractional tolerance at RF."""
    source = np.asarray(source_hz, dtype=np.float64)
    target = np.asarray(target_hz, dtype=np.float64)
    for axis in (source, target):
        if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
            raise ValueError("expected non-empty finite frequency vector")
        if np.any(np.diff(axis) <= 0):
            raise ValueError("frequency vector must be strictly increasing")
    pos = np.searchsorted(source, target)
    right = np.minimum(pos, source.size - 1)
    left = np.maximum(pos - 1, 0)
    idx = np.where(abs(source[left] - target) < abs(source[right] - target), left, right)
    if not np.allclose(source[idx], target, rtol=0, atol=1e-5) or np.any(np.diff(idx) <= 0):
        raise ValueError("unmatched frequency grid: exact CFR bins or in-band CIR required")
    return idx


def sample_cir(
    coefficients: np.ndarray,
    delays_s: np.ndarray,
    valid: np.ndarray,
    offsets_hz: np.ndarray,
    *,
    tile_paths: int = 1024,
) -> np.ndarray:
    """Baseband b includes carrier phase. Sum only valid paths in bounded tiles."""
    a, tau, mask = np.asarray(coefficients), np.asarray(delays_s), np.asarray(valid)
    offsets = np.asarray(offsets_hz, dtype=np.float64)
    if not a.ndim or a.shape != tau.shape or a.shape != mask.shape or mask.dtype != np.bool_:
        raise ValueError("CIR requires aligned coefficients, delays and boolean valid mask")
    if offsets.ndim != 1 or not offsets.size or not np.isfinite(offsets).all() or tile_paths < 1:
        raise ValueError("invalid frequency offsets or tile size")
    result = np.zeros((*a.shape[:-1], offsets.size), np.complex128)
    for key in np.ndindex(a.shape[:-1]):
        indices = np.flatnonzero(mask[key])
        for start in range(0, len(indices), tile_paths):
            subset = indices[start : start + tile_paths]
            b = a[key][subset].astype(np.complex128)
            delays = tau[key][subset].astype(np.float64)
            if not np.isfinite(b).all() or not np.isfinite(delays).all() or np.any(delays < 0):
                raise ValueError("invalid coefficient or delay on active CIR path")
            for k in range(0, offsets.size, 256):
                block = slice(k, k + 256)
                phase = -2j * np.pi * delays[:, None] * offsets[block]
                result[key][block] += b @ np.exp(phase)
    return result.astype(np.complex64)

"""Explicit FFT bin mapping for ranging and the historical 4115sim SISO grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sionna_measurement_sim.domain.frequency import FrequencyGrid


@dataclass(frozen=True)
class RangingFrequencyAxis:
    """Measured frequencies and signed offsets on a possibly sparse FFT grid.

    Uniform grids may have a common fractional-bin carrier offset. It contributes
    only a common phase to a time-domain profile and does not change its power.
    """

    frequencies_hz: np.ndarray
    bin_offsets: np.ndarray
    spacing_hz: float
    fft_size: int

    def __post_init__(self) -> None:
        bins = np.asarray(self.bin_offsets)
        freq = np.asarray(self.frequencies_hz, dtype=np.float64)
        if freq.ndim != 1 or freq.size < 2 or bins.shape != freq.shape:
            raise ValueError("need at least two frequencies and one bin per frequency")
        if not np.isfinite(self.spacing_hz) or self.spacing_hz <= 0:
            raise ValueError("subcarrier spacing must be finite and positive")
        if not isinstance(self.fft_size, (int, np.integer)) or self.fft_size < freq.size:
            raise ValueError("FFT size cannot be smaller than active bin count")
        if (bins.dtype.kind not in "iu" or np.any(bins[1:] <= bins[:-1])
                or np.any(bins < -(self.fft_size // 2))
                or np.any(bins >= (self.fft_size + 1) // 2)):
            raise ValueError("expected increasing signed integer FFT bins in range")
        bins = bins.astype(np.int64)
        if not np.allclose(freq - freq[0], (bins - bins[0]) * self.spacing_hz,
                           rtol=0.0, atol=1e-4):
            raise ValueError("frequencies do not lie on the supplied FFT bin lattice")
        object.__setattr__(self, "frequencies_hz", freq)
        object.__setattr__(self, "bin_offsets", bins)

    @classmethod
    def from_grid(cls, grid: FrequencyGrid) -> RangingFrequencyAxis:
        """Resolve dense grids and sparse grids with an unambiguous FFT size."""
        freq = grid.frequencies_hz
        if freq.size < 2:
            raise ValueError("ranging requires at least two subcarriers")
        gaps = np.diff(freq)
        step = float(np.min(gaps))
        if np.allclose(gaps, step, rtol=0.0, atol=1e-4):
            size = int(freq.size)
            # Avoid magnifying floating point error at high carrier frequencies.
            step = float((freq[-1] - freq[0]) / (size - 1))
            bins = np.arange(size) - size // 2
        else:
            size = round(grid.bandwidth_hz / step)
            if size > 65536 or not np.isclose(grid.bandwidth_hz, size * step, rtol=1e-8):
                raise ValueError("ambiguous sparse FFT size, supply RangingFrequencyAxis")
            step = grid.bandwidth_hz / size
            bins = np.rint((freq - grid.center_frequency_hz) / step).astype(np.int64)
            if not np.allclose(freq, grid.center_frequency_hz + bins * step,
                               rtol=0.0, atol=1e-4):
                raise ValueError("sparse frequencies must match integer FFT bins")
        return cls(freq, bins, step, size)

    def to_fft_grid(self, values: np.ndarray, *, oversampling: int = 1) -> np.ndarray:
        """Scatter measured bins into NumPy FFT order. Missing bins carry zero weight."""
        values = np.asarray(values)
        if values.ndim < 1 or values.shape[-1] != self.bin_offsets.size:
            raise ValueError("subcarrier count does not match the frequency axis")
        if not isinstance(oversampling, (int, np.integer)) or oversampling < 1:
            raise ValueError("oversampling must be a positive integer")
        size = self.fft_size * oversampling
        out = np.zeros((*values.shape[:-1], size), dtype=values.dtype)
        out[..., self.bin_offsets % size] = values
        return out


def read_4115sim_axis(h5: Any) -> RangingFrequencyAxis:
    """Read frequency metadata only from an open 4115sim raw or packed H5 file.

    Raw files contain 245 bins including DC. Packed files keep 242 bins and
    omit -1, 0 and +1. Both map onto the same 256-bin, 20 MS/s FFT.
    """
    group = h5["frequency"]
    center = float(group["center_frequency_hz"][()])
    spacing = float(group["subcarrier_spacing_hz"][()])
    if center not in (2.412e9, 2.437e9, 2.462e9) or spacing != 78_125.0:
        raise ValueError("expected 4115sim 2.4 GHz grid with 78125 Hz spacing")
    bins = np.arange(-122, 123)
    count = int(group["num_subcarriers"][()])
    if count == 242:
        bins = bins[np.abs(bins) > 1]
    elif count != 245:
        raise ValueError("expected 4115sim grid with 245 or 242 bins")
    if "bin_offsets" in group and not np.array_equal(group["bin_offsets"][()], bins):
        raise ValueError("4115sim bin_offsets do not match the declared layout")
    freq = np.asarray(group["frequencies_hz"][()], np.float64)
    if not np.array_equal(freq, center + bins * spacing):
        raise ValueError("4115sim frequencies do not match the physical bins")
    return RangingFrequencyAxis(freq, bins, spacing, 256)

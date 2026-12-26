"""OFDM waveform synthesis between selected physical FFT bins and explicit CIR paths."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sionna_measurement_sim.phy.time_channel import (
    Prefix,
    _integer,
    _prefix,
    apply_time_channel,
    cir_to_impulse_response,
)


def synthesize_iq(
    tx_grid: np.ndarray,
    coefficients: np.ndarray,
    delays_s: np.ndarray,
    valid: np.ndarray,
    *,
    fft_size: int,
    bin_indices: Sequence[int] | np.ndarray,
    spacing_hz: float,
    cp_length: Prefix,
    half_width: int,
    window_offset: int | None = None,
    doppler_hz: np.ndarray | None = None,
    tx_ids: np.ndarray | None = None,
    tx_effects: Sequence[dict] = (),
) -> tuple[np.ndarray, dict[str, np.ndarray | int | float]]:
    """Send [record,tx,symbol,K] through [record,rx,tx,path] baseband CIR.

    Bin k is at k*spacing_hz relative to the CIR carrier. The returned
    [record,rx,symbol,K] array follows the input bin order. Metadata includes
    the pre-receiver stream with signed time origin and convolution tail.
    Optional per-UE TX effects use the CP-inclusive sample clock from zero.
    """
    grid = np.asarray(tx_grid)
    if grid.ndim != 4 or min(grid.shape) == 0 or grid.dtype.kind not in "cifu":
        raise ValueError("expected nonempty TX [record,tx,symbol,frequency]")
    if not np.isfinite(grid).all():
        raise ValueError("non-finite TX grid")
    records, tx, symbols, occupied = grid.shape
    n = _integer(fft_size, "fft_size")
    if n < 1:
        raise ValueError("fft_size must be positive")
    bins = np.asarray(bin_indices)
    if bins.shape != (occupied,) or bins.dtype.kind != "i":
        raise ValueError("expected one signed integer FFT bin per TX grid frequency")
    if np.any(bins < -(n // 2)) or np.any(bins >= n - n // 2):
        raise ValueError("FFT bin outside centered grid")
    if np.unique(bins).size != occupied:
        raise ValueError("duplicate FFT bin")
    spacing = np.asarray(spacing_hz)
    if spacing.ndim or spacing.dtype.kind not in "fiu" or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing_hz must be a positive finite scalar")
    cp = _prefix(cp_length, symbols, n)
    shape = np.shape(coefficients)
    if len(shape) != 4 or shape[0] != records or shape[2] != tx:
        raise ValueError("CIR record and transmit antenna axes must match the TX grid")

    if doppler_hz is None:
        channel = cir_to_impulse_response(
            coefficients, delays_s, valid, n * float(spacing), half_width=half_width
        )
    else:
        from sionna_measurement_sim.phy.doppler_channel import DopplerChannel

        channel = DopplerChannel(
            coefficients, delays_s, valid, doppler_hz, n * float(spacing), half_width=half_width
        )
    columns = bins.astype(np.intp) + n // 2
    full = np.zeros((records, tx, symbols, n), dtype=np.complex128)
    full[..., columns] = grid
    frame = apply_time_channel(
        full, channel, cp, window_offset=window_offset, tx_ids=tx_ids, tx_effects=tx_effects
    )
    return np.take(frame.rx_grid, columns, axis=-1), {
        "rx_samples": frame.rx_samples,
        "first_sample": frame.first_sample,
        "window_offset": frame.window_offset,
        "sample_rate_hz": channel.sample_rate_hz,
        "cp_length": cp.copy(),
        "cp_sufficient": frame.cp_sufficient,
        "record_bounds": frame.record_bounds,
    }

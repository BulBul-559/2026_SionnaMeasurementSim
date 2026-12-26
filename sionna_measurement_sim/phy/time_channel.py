"""Discrete-time MIMO OFDM reference. All waveform math is complex128.

Each record has its own stream. Within a record all symbols are contiguous
and every TX port contributes coherently to each RX port. See
docs/refactor/time-channel.md for clock, window and interpolation conventions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sionna_measurement_sim.phy.doppler_channel import DopplerChannel

import numpy as np

from sionna_measurement_sim.phy.tx_effects import apply_tx_effects

Prefix = int | Sequence[int] | np.ndarray


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _samples(value: np.ndarray, rank: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.complex128)
    if array.ndim != rank or min(array.shape) == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite nonempty rank-{rank} array")
    return array


def _prefix(cp_length: Prefix, symbols: int, fft_size: int) -> np.ndarray:
    cp = np.asarray(cp_length)
    if cp.ndim == 0:
        cp = np.repeat(cp, symbols)
    if (
        cp.shape != (symbols,)
        or cp.dtype.kind not in "iu"
        or np.any(cp < 0)
        or np.any(cp > fft_size)
    ):
        raise ValueError("CP must be an integer in [0, FFT size] per symbol")
    return cp.astype(np.int64)


@dataclass(frozen=True)
class ImpulseResponse:
    """taps[record, rx, tx, k] has physical lag first_lag+k samples."""

    taps: np.ndarray
    sample_rate_hz: float
    first_lag: int = 0

    def __post_init__(self) -> None:
        taps = _samples(self.taps, 4, "taps")
        first = _integer(self.first_lag, "first_lag")
        if not 0 <= -first < taps.shape[-1]:
            raise ValueError("tap axis must include the zero lag")
        if not np.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("invalid sample rate")
        object.__setattr__(self, "first_lag", first)
        object.__setattr__(self, "taps", taps)


def _kernel_plan(delays: np.ndarray, width: int, limit: int):
    if np.any(delays >= limit):
        raise ValueError("absolute delay exceeds max_taps")
    rounded = np.rint(delays)
    integer = np.abs(rounded - delays) <= 1e-12
    # A fractional kernel has 2*width taps at floor(d)-width+1 ... floor(d)+width.
    left = np.where(integer, rounded, np.floor(delays) - width + 1)
    right = np.where(integer, rounded, np.floor(delays) + width)
    first = int(left.min(initial=0))
    last = int(right.max(initial=0))
    if last - first + 1 > limit:
        raise ValueError("fractional delay support exceeds max_taps")
    return rounded, integer, left, first, last


def cir_lag_span(delays_s, valid, sample_rate_hz, half_width) -> tuple[int, int]:
    """Inclusive lag span for rectangular storage, without building gains or waveforms."""
    delays = delays_s[valid].astype(np.float64) * sample_rate_hz
    if not np.isfinite(delays).all() or np.any(delays < 0):
        raise ValueError("invalid active CIR path")
    *_, first, last = _kernel_plan(delays, half_width, 65536)
    return first, last


def cir_to_impulse_response(
    coefficients: np.ndarray,
    delays_s: np.ndarray,
    valid: np.ndarray,
    sample_rate_hz: float,
    *,
    half_width: int = 16,
    max_taps: int = 65536,
) -> ImpulseResponse:
    """Discretize absolute-delay baseband paths with shape [record,rx,tx,path].

    Integers land on exact taps. Fractional paths use a symmetric Hann window
    on sinc(lag-delay_samples), normalized to preserve each path's DC gain.
    Keep the signed time origin and reject excessive support instead of clipping.
    """
    a, tau, mask = map(np.asarray, (coefficients, delays_s, valid))
    if (
        a.ndim != 4
        or a.shape != tau.shape
        or a.shape != mask.shape
        or min(a.shape[:3]) == 0
        or mask.dtype.kind != "b"
        or tau.dtype.kind not in "fiu"
        or a.dtype.kind not in "cfiu"
    ):
        raise ValueError("expected aligned CIR coefficients, delays and a boolean mask")
    width = _integer(half_width, "half_width")
    limit = _integer(max_taps, "max_taps")
    if width < 1 or limit < 1 or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("positive sample rate, half_width and max_taps required")
    active = np.nonzero(mask)
    gains = a[active].astype(np.complex128)
    delays = tau[active].astype(np.float64) * sample_rate_hz
    if not np.isfinite(gains).all() or not np.isfinite(delays).all() or np.any(delays < 0):
        raise ValueError("invalid active CIR path")
    rounded, integer, left, first, last = _kernel_plan(delays, width, limit)
    taps = np.zeros((*mask.shape[:3], last - first + 1), dtype=np.complex128)
    pairs = active[:3]
    exact = tuple(axis[integer] for axis in pairs) + (rounded[integer].astype(int) - first,)
    np.add.at(taps, exact, gains[integer])
    fractional = np.flatnonzero(~integer)
    for start in range(0, fractional.size, 256):
        idx = fractional[start : start + 256]
        lags = left[idx, None].astype(int) + np.arange(2 * width)
        x = lags - delays[idx, None]
        weights = np.sinc(x) * (0.5 + 0.5 * np.cos(np.pi * x / width))
        weights /= np.sum(weights, axis=1, keepdims=True)
        where = tuple(axis[idx, None] for axis in pairs) + (lags - first,)
        np.add.at(taps, where, gains[idx, None] * weights)
    return ImpulseResponse(taps, sample_rate_hz, first)


def ofdm_modulate(tx_grid: np.ndarray, cp_length: Prefix) -> np.ndarray:
    """Centered full FFT bins [record,tx,symbol,frequency] -> [record,tx,sample]."""
    grid = _samples(tx_grid, 4, "tx_grid")
    symbols, n = grid.shape[-2:]
    cp = _prefix(cp_length, symbols, n)
    useful = np.fft.ifft(np.fft.ifftshift(grid, axes=-1), axis=-1, norm="ortho")
    parts = []
    for s, prefix in enumerate(cp):
        block = useful[..., s, :]
        parts.extend((block[..., n - prefix :], block))
    return np.concatenate(parts, axis=-1)


def convolve_block(
    tx_samples: np.ndarray,
    channel: ImpulseResponse,
    state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """MIMO linear convolution. Return the block and the next overlap-add tail.

    The initial state is zero. Carry state unchanged into the next block of the
    same stream and append the final tail exactly once to flush the channel.
    """
    x = _samples(tx_samples, 3, "tx_samples")
    h = channel.taps
    records, rx, tx, length = h.shape
    if x.shape[:2] != (records, tx):
        raise ValueError("channel and TX record/antenna axes differ")
    n = x.shape[-1]
    out = np.zeros((records, rx, n + length - 1), dtype=np.complex128)
    if state is not None:
        state = np.asarray(state, dtype=np.complex128)
        if state.shape != (records, rx, length - 1) or not np.isfinite(state).all():
            raise ValueError("invalid convolution state")
        out[..., : length - 1] = state
    for r, j, i in np.ndindex(records, rx, tx):
        # Keep reduction order independent of zero padding from unrelated records.
        taps = h[r, j, i]
        nz = np.flatnonzero(taps)
        if nz.size:
            left, right = nz[0], nz[-1] + 1
            out[r, j, left : n + right - 1] += np.convolve(x[r, i], taps[left:right])
    return out[..., :n], out[..., n:].copy()


def ofdm_demodulate(
    rx_samples: np.ndarray,
    fft_size: int,
    cp_length: Prefix,
    *,
    symbols: int,
    first_sample: int = 0,
    window_offset: int | np.ndarray = 0,
    align_to_grid: bool = True,
) -> np.ndarray:
    """Read FFT windows from continuous complex IQ, using signed sample clocks.

    The FFT window begins window_offset samples after the nominal useful start.
    A vector specifies one window per record, shared across receive ports.
    Optional alignment removes only the known circular timing shift.
    """
    rx = _samples(rx_samples, 3, "rx_samples")
    n = _integer(fft_size, "fft_size")
    symbols = _integer(symbols, "symbols")
    first = _integer(first_sample, "first_sample")
    offsets = np.asarray(window_offset)
    if offsets.ndim:
        if offsets.shape != (len(rx),) or offsets.dtype.kind not in "iu":
            raise ValueError("expected one integer FFT window per record")
        return np.concatenate(
            [
                ofdm_demodulate(
                    rx[i : i + 1],
                    n,
                    cp_length,
                    symbols=symbols,
                    first_sample=first,
                    window_offset=int(offset),
                    align_to_grid=align_to_grid,
                )
                for i, offset in enumerate(offsets)
            ]
        )
    w = _integer(window_offset, "window_offset")
    if n < 1 or symbols < 1:
        raise ValueError("positive FFT size and symbol count required")
    cp = _prefix(cp_length, symbols, n)
    starts = np.arange(symbols) * n + np.cumsum(cp) + w - first
    if starts[0] < 0 or starts[-1] + n > rx.shape[-1]:
        raise ValueError("receive window outside recorded stream")
    blocks = np.stack([rx[..., k : k + n] for k in starts], axis=-2)
    if align_to_grid and w:
        blocks = np.roll(blocks, w, axis=-1)
    return np.fft.fftshift(np.fft.fft(blocks, axis=-1, norm="ortho"), axes=-1)


@dataclass(frozen=True)
class TimeChannelResult:
    tx_samples: np.ndarray
    rx_samples: np.ndarray
    rx_grid: np.ndarray
    cp_sufficient: np.ndarray
    first_sample: int
    window_offset: int | np.ndarray
    record_bounds: np.ndarray


def apply_time_channel(
    tx_grid: np.ndarray,
    channel: ImpulseResponse | DopplerChannel,
    cp_length: Prefix,
    *,
    window_offset: int | None = None,
    align_to_grid: bool = True,
    tx_ids: np.ndarray | None = None,
    tx_effects: Sequence[dict] = (),
) -> TimeChannelResult:
    """Transmit a whole frame. tx_samples holds the actual signal entering the FIR."""
    samples = ofdm_modulate(tx_grid, cp_length)
    if tx_ids is not None or tx_effects != ():
        samples = apply_tx_effects(
            samples,
            first_sample=0,
            sample_rate_hz=channel.sample_rate_hz,
            tx_ids=tx_ids,
            tx_effects=tx_effects,
        )
    if isinstance(channel, ImpulseResponse):
        block, tail = convolve_block(samples, channel)
        active = np.any(channel.taps != 0, axis=2)
    else:
        block, state = channel.process(samples)
        tail = state.tail
        active = channel.active_lags
    stream = np.concatenate((block, tail), axis=-1)
    symbols, fft_size = np.shape(tx_grid)[-2:]
    cp = _prefix(cp_length, symbols, fft_size)
    # The dense stream has one shared storage origin. The physical capture
    # and receiver clock must depend only on this record, never its neighbours.
    lags = np.arange(active.shape[-1]) + channel.first_lag
    support = np.any(active, axis=1)
    low = np.where(support, lags, 0).min(axis=1, initial=0)
    high = np.where(support, lags, 0).max(axis=1, initial=0)
    bounds = np.stack((low, high + samples.shape[-1]), axis=1)
    if window_offset is None:
        w = int(low[0]) if np.all(low == low[0]) else low
    else:
        w = _integer(window_offset, "window_offset")
    if np.any(w + cp[0] < low) or np.any(w > high):
        raise ValueError("receive window outside individual record")
    received = ofdm_demodulate(
        stream,
        fft_size,
        cp,
        symbols=symbols,
        first_sample=channel.first_lag,
        window_offset=w,
        align_to_grid=align_to_grid,
    )
    earliest = np.where(active, lags, np.inf).min(axis=-1)
    latest = np.where(active, lags, -np.inf).max(axis=-1)
    window = np.asarray(w).reshape(-1, 1, 1)
    sufficient = (window <= earliest[..., None]) & (latest[..., None] <= window + cp)
    return TimeChannelResult(samples, stream, received, sufficient, channel.first_lag, w, bounds)

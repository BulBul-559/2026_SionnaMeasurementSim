"""CPU reference for explicit fixed-delay, constant per-path Doppler channels.

The coefficient at RX tick n is a(0) exp(+j 2π nu n/Fs). The supplied a(0)
already includes carrier phase. Nothing here infers motion from snapshots.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from sionna_measurement_sim.phy.iq_effects import _value
from sionna_measurement_sim.phy.time_channel import _integer, _kernel_plan


@dataclass(frozen=True)
class DopplerState:
    """Carry into the next call, or append tail once for the final zero extension."""

    tail: np.ndarray
    next_sample: int
    channel_sha256: str
    checksum: str


def _checksum(channel: str, tick: int, tail: np.ndarray) -> str:
    digest = hashlib.sha256(f"{channel}/{tick}".encode())
    digest.update(tail.tobytes())
    return digest.hexdigest()


def _kernel(delay, left, width, exact):
    if exact:
        return np.ones(1)
    offsets = np.arange(2 * width, dtype=np.float64) + (left - delay)
    taps = np.sinc(offsets) * (1 + np.cos(np.pi * offsets / width)) / 2
    return taps / taps.sum()


def _rotate(wave: np.ndarray, first: int, step: Fraction) -> None:
    # Anchor to fixed absolute windows, independent of caller block boundaries.
    # Large signed clocks can exceed float64's ability to distinguish adjacent
    # ticks. Reduce each anchor in exact integer turns before local arithmetic.
    radius = 128
    start = 0
    while start < len(wave):
        tick = first + start
        local = (tick + radius) % (2 * radius) - radius
        width = min(len(wave) - start, radius - local)
        anchor = ((tick - local) * step.numerator % step.denominator) / step.denominator
        turns = anchor + np.arange(local, local + width, dtype=np.float64) * float(step)
        wave[start : start + width] *= np.exp(2j * np.pi * np.remainder(turns, 1.0))
        start += width


class DopplerChannel:
    """Explicit [record,rx,tx,path] parameters with one signed baseband sample clock.

    Each path is filtered before applying its RX-time phase. Even paths sharing
    a delay can have different Dopplers. Storage scales with path filter support
    and block length separately, never their product.
    """

    def __init__(
        self,
        coefficients,
        delays_s,
        valid,
        doppler_hz,
        sample_rate_hz,
        *,
        half_width=16,
        max_taps=65536,
    ):
        a, tau, mask, nu = map(np.asarray, (coefficients, delays_s, valid, doppler_hz))
        if (
            a.ndim != 4
            or min(a.shape[:3]) == 0
            or not (a.shape == tau.shape == mask.shape == nu.shape)
            or a.dtype.kind not in "cifu"
            or tau.dtype.kind not in "ifu"
            or nu.dtype.kind not in "ifu"
            or mask.dtype.kind != "b"
        ):
            raise ValueError("require aligned [record,rx,tx,path] and boolean validity")
        rate = _value("sample_rate_hz", sample_rate_hz)
        width = _integer(half_width, "half_width")
        limit = _integer(max_taps, "max_taps")
        if rate <= 0 or width < 1 or limit < 1:
            raise ValueError("positive sample rate, half_width and max_taps required")
        active = np.nonzero(mask)
        gains = a[active].astype(np.complex128)
        times = tau[active].astype(np.float64)
        shifts = nu[active].astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            delays = times * rate
        if (
            (times < 0).any()
            or not np.isfinite(delays).all()
            or not np.isfinite(gains).all()
            or not np.isfinite(shifts).all()
        ):
            raise ValueError("invalid active Doppler path")
        _, exact, left, first, last = _kernel_plan(delays, width, limit)
        self._rate, self._first, self._last = rate, first, last
        self._axes = a.shape[:3]
        support = np.zeros((*self._axes[:2], last - first + 1), dtype=bool)
        self._paths = []
        for p, (record, rx, tx) in enumerate(zip(*active[:3], strict=True)):
            if gains[p] == 0:
                continue
            lag = int(left[p])
            taps = gains[p] * _kernel(delays[p], lag, width, exact[p])
            offset = lag - first
            support[record, rx, offset : offset + len(taps)] |= taps != 0
            step = Fraction(float(shifts[p])) / Fraction(rate)
            self._paths.append((record, rx, tx, lag, taps, step - round(step)))
        support.flags.writeable = False
        self._support = support
        identity = hashlib.sha256(repr(("doppler_rx_v1", a.shape, rate, width, limit)).encode())
        for field in (mask, gains, times, shifts):
            identity.update(field.tobytes())
        self._identity = identity.hexdigest()

    @property
    def first_lag(self) -> int:
        return self._first

    @property
    def last_lag(self) -> int:
        return self._last

    @property
    def sample_rate_hz(self) -> float:
        return self._rate

    @property
    def active_lags(self) -> np.ndarray:
        """[record,rx,lag] union before cancellations, starting at first_lag."""
        return self._support.view()

    def process(self, tx_samples, state=None, *, first_sample=0) -> tuple[np.ndarray, DopplerState]:
        """Output starts at TX first_sample + first_lag and has the input block length.

        The pending tail starts at next_sample + first_lag. All its contributions
        already have their correct future phases, so never rotate that tail again.
        State binds the physical parameters and clock, not an external stream ID.
        """
        first = _integer(first_sample, "first_sample")
        x = np.asarray(tx_samples)
        records, rx, tx = self._axes
        if (
            x.ndim != 3
            or x.shape[:2] != (records, tx)
            or not x.shape[-1]
            or x.dtype.kind not in "cfiu"
            or not np.isfinite(x).all()
        ):
            raise ValueError("expected finite nonempty TX [record,tx,sample]")
        x = x.astype(np.complex128, copy=False)
        count = x.shape[-1]
        tail_length = self.last_lag - self.first_lag
        if state is not None:
            if (
                not isinstance(state, DopplerState)
                or state.channel_sha256 != self._identity
                or type(state.next_sample) is not int
                or state.next_sample != first
                or not isinstance(state.tail, np.ndarray)
                or state.tail.shape != (records, rx, tail_length)
                or state.tail.dtype != np.complex128
                or not np.isfinite(state.tail).all()
                or state.checksum != _checksum(self._identity, first, state.tail)
            ):
                raise ValueError("incompatible Doppler state or noncontiguous sample clock")

        out = np.zeros((records, rx, count + tail_length), dtype=np.complex128)
        if state is not None:
            out[..., :tail_length] = state.tail
        for record, antenna, port, lag, taps, step in self._paths:
            wave = np.convolve(x[record, port], taps)
            if step != 0:
                # Signed absolute RX ticks include FIR precursors and the final flush.
                _rotate(wave, first + lag, step)
            offset = lag - self.first_lag
            out[record, antenna, offset : offset + len(wave)] += wave
        if not np.isfinite(out).all():
            raise ValueError("non-finite Doppler convolution output")
        tail = out[..., count:].copy()
        tail.flags.writeable = False
        end = first + count
        receipt = _checksum(self._identity, end, tail)
        return out[..., :count], DopplerState(tail, end, self._identity, receipt)

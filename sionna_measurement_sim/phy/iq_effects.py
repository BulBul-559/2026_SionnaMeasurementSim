"""Deterministic receive-side effects on contiguous complex baseband samples.

Samples have shape [record,rx,sample]. first_sample is the signed nominal
sample index of the first point, including any FIR precursor. Each call
returns a fresh complex128 stream. Operations neither add noise nor normalize
power. Apply them explicitly in receiver order after coherent user addition.
"""

from __future__ import annotations

import numpy as np

_REQUIRED = {
    "cfo": {"hz"},
    "clock": {"ppm"},
    "clock_sinc": set(),
    "iq_imbalance": {"gain_db", "phase_rad"},
    "clip": {"amplitude"},
}
_OPTIONAL = {
    "cfo": {"phase_rad"},
    "clock": {"delay_samples"},
    "clock_sinc": {"ppm", "delay_samples"},
}


def _value(name: str, value: float) -> float:
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in "fiu" or not np.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(scalar)


def _validate(kind: str, parameters: dict[str, float]) -> dict[str, float]:
    if kind not in _REQUIRED:
        raise ValueError(f"unknown IQ effect: {kind}")
    required = _REQUIRED[kind]
    optional = _OPTIONAL.get(kind, set())
    missing = required - parameters.keys()
    extra = parameters.keys() - required - optional
    if missing or extra:
        raise ValueError(f"{kind}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    result = {name: _value(name, parameters.get(name, 0)) for name in required | optional}
    if kind == "clock_sinc" and not np.isfinite(result["delay_samples"]):
        raise ValueError("clock_sinc delay_samples must be finite")
    if kind == "clock_sinc" and abs(result["ppm"]) > 1000:
        raise ValueError("clock_sinc ppm must be in [-1000, 1000]")
    return result


def _clock(x: np.ndarray, first_sample: int, ppm: float, delay_samples: float) -> np.ndarray:
    """Linear interpolation on a complete frame, with zero samples outside it.

    Receiver rate is Fs*(1+ppm*1e-6). Output nominal index n therefore samples
    source index n/(1+ppm*1e-6)-delay_samples. Positive ppm reads earlier for
    n>0. A positive delay moves a pulse later. Retain the same output length.
    Linear interpolation approximates band-limited resampling and attenuates
    high tones. It is not an anti-alias filter for large rate changes.
    """
    source = _clock_source(
        np.arange(x.shape[-1], dtype=np.float64), first_sample, ppm, delay_samples
    )
    return _clock_interpolate(x, source)


def _clock_source(local, first_sample: int, ppm: float, delay_samples: float):
    """Absolute receiver ticks mapped to fractional input offsets from a fixed origin."""
    ratio_error = ppm * 1e-6
    if ratio_error <= -1:
        raise ValueError("clock rate must stay positive")
    drift = -ratio_error / (1.0 + ratio_error)
    return local + (first_sample + local) * drift - delay_samples


def _clock_interpolate(x: np.ndarray, source: np.ndarray, offset: int = 0) -> np.ndarray:
    """Interpolate over the retained source interval [offset, offset + length)."""
    length = x.shape[-1]
    source = np.clip(source, offset - 1, offset + length)
    left = np.floor(source).astype(np.intp)
    fraction = source - left
    # -1 and length are both zero. Interpolate across each frame boundary too.
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1)))
    left += 1 - offset
    right = np.minimum(left + 1, length + 1)
    return (1.0 - fraction) * padded[..., left] + fraction * padded[..., right]


# clock_sinc v1. Freeze support and window with the effect version. Only
# one record/port of complex gathers is materialized per 256-output tile.
_SINC_WIDTH = 128
_SINC_BETA = 12.0
_SINC_TILE = 256


def _clock_sinc_interpolate(x: np.ndarray, source: np.ndarray, offset: int = 0) -> np.ndarray:
    """Kaiser-windowed cardinal interpolation over a zero-extended capture.

    Keep the DC normalization of the entire filter even at the record edges.
    Clipping the support there and renormalizing would extend a constant input.
    """
    out = np.zeros((*x.shape[:2], len(source)), dtype=np.complex128)
    width = _SINC_WIDTH
    taps = np.arange(1 - width, width + 1)
    length = x.shape[-1]
    if not length:
        return out
    for start in range(0, len(source), _SINC_TILE):
        end = start + _SINC_TILE
        # Discard far-away coordinates before conversion to machine integers.
        t = source[start:end]
        rows = np.flatnonzero((t > offset - width) & (t < offset + length - 1 + width))
        if not rows.size:
            continue
        left = np.floor(t[rows]).astype(np.intp)
        fraction = t[rows] - left
        left -= offset
        # Integer samples are exact, including zero extension.
        direct = (fraction == 0) & (left >= 0) & (left < length)
        out[..., start + rows[direct]] = x[..., left[direct]]
        frac = fraction != 0
        if not frac.any():
            continue
        distance = taps - fraction[frac, None]
        window = np.i0(_SINC_BETA * np.sqrt(np.maximum(0, 1 - (distance / width) ** 2)))
        weights = np.sinc(distance) * window
        weights /= weights.sum(axis=1, keepdims=True)
        indices = left[frac, None] + taps
        weights[(indices < 0) | (indices >= length)] = 0
        np.clip(indices, 0, length - 1, out=indices)
        target = start + rows[frac]
        for r, a in np.ndindex(x.shape[:2]):
            out[r, a, target] = np.einsum("ij,ij->i", x[r, a, indices], weights)
    return out


def _cfo_phase(indices, sample_rate_hz: float, hz: float, phase_rad: float):
    turns = np.remainder(indices * (hz / sample_rate_hz), 1.0)
    return 2 * np.pi * turns + phase_rad


def apply_iq_effect(
    samples: np.ndarray,
    *,
    first_sample: int,
    sample_rate_hz: float,
    kind: str,
    **parameters: float,
) -> np.ndarray:
    """Apply one effect with explicit reference and no hidden state.

    cfo(hz, phase_rad=0): exp(+j(2*pi*hz*n/Fs+phase_rad)) on the signed clock.
    clock(ppm, delay_samples=0): linear interpolation. See _clock for the time map.
    clock_sinc(ppm=0, delay_samples=0): same time map, Kaiser-sinc interpolation.
    Use IQStream for continuous resampling across block boundaries.
    iq_imbalance(gain_db, phase_rad): I has unity gain. The Q basis has gain
    10**(gain_db/20) and angle pi/2+phase_rad from the positive real axis.
    clip(amplitude): hard radial clipping that preserves phase.
    """
    if isinstance(first_sample, bool) or not isinstance(first_sample, (int, np.integer)):
        raise ValueError("first_sample must be an integer")
    rate = _value("sample_rate_hz", sample_rate_hz)
    if rate <= 0:
        raise ValueError("sample_rate_hz must be positive")
    x = np.asarray(samples, dtype=np.complex128)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty IQ [record,rx,sample]")
    p = _validate(kind, parameters)
    if kind == "cfo":
        n = int(first_sample) + np.arange(x.shape[-1], dtype=np.float64)
        return x * np.exp(1j * _cfo_phase(n, rate, **p))
    if kind == "clock_sinc":
        indices = np.arange(x.shape[-1], dtype=np.float64)
        source = _clock_source(indices, int(first_sample), **p)
        return _clock_sinc_interpolate(x, source)
    if kind == "clock":
        return _clock(x, int(first_sample), p["ppm"], p["delay_samples"])
    if kind == "iq_imbalance":
        gain = 10.0 ** (p["gain_db"] / 20.0)
        return x.real + 1j * gain * np.exp(1j * p["phase_rad"]) * x.imag
    amplitude = p["amplitude"]
    if amplitude <= 0:
        raise ValueError("clip amplitude must be positive")
    return x * (amplitude / np.maximum(np.abs(x), amplitude))


class IQEffectStream:
    """Contiguous-block state for CFO, IQ imbalance and clipping.

    Construct one per recording. Failed blocks do not advance the clock.
    Clock resampling needs source samples across block boundaries and only
    accepts complete records via apply_iq_effect.
    """

    def __init__(self, *, first_sample: int, sample_rate_hz: float, kind: str, **parameters: float):
        if kind in ("clock", "clock_sinc"):
            raise ValueError("clock resampling requires a complete frame")
        self.kind = kind
        self.parameters = _validate(kind, parameters)
        self.next_sample = first_sample
        self.sample_rate_hz = sample_rate_hz
        self._axes: tuple[int, ...] | None = None

    def apply(self, block: np.ndarray) -> np.ndarray:
        if self._axes is not None and np.shape(block)[:2] != self._axes:
            raise ValueError("record or receive antenna axes changed between blocks")
        out = apply_iq_effect(
            block,
            first_sample=self.next_sample,
            sample_rate_hz=self.sample_rate_hz,
            kind=self.kind,
            **self.parameters,
        )
        self._axes = out.shape[:2]
        self.next_sample = int(self.next_sample) + out.shape[-1]
        return out

"""Opt-in CPU comparison for uniform grids on verified compact CIR selections."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sionna_measurement_sim.domain.channel_ops import sample_cir
from sionna_measurement_sim.io.compact_cir import CIRRows

_TONES = 256
_PATHS = 512


def _grid(rows, frequencies_hz):
    f = np.asarray(frequencies_hz)
    fc, bw = float(rows.carrier_hz), float(rows.bandwidth_hz)
    if (
        f.dtype.kind not in "fiu"
        or f.ndim != 1
        or not f.size
        or not 0 < fc < np.inf
        or not 0 < bw < np.inf
    ):
        raise ValueError("expected real, positive carrier, bandwidth and frequency vector")
    f = f.astype(np.float64, copy=False)
    delta = f - fc
    if not (np.isfinite(f).all() and (f > 0).all() and (abs(delta) <= bw / 2 + 1e-5).all()):
        raise ValueError("invalid or out-of-band frequencies")
    step = delta[1] - delta[0] if len(f) > 1 else 0.0
    # Do not fit a line through missing or rounded bins, even at GHz carriers.
    if len(f) > 1 and (
        not step or not (np.diff(f) == step).all() or not (np.diff(delta) == step).all()
    ):
        raise ValueError("an exactly uniform, strictly monotone grid is required")
    return delta, step


def _blocks(offsets):
    """Keep each antenna pair together, also when equivalent requests are shuffled."""
    counts = np.diff(offsets)
    active = np.flatnonzero(counts)
    ends = offsets[active + 1]
    i = 0
    while i < len(active):
        start = offsets[active[i]]
        j = max(i + 1, int(np.searchsorted(ends, start + _PATHS, side="right")))
        yield active[i:j], start, ends[j - 1]
        i = j


def _series(a, tau, delta, step, local, scratch):
    gains = a.astype(np.complex128, copy=False)
    omega = (-2j * np.pi) * tau.astype(np.float64, copy=False)
    ratio = np.exp(omega * step)
    for k in range(0, len(delta), _TONES):
        tile = scratch[: len(gains), : len(delta) - k]
        tile[:, 0] = gains * np.exp(omega * delta[k])
        tile[:, 1:] = ratio[:, None]
        np.multiply.accumulate(tile, axis=1, out=tile)
        yield slice(k, k + _TONES), np.add.reduceat(tile, local, axis=0)


def uniform_cfr(rows: CIRRows, frequencies_hz: Sequence[float]) -> np.ndarray:
    """Return complex64 [row, tone] without materializing the padded path dimension.

    Absolute frequencies may run in either direction. The baseband gains already
    include carrier phase. Re-anchor each phasor every 256 tones and bound the
    complex128 recurrence matrix to 512 x 256 (2 MiB). For ill-conditioned rows
    use the reference's tiled direct summation, preserving its path order.
    """
    delta, step = _grid(rows, frequencies_hz)
    offsets = np.asarray(rows.offsets)
    a, tau = np.asarray(rows.coefficients), np.asarray(rows.delays_s)
    if (
        offsets.shape != (len(rows.row_ids) + 1,)
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or offsets[-1] != a.size
        or np.any(offsets[1:] < offsets[:-1])
        or a.ndim != 1
        or a.dtype.kind != "c"
        or tau.dtype.kind != "f"
        or tau.shape != a.shape
        or rows.path_index.shape != a.shape
        or not np.isfinite(a).all()
        or not np.isfinite(tau).all()
        or (tau < 0).any()
    ):
        raise ValueError("invalid compact CIR offsets or active paths")
    offsets = offsets.astype(np.int64, copy=False)
    out = np.zeros((len(rows.row_ids), len(delta)), dtype=np.complex64)
    if not len(a):
        return out
    scratch = np.empty((min(len(a), _PATHS), min(len(delta), _TONES)), np.complex128)
    with np.errstate(invalid="raise", over="raise"):
        max_rate = 2 * np.pi * max(abs(delta[0]), abs(delta[-1]))
        for ids, start, end in _blocks(offsets):
            local = offsets[ids] - start
            # Conservative relative roundoff screen. Deep cancellation can magnify
            # phase and accumulation errors. Make the decision per requested row.
            peak_phase = max_rate * np.maximum.reduceat(tau[start:end].astype(np.float64), local)
            scale = np.add.reduceat(abs(a[start:end].astype(np.complex128, copy=False)), local)
            width = offsets[ids + 1] - offsets[ids]
            threshold = scale * (16 * np.finfo(float).eps * (_TONES + width + peak_phase) / 1e-6)
            risky = peak_phase > 1e6
            if end - start > _PATHS:
                # Only a single long row can cross a path tile boundary.
                total = np.zeros(len(delta), np.complex128)
                for p in range(start, end, _PATHS):
                    sl = slice(p, min(end, p + _PATHS))
                    for band, values in _series(a[sl], tau[sl], delta, step, local, scratch):
                        total[band] += values[0]
                risky |= np.min(abs(total)) < threshold
                out[ids[0]] = total
            else:
                for band, values in _series(
                    a[start:end], tau[start:end], delta, step, local, scratch
                ):
                    risky |= np.min(abs(values), axis=1) < threshold
                    out[ids, band] = values
            for i in ids[risky]:
                sl = slice(offsets[i], offsets[i + 1])
                out[i] = sample_cir(a[sl], tau[sl], np.ones(len(a[sl]), bool), delta)
    if not np.isfinite(out).all():
        raise ValueError("non-finite recurrence output")
    return out

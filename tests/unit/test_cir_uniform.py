"""Analytic compact path rows only, without RT, physical datasets or CUDA."""

from dataclasses import replace

import numpy as np
import pytest

from sionna_measurement_sim.benchmark import cir_uniform as candidate
from sionna_measurement_sim.io.compact_cir import CIRRows

FC = 3_500_000_000
BW = 23_040_000


def _rows(*pairs):
    counts = np.array([len(a) for a, tau in pairs], dtype=np.int64)
    return CIRRows(
        row_ids=np.arange(len(pairs)),
        offsets=np.r_[0, counts.cumsum()],
        path_index=np.array([i for n in counts for i in range(n)], dtype=np.int64),
        coefficients=np.array([x for a, _ in pairs for x in a], dtype=np.complex128),
        delays_s=np.array([t for _, tau in pairs for t in tau], dtype=np.float64),
        reason=np.where(counts, "active", "no_geometric_path"),
        path_width=int(counts.max(initial=0)),
        carrier_hz=FC,
        bandwidth_hz=BW,
    )


@pytest.mark.parametrize("count", [1, 2, 255, 256, 257, 513, 768])
@pytest.mark.parametrize("reverse", [False, True])
def test_carrier_phase_and_reset_boundaries(monkeypatch, count, reverse):
    gains = np.array([0.25 + 1j, -0.5j])
    delays = np.array([7.3e-8, 3.16e-7])
    rows = _rows(([], []), (gains, delays), ([0j], [1.23e-8]))
    freqs = FC - 11_505_000 + 30_000 * np.arange(count)
    if reverse:
        freqs = freqs[::-1]
    reference = rows.cfr(freqs)
    monkeypatch.setattr(candidate, "sample_cir", lambda *args: pytest.fail("unexpected fallback"))
    actual = candidate.uniform_cfr(rows, freqs)
    analytic = sum(
        a * np.exp(-2j * np.pi * (freqs - FC) * tau) for a, tau in zip(gains, delays, strict=True)
    )
    assert actual.shape == (3, count) and actual.dtype == np.complex64
    assert not actual[[0, 2]].any()
    np.testing.assert_allclose(actual[1], analytic, rtol=2e-7, atol=1e-8)
    np.testing.assert_allclose(actual, reference, rtol=2e-7, atol=1e-8)


def test_long_row_multiple_tiles_and_shuffled_duplicates(monkeypatch):
    rng = np.random.default_rng(481)

    def paths(n):
        return rng.normal(size=n) + 1j * rng.normal(size=n), rng.uniform(0, 1e-6, n)

    first, second, long = paths(235), paths(300), paths(1033)
    rows = _rows(first, ([], []), second, long, first)
    rows = replace(rows, row_ids=np.array([8, 2, 10, 50, 8]), path_width=1_000_000)
    f = FC + np.arange(529) * 15000
    reference = rows.cfr(f)
    original = candidate._series
    shapes = []

    def bounded(a, tau, delta, step, local, scratch):
        shapes.append(len(a))
        assert scratch.nbytes <= 2 * 1024**2
        yield from original(a, tau, delta, step, local, scratch)

    monkeypatch.setattr(candidate, "_series", bounded)
    actual = candidate.uniform_cfr(rows, f)
    assert max(shapes) <= 512 and sum(shapes) == len(rows.coefficients)
    np.testing.assert_allclose(actual, reference, rtol=2e-7, atol=1e-8)
    np.testing.assert_array_equal(actual[0], actual[-1])
    np.testing.assert_array_equal(actual[[3, 0]], candidate.uniform_cfr(_rows(long, first), f))


def test_empty_row_selection_and_band_edges():
    for rows in (_rows(), _rows(([], []), ([], []))):
        f = [FC - BW / 2, FC, FC + BW / 2]
        np.testing.assert_array_equal(candidate.uniform_cfr(rows, f), rows.cfr(f))


def test_weak_cancellation_and_large_phase_fall_back_per_row(monkeypatch):
    rows = _rows(([1e-20j], [1e-7]), ([1, -1 + 1e-14], [1e-8, 1e-8]), ([1j], [1.0]))
    f = FC - 4_000_000 + np.arange(311) * 10000
    reference = rows.cfr(f)
    original = candidate.sample_cir
    calls = []

    def log_direct(a, *args):
        calls.append(a.copy())
        return original(a, *args)

    monkeypatch.setattr(candidate, "sample_cir", log_direct)
    actual = candidate.uniform_cfr(rows, f)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0], rows.coefficients[1:3])
    np.testing.assert_array_equal(calls[1], rows.coefficients[3:])
    np.testing.assert_array_equal(actual[1:], reference[1:])
    np.testing.assert_allclose(actual[0], reference[0], rtol=2e-7, atol=0)


@pytest.mark.parametrize(
    "freq",
    [
        [],
        [[FC]],
        [0],
        [np.nan],
        [np.inf],
        [FC + 1j],
        [FC + BW / 2 + 1],
        [FC - BW / 2 - 1],
        [FC, FC],
        [FC - 1, FC, FC + 2],
        [FC + 1, FC - 1, FC],
    ],
)
def test_invalid_grid_rejected_even_without_paths(freq):
    with pytest.raises(ValueError):
        candidate.uniform_cfr(_rows(), freq)


@pytest.mark.parametrize(
    "bad",
    [
        dict(offsets=np.array([0, 0])),
        dict(delays_s=np.array([-1e-9])),
        dict(delays_s=np.array([np.nan])),
        dict(coefficients=np.array([complex(1, np.inf)])),
        dict(carrier_hz=np.nan),
        dict(bandwidth_hz=-1.0),
    ],
)
def test_missing_invalid_or_nonfinite_paths(bad):
    with pytest.raises(ValueError):
        candidate.uniform_cfr(replace(_rows(([1j], [0.0])), **bad), [FC])

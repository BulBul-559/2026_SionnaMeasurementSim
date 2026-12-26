"""Clean waveform synthesis checks using analytic responses on NR and sparse bins."""

import numpy as np
import pytest

from sionna_measurement_sim.phy.iq_grid import synthesize_iq


def _unit_path(delay_samples, rate):
    b = np.ones((1, 1, 1, 1), complex)
    return b, np.full(b.shape, delay_samples / rate), np.ones(b.shape, bool)


def test_sparse_242_bins_use_full_fft_and_preserve_requested_order():
    n, df = 256, 78_125
    bins = np.r_[np.arange(-122, -1), np.arange(2, 123)][::-1]
    r = np.random.default_rng(17)
    grid = r.normal(size=(2, 2, 3, 242)) + 1j * r.normal(size=(2, 2, 3, 242))
    original = grid.copy()
    b = r.normal(size=(2, 3, 2, 2)) + 1j * r.normal(size=(2, 3, 2, 2))
    delay = np.broadcast_to([0, 3], b.shape) / (n * df)
    valid = np.ones(b.shape, bool)
    valid[1, 1, 0, 1] = False
    rx, meta = synthesize_iq(
        grid,
        b,
        delay,
        valid,
        fft_size=n,
        bin_indices=bins,
        spacing_hz=df,
        cp_length=[4, 5, 6],
        half_width=16,
    )
    h = np.sum(
        np.where(valid, b, 0)[..., None] * np.exp(-2j * np.pi * delay[..., None] * df * bins),
        axis=-2,
    )
    expected = np.einsum("brtk,btsk->brsk", h, grid)
    np.testing.assert_allclose(rx, expected, atol=1e-13)
    np.testing.assert_array_equal(grid, original)
    assert meta["rx_samples"].shape == (2, 3, 3 * n + 15 + 3)
    assert meta["rx_samples"].dtype == rx.dtype == np.complex128
    assert meta["cp_sufficient"].shape == (2, 3, 3)
    assert meta["cp_sufficient"].all()
    np.testing.assert_array_equal(meta["cp_length"], [4, 5, 6])
    assert meta["sample_rate_hz"] == 20e6
    assert meta["first_sample"] == meta["window_offset"] == 0
    # Check silent DC, adjacent DC guards and unoccupied edge bins in the actual IQ.
    useful = meta["rx_samples"][..., 4 : 4 + n]
    spectrum = np.fft.fft(useful, norm="ortho")
    vacant = np.setdiff1d(np.arange(n), bins % n)
    np.testing.assert_allclose(spectrum[..., vacant], 0, atol=1e-13)


def test_nr_bins_with_wide_guards_match_in_band_fractional_response():
    n, df, d = 256, 30_000, 2.375
    bins = np.arange(-24, 24)
    tx = np.ones((1, 1, 2, len(bins)), complex)
    rx, meta = synthesize_iq(
        tx,
        *_unit_path(d, n * df),
        fft_size=n,
        bin_indices=bins,
        spacing_hz=df,
        cp_length=32,
        half_width=16,
    )
    expected = tx * np.exp(-2j * np.pi * bins * d / n)
    np.testing.assert_allclose(rx, expected, atol=1e-4, rtol=0)
    assert meta["first_sample"] == meta["window_offset"] == -13
    assert meta["rx_samples"].shape[-1] == 2 * (256 + 32) + 31
    assert meta["cp_length"].dtype == np.int64
    np.testing.assert_array_equal(meta["cp_length"], [32, 32])
    assert meta["cp_sufficient"].all()


def test_short_cp_causes_leakage_on_selected_bins_in_next_silent_symbol():
    n, df = 16, 30_000
    bins = np.array([-3, 2])
    tx = np.zeros((1, 1, 2, 2), dtype=complex)
    tx[..., 0, :] = 1
    options = dict(fft_size=n, bin_indices=bins, spacing_hz=df, cp_length=[2, 1], half_width=8)
    path = _unit_path(2, n * df)
    rx, meta = synthesize_iq(tx, *path, **options)
    np.testing.assert_array_equal(meta["cp_sufficient"], [[[True, False]]])
    leaked = np.exp(-2j * np.pi * bins / n).sum() / n
    assert abs(leaked) > 0.05
    np.testing.assert_allclose(rx[0, 0, 1], leaked, atol=1e-14)
    aligned, shifted = synthesize_iq(tx, *path, window_offset=2, **options)
    assert shifted["window_offset"] == 2 and shifted["cp_sufficient"].all()
    np.testing.assert_allclose(aligned, tx * np.exp(-2j * np.pi * bins * 2 / n), atol=1e-14)
    np.testing.assert_array_equal(shifted["rx_samples"], meta["rx_samples"])


def test_odd_fft_signed_boundaries_and_unitary_amplitude():
    tx = np.array([[[[1, 1j]]]])
    rx, meta = synthesize_iq(
        tx,
        *_unit_path(0, 7),
        fft_size=7,
        bin_indices=[-3, 3],
        spacing_hz=1,
        cp_length=0,
        half_width=5,
    )
    np.testing.assert_allclose(rx, tx, atol=1e-14)
    x = meta["rx_samples"].ravel()
    np.testing.assert_allclose(x[0], (1 + 1j) / np.sqrt(7), atol=1e-14)
    np.testing.assert_allclose(np.vdot(x, x), np.vdot(tx, tx), atol=1e-14)


@pytest.mark.parametrize(
    "override",
    [
        {"bin_indices": [1]},
        {"bin_indices": [1, 1]},
        {"bin_indices": [0.0, 1.0]},
        {"bin_indices": [-5, 0]},
        {"bin_indices": [0, 4]},
        {"bin_indices": np.array([0, 1], dtype=np.uint32)},
        {"fft_size": 8.5},
        {"spacing_hz": 0},
        {"spacing_hz": np.inf},
        {"cp_length": 9},
    ],
)
def test_reject_ambiguous_grids(override):
    opts = dict(fft_size=8, bin_indices=[0, 1], spacing_hz=1, cp_length=0, half_width=5)
    with pytest.raises(ValueError):
        synthesize_iq(np.ones((1, 1, 1, 2)), *_unit_path(0, 8), **(opts | override))


def test_reject_unmatched_transmitters():
    with pytest.raises(ValueError, match="transmit antenna"):
        synthesize_iq(
            np.ones((1, 2, 1, 2)),
            *_unit_path(0, 8),
            fft_size=8,
            bin_indices=[0, 1],
            spacing_hz=1,
            cp_length=0,
            half_width=8,
        )

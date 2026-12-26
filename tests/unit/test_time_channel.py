"""Independent time, energy and frequency checks for the NumPy waveform path."""

import numpy as np
import pytest

from sionna_measurement_sim.phy.time_channel import (
    ImpulseResponse,
    apply_time_channel,
    cir_to_impulse_response,
    convolve_block,
    ofdm_demodulate,
    ofdm_modulate,
)


def _complex(*shape):
    rng = np.random.default_rng(38)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


@pytest.mark.parametrize("n", [7, 8])
def test_dc_tone_impulse_and_variable_prefix_energy(n):
    grid = np.zeros((1, 1, 3, n), complex)
    grid[0, 0, 0, n // 2] = 1
    grid[0, 0, 1, n // 2 + 1] = 1
    grid[0, 0, 2, :] = 1
    cp = [0, 2, n]
    samples = ofdm_modulate(grid, cp)
    x = samples[0, 0]
    assert len(x) == 4 * n + 2
    np.testing.assert_allclose(x[:n], 1 / np.sqrt(n), atol=1e-14)
    tone = np.exp(2j * np.pi * np.arange(-2, n) / n) / np.sqrt(n)
    np.testing.assert_allclose(x[n : 2 * n + 2], tone, atol=1e-14)
    impulse = np.zeros(n)
    impulse[0] = np.sqrt(n)
    np.testing.assert_allclose(x[-2 * n :], np.tile(impulse, 2), atol=1e-14)
    np.testing.assert_allclose(np.vdot(x, x), np.vdot(grid, grid) + 2 / n + n)
    recovered = ofdm_demodulate(samples, n, cp, symbols=3)
    np.testing.assert_allclose(recovered, grid, atol=1e-14)


def test_integer_mimo_matches_exact_physical_grid_and_ignores_padding():
    n, rate = 32, 32e6
    grid = _complex(2, 2, 3, n)
    b = _complex(2, 3, 2, 4)
    delays = np.broadcast_to([0, 2, 2, 4], b.shape).copy() / rate
    valid = np.ones(b.shape, bool)
    valid[0, 0, 1, -1] = False
    valid[1, 2] = False
    b[~valid] = np.nan
    delays[~valid] = -1
    h = cir_to_impulse_response(b, delays, valid, rate)
    assert h.first_lag == 0 and h.taps.shape[-1] == 5
    out = apply_time_channel(grid, h, [4, 6, 5])
    freq = (np.arange(n) - n // 2) * rate / n
    phase = np.exp(-2j * np.pi * freq * delays[..., None])
    exact = np.sum(np.where(valid, b, 0)[..., None] * phase, axis=-2)
    target = np.einsum("brtf,btsf->brsf", exact, grid)
    assert out.cp_sufficient.shape == (2, 3, 3) and out.cp_sufficient.all()
    np.testing.assert_allclose(out.rx_grid, target, atol=1e-13)
    np.testing.assert_array_equal(out.rx_grid[1, 2], 0)


def test_short_cp_leaks_last_sample_of_previous_symbol_and_window_can_realign():
    n = 8
    grid = np.zeros((1, 1, 2, n), complex)
    # Unit impulse at the end of the first useful part. The next symbol is silent.
    k = np.arange(n) - n // 2
    grid[0, 0, 0] = np.exp(2j * np.pi * k / n) / np.sqrt(n)
    h = ImpulseResponse(np.array([[[[0, 0, 1]]]]), 8e6)
    short = apply_time_channel(grid, h, 1)
    assert not short.cp_sufficient.any()
    np.testing.assert_allclose(short.rx_grid[0, 0, 1], 1 / np.sqrt(n), atol=1e-14)
    np.testing.assert_allclose(short.rx_samples[..., 2:], short.tx_samples, atol=1e-14)
    exact = grid * np.exp(-2j * np.pi * k * 2 / n)
    enough = apply_time_channel(grid, h, 2)
    assert enough.cp_sufficient.all()
    np.testing.assert_allclose(enough.rx_grid, exact, atol=1e-14)
    shifted = apply_time_channel(grid, h, 1, window_offset=2)
    assert shifted.cp_sufficient.all()
    np.testing.assert_allclose(shifted.rx_grid, exact, atol=1e-14)
    raw = apply_time_channel(grid, h, 1, window_offset=2, align_to_grid=False)
    np.testing.assert_allclose(raw.rx_grid, grid, atol=1e-14)


def test_fractional_delay_signed_support_exact_fir_and_in_band_error():
    n, d, rate = 128, 2.375, 128e6
    b = np.array([[[[0.5 - 0.25j]]]])
    h = cir_to_impulse_response(
        b, np.full(b.shape, d / rate), np.ones(b.shape, bool), rate, half_width=16
    )
    assert h.first_lag == -13
    assert h.taps.shape == (1, 1, 1, 32)
    np.testing.assert_allclose(h.taps.sum(), b.item(), atol=1e-14)
    grid = _complex(1, 1, 3, n)
    out = apply_time_channel(grid, h, 31)
    assert out.cp_sufficient.all() and out.first_sample == out.window_offset == -13
    k = np.arange(n) - n // 2
    lags = np.arange(-13, 19)
    discrete = np.exp(-2j * np.pi * np.outer(k, lags) / n) @ h.taps.ravel()
    np.testing.assert_allclose(out.rx_grid, discrete * grid, atol=1e-13)
    physical = b.item() * np.exp(-2j * np.pi * k * d / n)
    relative = abs(discrete - physical) / abs(b.item())
    assert np.max(relative[abs(k) <= n / 4]) < 5e-4
    assert relative[0] > 0.9  # Nyquist edge is deliberately outside the error bound.
    assert not apply_time_channel(grid, h, 30).cp_sufficient.any()
    assert not apply_time_channel(grid, h, 31, window_offset=0).cp_sufficient.any()


def test_sub_tap_length_chunks_keep_overlap_and_flush_once():
    x = _complex(2, 2, 25)
    taps = _complex(2, 3, 2, 7)
    h = ImpulseResponse(taps, 1e6, first_lag=-2)
    expected = np.zeros((2, 3, 31), complex)
    for k in range(7):
        expected[..., k : k + 25] += np.einsum("brt,bts->brs", taps[..., k], x)
    chunks = []
    state = None
    for segment in np.split(x, [1, 2, 5, 15, 24], axis=-1):
        block, state = convolve_block(segment, h, state)
        assert block.shape[-1] == segment.shape[-1]
        chunks.append(block)
    np.testing.assert_allclose(np.concatenate([*chunks, state], -1), expected, atol=1e-13)


def test_two_ports_coherently_cancel_and_pathless_link_remains_zero():
    x = _complex(1, 2, 2, 8)
    x[:, 1] = -x[:, 0]
    h = ImpulseResponse(np.ones((1, 1, 2, 1)), 1e6)
    out = apply_time_channel(x, h, 0)
    np.testing.assert_allclose(out.rx_samples, 0, atol=1e-15)
    _, state = convolve_block(out.tx_samples, h)
    assert state.shape[-1] == 0
    empty = np.empty((1, 1, 2, 0))
    silent = cir_to_impulse_response(empty, empty, empty.astype(bool), 1e6)
    np.testing.assert_array_equal(apply_time_channel(x, silent, 1).rx_grid, 0)


@pytest.mark.parametrize("invalid", [9, -1, 0.5, True, [1], [1, 9]])
def test_reject_invalid_prefix(invalid):
    with pytest.raises(ValueError, match="CP"):
        ofdm_modulate(_complex(1, 1, 2, 8), invalid)


def test_reject_wrong_axes_missing_window_and_silent_truncation():
    x = _complex(1, 1, 2, 8)
    h = ImpulseResponse(np.ones((1, 1, 1, 2)), 8e6)
    with pytest.raises(ValueError, match="window"):
        apply_time_channel(x, h, 2, window_offset=2)
    with pytest.raises(ValueError, match="axes"):
        convolve_block(_complex(2, 1, 4), h)
    with pytest.raises(ValueError, match="state"):
        convolve_block(_complex(1, 1, 4), h, np.ones((1, 1, 2)))
    a = np.ones((1, 1, 1, 1))
    with pytest.raises(ValueError, match="max_taps"):
        cir_to_impulse_response(a, a * 0.5, a.astype(bool), 1, max_taps=8)
    with pytest.raises(ValueError, match="active"):
        cir_to_impulse_response(a, -a, a.astype(bool), 1)
    with pytest.raises(ValueError, match="boolean"):
        cir_to_impulse_response(a, a, a, 1)

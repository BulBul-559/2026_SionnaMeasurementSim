"""Independent analytic references for signed, sample-varying MIMO convolution."""

from dataclasses import replace

import numpy as np
import pytest

from sionna_measurement_sim.phy.doppler_channel import DopplerChannel
from sionna_measurement_sim.phy.time_channel import cir_to_impulse_response, convolve_block


def _one(*, hz=3, delay=0, rate=32, gain=1, **opts):
    shape = (1, 1, 1, 1)
    return DopplerChannel(
        np.full(shape, gain),
        np.full(shape, delay / rate),
        np.ones(shape, bool),
        np.full(shape, hz),
        rate,
        **opts,
    )


def _run(channel, x, first=0):
    block, state = channel.process(x, first_sample=first)
    assert state.next_sample == first + x.shape[-1]
    assert block.shape[-1] == x.shape[-1]
    assert state.tail.shape[-1] == channel.last_lag - channel.first_lag
    return np.concatenate([block, state.tail], axis=-1)


@pytest.mark.parametrize("hz", [-3, 0, 5])
def test_dc_single_tone_and_delayed_impulse_use_rx_tick(hz):
    channel = _one(hz=hz, delay=3, gain=2j)
    assert (channel.first_lag, channel.last_lag, channel.sample_rate_hz) == (0, 3, 32)
    ticks = np.arange(-6, 7)
    for x in (np.ones(10), np.eye(10)[4]):
        expected = np.r_[np.zeros(3), x] * 2j * np.exp(2j * np.pi * hz * ticks / 32)
        got = _run(channel, x[None, None], -6)
        np.testing.assert_allclose(got[0, 0], expected, atol=2e-14, rtol=0)


@pytest.mark.parametrize("shift", [-3, 0, 4, 1.5])
def test_ofdm_bin_shift_or_analytic_leakage(shift):
    n, tone = 32, 7
    channel = _one(hz=shift, rate=n)
    x = np.exp(2j * np.pi * tone * np.arange(n) / n)
    actual = np.fft.fft(_run(channel, x[None, None])[0, 0]) / n
    if shift == int(shift):
        expected = np.eye(n)[tone + int(shift)]
    else:
        # Finite geometric sum. Fractional Doppler spreads a single input bin.
        q = np.exp(2j * np.pi * (tone + shift - np.arange(n)) / n)
        expected = (1 - q**n) / (n * (1 - q))
        assert (abs(actual) > 0.01).sum() > 2
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(np.sum(abs(actual) ** 2), 1, atol=2e-14, rtol=0)


def test_equal_delay_opposite_gains_and_different_dopplers_do_not_cancel_forever():
    a = np.array([[[[1, -1]]]])
    channel = DopplerChannel(a, np.zeros_like(a), a != 0, a * 2, 16)
    actual = _run(channel, np.ones((1, 1, 8)))[0, 0]
    assert actual[0] == 0 and abs(actual[2]) > 1.99
    np.testing.assert_allclose(actual, 2j * np.sin(np.pi * np.arange(8) / 4), atol=1e-14)
    assert channel.active_lags[0, 0, 0]
    with pytest.raises(ValueError):
        channel.active_lags[0, 0, 0] = False


def test_fractional_signed_lag_mimo_short_blocks_and_tail():
    a = np.array([[[[1j], [2]], [[0], [0.25j]]]])
    valid = a != 0
    d = np.array([[[[0.5], [2]], [[np.nan], [0]]]])
    nu = np.array([[[[3], [-2]], [[np.nan], [-1]]]])
    channel = DopplerChannel(a, d / 32, valid, nu, 32, half_width=2)
    assert (channel.first_lag, channel.last_lag) == (-1, 2)
    np.testing.assert_array_equal(
        channel.active_lags, [[[True, True, True, True], [False, True, False, False]]]
    )
    # Half-sample symmetric Hann-sinc at lags -1, 0, 1, 2. The common 1/pi cancels.
    c = np.sqrt(0.5)
    w = np.array([-(1 - c) / 3, 1 + c, 1 + c, -(1 - c) / 3])
    w /= w.sum()
    x = np.arange(18).reshape(1, 2, 9) / 9 + 0.1j
    rx = np.arange(-6, 6)
    first = 1j * np.convolve(x[0, 0], w) * np.exp(2j * np.pi * 3 * rx / 32)
    other = 2 * np.pad(x[0, 1], (3, 0)) * np.exp(-2j * np.pi * 2 * rx / 32)
    last = 0.25j * np.pad(x[0, 1], (1, 2)) * np.exp(-2j * np.pi * rx / 32)
    expected = np.array([[first + other, last]])
    whole = _run(channel, x, -5)
    np.testing.assert_allclose(whole, expected, atol=2e-14, rtol=0)
    parts, state = [], None
    for lo, hi in [(0, 1), (1, 3), (3, 8), (8, 9)]:
        block, state = channel.process(x[..., lo:hi], state, first_sample=-5 + lo)
        assert state.next_sample == -5 + hi
        parts.append(block)
    assert np.any(state.tail)
    joined = np.concatenate([*parts, state.tail], axis=-1)
    np.testing.assert_allclose(joined, expected, atol=2e-14, rtol=0)


def test_zero_doppler_matches_static_reference_with_silent_records():
    rng = np.random.default_rng(217)
    shape = (2, 3, 2, 4)
    a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    d = rng.uniform(0, 5, size=shape) / 32
    active = rng.random(shape) > 0.25
    active[1] = False
    a[1], d[1] = np.nan, np.nan
    x = rng.normal(size=(2, 2, 13)) + 1j * rng.normal(size=(2, 2, 13))
    h = cir_to_impulse_response(a, d, active, 32, half_width=4)
    channel = DopplerChannel(a, d, active, np.zeros_like(d), 32, half_width=4)
    assert channel.first_lag == h.first_lag
    assert not channel.active_lags[1].any()
    expected = np.concatenate(convolve_block(x, h), axis=-1)
    a[:] = d[:] = 0
    active[:] = False
    got = _run(channel, x, first=-82)
    np.testing.assert_allclose(got, expected, atol=3e-14, rtol=0)
    assert not got[1].any()


def test_empty_path_axis_keeps_zero_lag_and_zero_width_tail():
    data = np.zeros((1, 2, 1, 0))
    channel = DopplerChannel(data, data, data.astype(bool), data, 32)
    assert channel.first_lag == channel.last_lag == 0
    assert not channel.active_lags.any()
    np.testing.assert_array_equal(_run(channel, np.ones((1, 1, 2))), np.zeros((1, 2, 2)))


def test_state_binds_input_position_coefficients_delays_doppler_and_support():
    channel = _one(delay=2)
    x = np.ones((1, 1, 1))
    _, state = channel.process(x, first_sample=-2)
    assert state.next_sample == -1
    assert not state.tail.flags.writeable
    for other in (
        _one(delay=2, hz=4),
        _one(delay=2, gain=2),
        _one(delay=2, rate=20),
        _one(delay=1),
        _one(delay=2, half_width=4),
    ):
        with pytest.raises(ValueError, match="state"):
            other.process(x, state, first_sample=-1)
    for bad, tick in (
        (state, -2),
        (state, 0),
        (replace(state, tail=state.tail + 1), -1),
        (replace(state, next_sample=0), 0),
        (state.tail, -1),
    ):
        with pytest.raises(ValueError, match="state"):
            channel.process(x, bad, first_sample=tick)
    # A failed call did not modify the pending contributions. A matching instance can resume.
    block, updated = _one(delay=2).process(x, state, first_sample=-1)
    expected = _run(channel, np.ones((1, 1, 2)), first=-2)
    np.testing.assert_array_equal(np.concatenate((block, updated.tail), -1), expected[..., 1:])


@pytest.mark.parametrize(
    "args",
    [
        {"hz": np.nan},
        {"delay": -0.5},
        {"delay": 4, "max_taps": 4},
        {"delay": 0.5, "half_width": 3, "max_taps": 4},
        {"gain": np.inf},
        {"rate": -1},
        {"half_width": True},
    ],
)
def test_invalid_parameters(args):
    with pytest.raises(ValueError):
        _one(**args)


def test_bad_axes_clock_or_input():
    a = np.ones((1, 1, 1, 2))
    with pytest.raises(ValueError, match="aligned"):
        DopplerChannel(a, a, a.astype(bool), a[..., :1], 32)
    with pytest.raises(ValueError, match="boolean"):
        DopplerChannel(a, a, a, a, 32)
    channel = _one()
    for x in (a, np.ones((1, 2, 8)), np.ones((1, 1, 0)), np.array([[[np.nan]]])):
        with pytest.raises(ValueError, match="TX"):
            channel.process(x)
    with pytest.raises(ValueError, match="integer"):
        channel.process(np.ones((1, 1, 1)), first_sample=0.5)


@pytest.mark.parametrize("first", [2**55 + 3, -(2**55) - 13])
def test_large_signed_clock_does_not_round_consecutive_ticks_together(first):
    channel = _one(hz=-11, rate=37)
    x = np.ones((1, 1, 1080))
    residues = np.array([(-11 * (first + i)) % 37 for i in range(x.shape[-1])])
    expected = np.exp(2j * np.pi * residues / 37)
    whole = _run(channel, x, first)
    np.testing.assert_allclose(whole[0, 0], expected, atol=2e-13, rtol=0)
    a, state = channel.process(x[..., :513], first_sample=first)
    b, _ = channel.process(x[..., 513:], state, first_sample=first + 513)
    np.testing.assert_array_equal(np.concatenate([a, b], -1), whole)

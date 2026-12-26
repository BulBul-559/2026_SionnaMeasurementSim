"""CPU clocks on the physical sample axis. No RT, GPU, or persisted dataset."""

import numpy as np
import pytest

from sionna_measurement_sim.phy.iq_checkpoint import IQStream
from sionna_measurement_sim.phy.iq_effects import IQEffectStream, apply_iq_effect
from sionna_measurement_sim.phy.time_channel import ImpulseResponse

_RATE = 20e6


def _resample(x, first=-217, **settings):
    return apply_iq_effect(
        x, first_sample=first, sample_rate_hz=_RATE, kind="clock_sinc", **settings
    )


@pytest.mark.parametrize("ppm", [-1000, 0, 1000])
def test_he_edge_amplitude_phase_and_drift(ppm):
    # Each stream is a tone extending across multiple symbols. Only the
    # interior has a full filter support, independent of the zero extension.
    ticks = np.arange(-1400, 1401)
    omega = 2 * np.pi * np.array([[-122], [122]]) / 256
    x = np.exp(1j * omega * ticks)[None]
    expected = np.exp(1j * omega * (ticks / (1 + ppm * 1e-6) - 0.5))[None]
    y = _resample(x, ticks[0], delay_samples=0.5, ppm=ppm)
    ratio = (y / expected)[..., 132:-132]
    assert np.max(abs(abs(ratio) - 1)) <= 2e-5
    assert np.max(abs(np.angle(ratio))) <= 2e-5
    if ppm == 0:
        linear = apply_iq_effect(
            x, kind="clock", first_sample=ticks[0], sample_rate_hz=_RATE, ppm=0, delay_samples=0.5
        )
        np.testing.assert_allclose(abs(linear[..., 1:]), np.cos(122 * np.pi / 256), atol=1e-12)


@pytest.mark.parametrize("delay", [-1e120, -55, -1, 0, 3, 55, 1e120])
def test_integer_shift_is_exact_and_does_not_wrap(delay):
    x = np.arange(2 * 3 * 51).reshape(2, 3, -1) * (0.1 - 0.7j)
    expected = np.zeros_like(x)
    for k in range(x.shape[-1]):
        t = k - int(delay)
        if 0 <= t < x.shape[-1]:
            expected[..., k] = x[..., t]
    result = _resample(x, delay_samples=delay)
    np.testing.assert_array_equal(result, expected)
    if delay == 0:
        np.testing.assert_array_equal(_resample(x), x)
    assert not np.shares_memory(result, x)


def test_short_record_zeros_beyond_edges_never_renormalize():
    # One physical input sample. The central kernel coefficient is determined
    # by the entire window, including the 255 implicit zero samples.
    x = np.array([[[1 + 0.5j]], [[0.5 - 0.1j]]])
    d = np.arange(-127.5, 128)  # 256 half-sample distances
    # A 513-point symmetric Kaiser at odd positions spans those distances.
    w = np.kaiser(513, 12)[1::2] * np.sinc(d)
    np.testing.assert_allclose(_resample(x, delay_samples=0.5), x * w[128] / w.sum(), atol=2e-14)


@pytest.mark.parametrize(
    "settings",
    [
        {"ppm": -1000.01},
        {"ppm": 1001},
        {"ppm": True},
        {"ppm": "1"},
        {"delay_samples": np.nan},
        {"delay_samples": np.inf},
        {"delay_samples": [0.2]},
        {"half_width": 128},
        {"beta": 12},
    ],
)
def test_invalid_settings_rejected_even_before_stream_push(settings):
    with pytest.raises(ValueError):
        _resample(np.ones((1, 1, 3)), **settings)
    with pytest.raises(ValueError):
        _stream([{"kind": "clock_sinc", **settings}])


def _stream(effects):
    channel = ImpulseResponse(np.ones((1, 1, 1, 1)), _RATE, 0)
    return IQStream(
        channel, stream_id="f", device_id="rx", clock_id="t", first_sample=0, effects=effects
    )


def test_one_clock_and_explicit_continuous_path():
    with pytest.raises(ValueError, match="one receiver clock"):
        _stream([{"kind": "clock", "ppm": 0}, {"kind": "clock_sinc"}])
    with pytest.raises(ValueError, match="complete frame"):
        IQEffectStream(first_sample=0, sample_rate_hz=_RATE, kind="clock_sinc")


@pytest.mark.parametrize(
    ("ppm", "delay"),
    [(1000, 0.375), (-1000, -2.5), (0, -7), (0, 3), (0, 350.5), (0, -900.25)],
)
def test_signed_clock_with_halo_checkpoint_and_tail(tmp_path, ppm, delay):
    rng = np.random.default_rng(65)
    x = rng.normal(size=(1, 2, 707)) + 1j * rng.normal(size=(1, 2, 707))
    taps = rng.normal(size=(1, 2, 2, 6)) + 1j * rng.normal(size=(1, 2, 2, 6))
    channel = ImpulseResponse(taps, _RATE, -2)
    clock = dict(kind="clock_sinc", ppm=ppm, delay_samples=delay)
    effects = [dict(kind="cfo", hz=135.9), clock, dict(kind="cfo", hz=-79.2)]
    cfg = dict(stream_id="17", device_id="A", clock_id="tick", first_sample=-273, effects=effects)
    stream = IQStream(channel, **cfg)
    cursor = -275
    ref = np.stack([sum(np.convolve(x[0, i], h) for i, h in enumerate(row)) for row in taps[0]])
    ref = ref[None]
    for effect in effects:
        ref = apply_iq_effect(ref, first_sample=cursor, sample_rate_hz=_RATE, **effect)
    start, parts = 0, []
    for stop in (2, 101, 271, 272, 583, 707):
        block = stream.push(x[..., start:stop], first_sample=-273 + start)
        assert block.first_sample == cursor
        parts.append(block.samples)
        cursor += block.samples.shape[-1]
        if stop in {2, 583}:
            folder = tmp_path / str(stop)
            receipt = stream.save(folder)
            params = dict(checkpoint_id=receipt, expected_next_sample=-273 + stop)
            bad = dict(cfg, effects=[{**clock, "kind": "clock"}])
            with pytest.raises(ValueError, match="configuration"):
                IQStream.restore(folder, channel, **params, **bad)
            stream = IQStream.restore(folder, channel, **params, **cfg)
            history = folder / "history.npy"
            if stop == 583 and abs(delay) < 8:
                assert np.load(history, allow_pickle=False).shape[-1] <= 256
            history.write_bytes(history.read_bytes() + b"x")
            with pytest.raises(ValueError, match="checksum"):
                IQStream.restore(folder, channel, **params, **cfg)
        start = stop
    final = stream.finish()
    assert final.first_sample == cursor
    np.testing.assert_allclose(
        np.concatenate([*parts, final.samples], axis=-1), ref, atol=2e-13, rtol=2e-13
    )

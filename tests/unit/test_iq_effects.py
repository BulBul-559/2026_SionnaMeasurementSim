import numpy as np
import pytest

from sionna_measurement_sim.phy.iq_effects import IQEffectStream, apply_iq_effect


def _apply(values, kind, first_sample=0, **parameters):
    x = np.asarray(values, dtype=np.complex128)[None, None, :]
    return apply_iq_effect(
        x, first_sample=first_sample, sample_rate_hz=4_000, kind=kind, **parameters
    )[0, 0]


def test_cfo_positive_rotation_and_signed_precursor_clock():
    values = _apply(np.ones(6), "cfo", first_sample=-2, hz=1_000)
    np.testing.assert_allclose(values, [-1, -1j, 1, 1j, -1, -1j], atol=1e-14)
    shifted = _apply([1, 1], "cfo", hz=-1_000, phase_rad=np.pi / 2)
    np.testing.assert_allclose(shifted, [1j, 1], atol=1e-14)


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("cfo", {"hz": 175.5, "phase_rad": -0.7}),
        ("iq_imbalance", {"gain_db": 3, "phase_rad": 0.15}),
        ("clip", {"amplitude": 2.25}),
    ],
)
def test_uneven_blocks_equal_one_frame_and_failed_block_does_not_advance(kind, params):
    x = np.arange(2 * 3 * 15).reshape(2, 3, 15) * (0.1 - 0.3j)
    original = x.copy()
    options = dict(kind=kind, first_sample=-5, sample_rate_hz=2_000, **params)
    expected = apply_iq_effect(x, **options)
    stream = IQEffectStream(**options)
    a = stream.apply(x[..., :3])
    assert stream.next_sample == -2
    with pytest.raises(ValueError, match="axes"):
        stream.apply(x[:1, :, 3:5])
    assert stream.next_sample == -2
    b = stream.apply(x[..., 3:4])
    c = stream.apply(x[..., 4:])
    np.testing.assert_allclose(np.concatenate([a, b, c], axis=-1), expected, atol=1e-14)
    np.testing.assert_array_equal(x, original)
    assert stream.next_sample == 10
    assert not np.shares_memory(expected, x)


def test_clock_rate_drift_direction_and_signed_origin():
    ramp = np.arange(5) * (1 + 1j)
    faster = _apply(ramp, "clock", ppm=1_000_000)
    slower = _apply(ramp, "clock", ppm=-500_000)
    np.testing.assert_allclose(faster, ramp / 2)
    np.testing.assert_allclose(slower, np.array([0, 2, 4, 0, 0]) * (1 + 1j))
    np.testing.assert_allclose(
        _apply(ramp, "clock", first_sample=-2, ppm=1_000_000),
        ramp / 2 + 1 + 1j,
    )
    # A fixed timing shift would leave the whole slope unchanged.
    ppm = 30
    y = _apply(np.arange(8193), "clock", ppm=ppm)
    np.testing.assert_allclose(y, np.arange(8193) / (1 + ppm * 1e-6), atol=1e-12, rtol=0)
    assert 8192 - y[-1].real > 0.24


def test_clock_linear_interpolation_zero_extension_and_full_frame_only():
    x = [1, 3, 5]
    np.testing.assert_allclose(_apply(x, "clock", ppm=0, delay_samples=0.5), [0.5, 2, 4])
    np.testing.assert_allclose(_apply(x, "clock", ppm=0, delay_samples=-0.5), [2, 4, 2.5])
    np.testing.assert_array_equal(_apply(x, "clock", ppm=0, delay_samples=4), 0)
    with pytest.raises(ValueError, match="complete frame"):
        IQEffectStream(kind="clock", first_sample=0, sample_rate_hz=10, ppm=1)


def test_imbalance_keeps_i_and_rotates_only_q_then_clips_radially():
    gain_db = 20 * np.log10(2)
    x = [1, 1j, 3 - 1j]
    scaled = _apply(x, "iq_imbalance", gain_db=gain_db, phase_rad=0)
    np.testing.assert_allclose(scaled, [1, 2j, 3 - 2j])
    rotated = _apply(x, "iq_imbalance", gain_db=gain_db, phase_rad=np.pi / 2)
    np.testing.assert_allclose(rotated, [1, -2, 5], atol=1e-14)
    clipped = _apply([0, 1j, 3 + 4j], "clip", amplitude=2)
    np.testing.assert_allclose(clipped, [0, 1j, 1.2 + 1.6j])


@pytest.mark.parametrize(
    "params",
    [
        dict(kind="cfo"),
        dict(kind="cfo", hz=np.nan),
        dict(kind="clock", ppm=-1_000_000),
        dict(kind="clock", ppm=10, delay=1),
        dict(kind="iq_imbalance", gain_db=1, phase_rad=np.inf),
        dict(kind="clip", amplitude=0),
        dict(kind="unsupported"),
    ],
)
def test_bad_parameters_rejected(params):
    with pytest.raises(ValueError):
        _apply([1, 2, 3], **params)


def test_bad_clock_or_stream_rejected():
    args = dict(kind="cfo", hz=1)
    x = np.zeros((1, 1, 2))
    with pytest.raises(ValueError, match="sample_rate"):
        apply_iq_effect(x, first_sample=0, sample_rate_hz=0, **args)
    with pytest.raises(ValueError, match="integer"):
        apply_iq_effect(x, first_sample=0.5, sample_rate_hz=1, **args)
    with pytest.raises(ValueError, match="IQ"):
        apply_iq_effect(x[..., 0], first_sample=0, sample_rate_hz=1, **args)

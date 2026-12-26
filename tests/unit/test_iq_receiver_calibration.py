"""End-to-end IQ replay with physical clipping and a band-limited clock."""

import h5py
import numpy as np
import pytest
from test_noise_reference import _recipe, _source, _spec

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.noise import noise_contract
from sionna_measurement_sim.io.stage_store import open_obs
from sionna_measurement_sim.phy.offline_grid import srs_frame
from sionna_measurement_sim.phy.receive_chain import apply_effects, convolve

_CLOCK = dict(kind="clock_sinc", ppm=-55, delay_samples=0.5)
_CLIP = dict(kind="clip_power", peak_power_dbm=-100)
_THERMAL = dict(kind="thermal_noise", temperature_k=290, noise_figure_db=3)


@pytest.mark.parametrize(
    "protocol", ["nr_srs", "nr_srs_joint", "nr_pusch", "nr_pusch_joint", "wifi_he_su"]
)
def test_direct_replay_and_partition_match_with_physical_effects(tmp_path, protocol):
    truth = _source(tmp_path, protocol)
    clean = observe(_spec(protocol, iq=True), truth.directory, tmp_path / "clean")
    spec = _spec(
        protocol,
        _CLOCK,
        _THERMAL,
        _CLIP,
        iq=True,
        **(dict(receiver_noise="none") if "pusch" in protocol else {}),
    )
    direct = observe(spec, truth.directory, tmp_path / "direct")
    split = observe(spec, truth.directory, tmp_path / "split", block_frames=1)
    replay = observe(
        spec, truth.directory, tmp_path / "replay", replay=clean.directory, block_frames=1
    )
    assert direct.obs_id == split.obs_id
    assert _recipe(direct)["operators"] == [
        "rx_iq_clock_sinc_v1",
        "rx_iq_thermal_noise_v2",
        "rx_iq_clip_power_v1",
    ]
    assert _recipe(replay)["spec"]["impairments"] == [
        _CLOCK,
        {**_THERMAL, "frame_scope": "independent"},
        _CLIP,
    ]
    scale = 1 if protocol.startswith("wifi") else 64
    with h5py.File(direct.directory / "obs.h5") as h:
        power = np.abs(h["signal/rx_iq"][:]) ** 2 * scale
        np.testing.assert_allclose(power.max(), 1e-10, rtol=1e-6, atol=0)
        assert np.any(power < 0.99e-10)
        for ref in (split, replay):
            assert open_obs(ref.directory, truth) == ref
            with h5py.File(ref.directory / "obs.h5") as other:
                for group in ("signal", "estimates", "status", "sampling"):
                    for k in h[group]:
                        name = f"{group}/{k}"
                        np.testing.assert_array_equal(h[name][()], other[name][()], err_msg=name)


@pytest.mark.parametrize("effect", [_CLOCK, _CLIP])
def test_iq_only_and_no_unjustified_pusch_prior(effect):
    with pytest.raises(ValueError, match="require IQ"):
        _spec("nr_srs", effect)
    with pytest.raises(ValueError, match="no reliable scalar"):
        noise_contract(_spec("nr_pusch", _THERMAL, effect, iq=True))
    assert (
        noise_contract(_spec("nr_pusch", effect, _THERMAL, iq=True))["source"]
        == "thermal_calibration"
    )


@pytest.mark.parametrize(
    "bad",
    [
        {**_CLOCK, "ppm": 1001},
        {**_CLOCK, "ppm": -1001},
        {**_CLOCK, "delay_samples": np.nan},
        {**_CLIP, "peak_power_dbm": -201},
        {**_CLIP, "peak_power_dbm": np.inf},
        {"kind": "clip_power", "amplitude": 1},
    ],
)
def test_invalid_calibration(bad):
    with pytest.raises(ValueError):
        _spec("nr_srs", bad, iq=True)


def test_no_sampling_beyond_individual_record_bounds():
    spec = parse_observation(
        {
            "protocol": "nr_srs",
            "num_prb": 4,
            "spacing_hz": 30000,
            "iq": {"fft_size": 64, "cp_length": 16, "half_width": 5},
            "impairments": [_CLOCK, {"kind": "clip_power", "peak_power_dbm": -3}],
        }
    )
    frame = srs_frame(spec, 1)
    bins = np.arange(-24, 24)

    def run(ids):
        n = len(ids)
        tx = np.broadcast_to(frame.transmit, (n, *frame.transmit.shape[1:]))
        gains = np.ones((n, 2, 1, 1), complex)
        tau = np.array([0, 0.5, 5, 2.375])[ids, None, None, None] / (64 * spec.spacing_hz)
        cir = gains, np.broadcast_to(tau, gains.shape), np.ones(gains.shape, bool)
        grid, iq = convolve(spec, tx, cir, bins)
        rx, out, *_ = apply_effects(
            spec, grid, iq, bins, frame.active, ["abc"] * n, np.array(ids), np.zeros(n, int)
        )
        result = {}
        for i, key in enumerate(ids):
            start, stop = iq["record_bounds"][i] - iq["first_sample"]
            samples = out["rx_samples"][i]
            assert not samples[:, :start].any() and not samples[:, stop:].any()
            result[key] = (rx[i], samples[:, start:stop])
        return result

    for key, grouped in run([3, 1, 0, 2]).items():
        for actual, expected in zip(grouped, run([key])[key], strict=True):
            np.testing.assert_array_equal(actual, expected)

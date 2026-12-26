"""Independent records must retain their capture, FFT window and receive noise."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_contract import OBS, validate_stage
from sionna_measurement_sim.io.stage_store import publish_obs
from sionna_measurement_sim.phy.grid_effects import GridAWGN
from sionna_measurement_sim.phy.offline_grid import srs_frame
from sionna_measurement_sim.phy.receive_chain import apply_effects, convolve, demodulate_iq

AWGN = {"kind": "awgn", "snr_db": 20}
CFO = {"kind": "cfo", "hz": 2000}
CLOCK = {"kind": "clock", "ppm": 27.5, "delay_samples": 0.375}


def _srs(ids, cp, window, effects):
    n = len(ids)
    options = {"fft_size": 64, "cp_length": cp, "half_width": 5, "window_offset": window}
    spec = parse_observation({
        "protocol": "nr_srs", "num_prb": 4, "spacing_hz": 30_000, "iq": options,
        "impairments": effects,
    })
    frame = srs_frame(spec, 1)
    bins = np.arange(-24, 24)
    tx = np.broadcast_to(frame.transmit, (n, *frame.transmit.shape[1:]))
    gains = np.ones((n, 2, 1, 1), complex)
    tau = np.array([0, 0.5, 5, 2.375])[ids, None, None, None] / (64 * spec.spacing_hz)
    cir = gains, np.broadcast_to(tau, gains.shape), np.ones(gains.shape, bool)
    grid, iq = convolve(spec, tx, cir, bins)
    args = iq, bins, frame.active, np.repeat("test", n), np.array(ids), np.zeros(n, int)
    received, out, n0, ops = apply_effects(spec, grid, *args)
    replay, replay_iq, replay_n0, _ = apply_effects(spec, demodulate_iq(iq, bins), *args)
    np.testing.assert_array_equal(replay, received)
    np.testing.assert_array_equal(replay_iq["rx_samples"], out["rx_samples"])
    np.testing.assert_array_equal(replay_n0, n0)
    if AWGN in effects:
        assert "rx_iq_awgn_v2" in ops
    result = {}
    for i, key in enumerate(ids):
        start, stop = iq["record_bounds"][i] - iq["first_sample"]
        record = out["rx_samples"][i]
        assert not record[:, :start].any() and not record[:, stop:].any()
        result[key] = (
            grid[i], received[i], record[:, start:stop], n0[i], iq["cp_sufficient"][i],
            np.broadcast_to(iq["window_offset"], (n,))[i], iq["record_bounds"][i],
        )
    return result


@pytest.mark.parametrize("cp, window, effects", [
    (2, None, []),
    (8, None, [CFO]),
    (8, 0, [AWGN]),
    (8, None, [AWGN, CLOCK]),
    (8, None, [CLOCK, CFO, AWGN]),
])
def test_srs_pre_and_post_cursors_do_not_change_neighbour_records(cp, window, effects):
    ids = [3, 0, 2, 1]
    together = _srs(ids, cp, window, effects)
    for key in ids:
        alone = _srs([key], cp, window, effects)[key]
        for actual, expected in zip(together[key], alone, strict=True):
            np.testing.assert_array_equal(actual, expected)
    assert together[0][4].all()
    if window is None:
        assert [together[i][5] for i in range(4)] == [0, -4, 0, -2]
    if cp == 2:
        assert not together[1][4].any()


def test_explicit_window_cannot_borrow_another_records_tail():
    with pytest.raises(ValueError, match="individual record"):
        _srs([0, 2], 8, 1, [])


def test_iq_v2_noise_is_anchored_at_zero_per_port_and_trial():
    def draw(start, stop, trial=2, power=1):
        samples = np.zeros((1, 2, stop - start), complex)
        return GridAWGN(10, 7, trial).add_iq_noise(
            samples, [power], ["a"], [5], [3],
            first_sample=start, record_bounds=np.array([[start, stop]]),
        )[0]

    reference = draw(-12, 32768)
    np.testing.assert_array_equal(draw(-4, 8), reference[:, 8:20])
    np.testing.assert_array_equal(draw(0, 8), reference[:, 12:20])
    np.testing.assert_array_equal(draw(-4, 8, power=4), 2 * reference[:, 8:20])
    assert not np.array_equal(draw(-4, 8, trial=3), reference[:, 8:20])
    assert abs(np.mean(reference[0] * reference[1].conj())) < 0.03
    np.testing.assert_allclose(np.mean(abs(reference) ** 2, axis=1), 1, atol=0.025)


def test_noise_version_vectors_preserve_legacy_and_signed_clocks():
    op = GridAWGN(10, 7, 2)
    args = (np.zeros((1, 1, 4), complex), np.ones(1), ["a"], [5], [3])
    v1 = op.add_noise(*args, domain="iq")
    v2 = op.add_iq_noise(*args, first_sample=-2, record_bounds=np.array([[-2, 2]]))
    # Legacy offset 0,1,2,3 versus signed time -2,-1,0,1.
    np.testing.assert_allclose(v1.ravel(), [
        0.10549223145088722 - 0.5415321018156979j, 0.44048003445798223 - 0.8511775152307633j,
        0.36423989299316856 - 0.6981241247662289j, -0.38085721130296946 + 0.5213759809309498j,
    ], rtol=0, atol=1e-15)
    np.testing.assert_allclose(v2.ravel(), [
        -0.5921391302438183 + 0.014210834488611698j, -0.5413269545069939 + 0.004319639886724964j,
        0.941284505123139 + 1.1366764721623792j, 1.431956876154726 - 1.6112787926450807j,
    ], rtol=0, atol=1e-15)


def _recipe(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


@pytest.mark.parametrize("legacy", [False, True])
def test_clean_iq_replay_respects_original_clock_and_rng(tmp_path, monkeypatch, legacy):
    truth = simulate(TruthSpec.model_validate(_recipe("truth-wifi")), tmp_path / "truth")
    spec = _recipe("wifi-iq-clean")

    def old_convolve(spec, tx, cir, bins):
        _, iq = convolve(spec, tx, cir, bins)
        iq.pop("record_bounds")
        iq["window_offset"] = iq["first_sample"]
        return demodulate_iq(iq, bins), iq

    def old_publish(directory, data):
        data.recipe.pop("iq_clock")
        return publish_obs(directory, data)

    with monkeypatch.context() as m:
        if legacy:
            m.setattr("sionna_measurement_sim.app.observe.convolve", old_convolve)
            m.setattr("sionna_measurement_sim.app.observe.publish_obs", old_publish)
        clean = observe(parse_observation(spec), truth.directory, tmp_path / "clean")
    spec["impairments"] = [AWGN]
    replay = observe(
        parse_observation(spec), truth.directory, tmp_path / "noisy", replay=clean.directory
    )
    recipe = json.loads((replay.directory / "manifest.json").read_text())["recipe"]
    assert recipe["iq_clock"] == ("batch_v1" if legacy else "record_v2")
    assert recipe["operators"] == ["rx_iq_awgn_v1" if legacy else "rx_iq_awgn_v2"]
    if legacy:
        with (h5py.File(clean.directory / "obs.h5") as a,
              h5py.File(replay.directory / "obs.h5") as b,
              h5py.File(truth.directory / "truth.h5") as t):
            factor = a["sampling/oversampling"][()]
            ids = a["index/link_id"][:]
            snapshots = a["index/snapshot_id"][:]
            scenes = np.tile(t["links/scene_id"].asstr()[:], len(t["axes/time_s"]))
            expected = GridAWGN(20, 1, 0).add_noise(
                a["signal/rx_iq"][:], b["status/noise_variance"][:] * factor,
                scenes, ids, snapshots, domain="iq",
            )
            np.testing.assert_array_equal(b["signal/rx_iq"][:], expected)
    else:
        with h5py.File(clean.directory / "obs.h5", "r+") as h5:
            windows = h5["sampling/record_bounds"][:, 0]
            del h5["sampling/window_offset"]
            h5["sampling/window_offset"] = windows
            validate_stage(h5, OBS)
            h5["sampling/record_bounds"][0, 1] = 1
            with pytest.raises(ValueError, match="IQ record bounds"):
                validate_stage(h5, OBS)

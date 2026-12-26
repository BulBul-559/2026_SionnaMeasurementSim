"""Explicit signed per-path motion, frozen geometry, one CP-inclusive clock per frame."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.domain.noise import noise_contract
from sionna_measurement_sim.io.channel_source import cir_rows, doppler_rows
from sionna_measurement_sim.io.stage_store import open_truth
from sionna_measurement_sim.phy.iq_grid import synthesize_iq


def _spec(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


@pytest.fixture()
def mobile(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = dict(_spec("truth"), products=["cir", "paths"], ue_velocity_mps=[12, 4, 0])
    return simulate(TruthSpec.model_validate(spec), tmp_path / "truth")


def test_path_phase_clock_order_and_replay(mobile, tmp_path):
    moving = _spec("srs-doppler")
    frozen = {k: v for k, v in moving.items() if k != "channel_evolution"}
    assert "channel_evolution" not in parse_observation(frozen).model_dump(mode="json")
    clean = observe(parse_observation(moving), mobile.directory, tmp_path / "clean", block_frames=1)
    static = observe(parse_observation(frozen), mobile.directory, tmp_path / "static")
    with h5py.File(clean.directory / "obs.h5") as a, h5py.File(static.directory / "obs.h5") as b:
        assert np.linalg.norm(a["signal/rx_iq"][:] - b["signal/rx_iq"][:]) > 0
    metrics = evaluate(mobile.directory, clean.directory, tmp_path / "c", block_frames=1)
    assert metrics["reference"] == "ideal_at_tx_cp_start"
    assert metrics["total"] == 4
    spec = parse_observation(dict(moving, impairments=[{"kind": "awgn", "snr_db": 25}]))
    direct = observe(spec, mobile.directory, tmp_path / "direct")
    replay = observe(
        spec, mobile.directory, tmp_path / "replayed", replay=clean.directory, block_frames=1
    )
    with h5py.File(direct.directory / "obs.h5") as a, h5py.File(replay.directory / "obs.h5") as b:
        for k in ("signal/rx_grid", "signal/rx_iq", "estimates/cfr", "sampling/cp_sufficient"):
            np.testing.assert_array_equal(a[k][:], b[k][:])
    with pytest.raises(ValueError, match="transmitter or channel"):
        observe(spec, mobile.directory, tmp_path / "bad", replay=static.directory)
    assert open_truth(mobile.directory) == mobile
    assert (
        json.loads((direct.directory / "manifest.json").read_bytes())["recipe"]["propagation"]
        == "rx_time_doppler_v1"
    )


def test_joint_path_indices_and_phase_error(mobile, tmp_path):
    with h5py.File(mobile.directory / "truth.h5") as t:
        rows = np.array([[3, 2], [0, 1], [3, 2]])
        cir = cir_rows(t, rows)
        shifts = doppler_rows(t, rows, cir)
        assert shifts.shape == cir[0].shape
        np.testing.assert_array_equal(shifts[0, :, 0], t["paths/doppler_hz"][1, :, 0])
        cir[0][0] *= 1j
        with pytest.raises(ValueError, match="phase"):
            doppler_rows(t, rows, cir)
    spec = dict(_spec("srs-joint-tx"), channel_evolution="path_doppler")
    joint = observe(parse_observation(spec), mobile.directory, tmp_path / "joint")
    metric = evaluate(mobile.directory, joint.directory, tmp_path / "metrics")
    assert metric["received_frames"] == 2 and metric["total"] == 4


def test_motion_requires_paths_and_rejects_static_noise_prior(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    t = simulate(TruthSpec.model_validate(_spec("truth")), tmp_path / "truth")
    with pytest.raises(ValueError, match="paths and CIR"):
        observe(parse_observation(_spec("srs-doppler")), t.directory, tmp_path / "missing")
    with pytest.raises(ValueError, match="requires IQ"):
        parse_observation(dict(_spec("srs-joint"), channel_evolution="path_doppler"))
    spec = dict(
        _spec("pusch-joint"),
        channel_evolution="path_doppler",
        receiver_noise="dmrs",
        iq=_spec("srs-doppler")["iq"],
    )
    with pytest.raises(ValueError, match="DMRS"):
        noise_contract(parse_observation(spec))


def test_doppler_bin_sign_with_ofdm_clock():
    grid = np.zeros((1, 1, 2, 32), complex)
    grid[..., 16] = 1
    a = np.ones((1, 1, 1, 1), complex)
    rx, meta = synthesize_iq(
        grid,
        a,
        a.real * 0,
        a.real > 0,
        doppler_hz=np.full(a.shape, 30_000),
        fft_size=32,
        spacing_hz=30_000,
        bin_indices=np.arange(-16, 16),
        cp_length=8,
        half_width=4,
    )
    expected = np.zeros_like(grid)
    expected[0, 0, :, 17] = np.exp(2j * np.pi * np.array([8, 48]) / 32)
    np.testing.assert_allclose(rx, expected, atol=1e-12)
    assert meta["cp_sufficient"].all()

"""Slot-aware noise, paired SNR comparisons and replay have separate contracts."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.phy.grid_effects import GridAWGN
from sionna_measurement_sim.phy.receive_chain import apply_effects


def _config(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


def _req(slot, scope=None, level=20, joint=False):
    cfg = _config("srs-joint" if joint else "srs-20")
    cfg["srs"] = {"slot_number": slot, "trigger_mode": "periodic"} if not joint else {}
    effect = {"kind": "awgn", "snr_db": level}
    if scope is not None:
        effect["frame_scope"] = scope
    return parse_observation({**cfg, "impairments": [effect]})


def test_default_independent_slots_with_opt_in_pairing():
    rx = np.ones((2, 1, 2, 48), np.complex128)
    active = np.ones(rx.shape[2:], bool)
    scenes = np.array(["s", "s"])

    def draw(slot, scope=None, level=20):
        y, _, _, ops = apply_effects(
            _req(slot, scope, level),
            rx,
            {},
            None,
            active,
            scenes,
            np.arange(2),
            np.zeros(2, int),
        )
        return y - rx, ops

    base, op = draw(0)
    legacy, lop = draw(3, "paired")
    other, newop = draw(3)
    assert op == lop == ["rx_grid_awgn_v1"] and newop == ["rx_grid_awgn_v1_frame_3"]
    np.testing.assert_array_equal(base, legacy)
    assert not np.array_equal(base, other)
    np.testing.assert_array_equal(other, draw(3, "independent")[0])
    np.testing.assert_allclose(10 * other, draw(3, level=0)[0], atol=1e-14)
    with pytest.raises(ValueError):
        _req(0, "accidental")


def test_joint_slot_zero_preserves_paired_baseline():
    rx = np.ones((1, 2, 2, 48), np.complex128)
    args = rx, {}, None, np.ones((2, 48), bool), ["s"], [8], [0]
    a = apply_effects(_req(0, joint=True), *args)
    b = apply_effects(_req(0, "paired", joint=True), *args)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[3] == b[3] == ["rx_grid_awgn_v1"]


def test_signed_iq_clock_distinct_across_slots():
    x = np.zeros((2, 2, 17), np.complex128)

    def draw(frame, ids):
        return GridAWGN(10, 3, 2, frame).add_iq_noise(
            x[ids],
            np.ones(len(ids)),
            np.repeat("a", len(ids)),
            np.asarray(ids),
            np.zeros(len(ids)),
            first_sample=-2,
            record_bounds=np.tile([-2, 15], (len(ids), 1)),
        )

    expected = draw(7, [0, 1])
    assert not np.array_equal(expected, draw(8, [0, 1]))
    np.testing.assert_array_equal(expected, draw(7, [1, 0])[::-1])
    for bad in (-1, True, 1.1):
        with pytest.raises(ValueError, match="frame_id"):
            GridAWGN(1, 2, 3, bad)


def test_slot_three_direct_and_clean_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    truth = simulate(TruthSpec.model_validate(_config("truth")), tmp_path / "T")
    spec = _req(3)
    clean = observe(
        spec.model_copy(update={"impairments": ()}), truth.directory, tmp_path / "clean"
    )
    direct = observe(spec, truth.directory, tmp_path / "original", block_frames=1)
    replay = observe(spec, truth.directory, tmp_path / "replay", replay=clean.directory)
    for o in (direct, replay):
        recipe = json.loads((o.directory / "manifest.json").read_bytes())["recipe"]
        assert recipe["operators"] == ["rx_grid_awgn_v1_frame_3"]
        assert recipe["spec"]["impairments"][0]["frame_scope"] == "independent"
    with h5py.File(direct.directory / "obs.h5") as a, h5py.File(replay.directory / "obs.h5") as b:
        assert np.all(a["index/frame_id"][:] == 3)
        np.testing.assert_array_equal(a["signal/rx_grid"][:], b["signal/rx_grid"][:])

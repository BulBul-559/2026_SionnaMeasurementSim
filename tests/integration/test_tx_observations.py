"""Small real CIR publication and independent TX/RX observations on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_alignment import aligned_frames
from sionna_measurement_sim.io.stage_store import open_obs, open_truth


def _config(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


def _recipe(ref):
    return json.loads((ref.directory / "manifest.json").read_text())["recipe"]


@pytest.fixture(scope="module")
def truth(tmp_path_factory):
    config = _config("truth")
    config["input"]["max_bs"] = 2
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        ref = simulate(TruthSpec.model_validate(config), tmp_path_factory.mktemp("rt") / "truth")
        yield ref
        assert open_truth(ref.directory) == ref


def _same_obs(a, b):
    with h5py.File(a.directory / "obs.h5") as x, h5py.File(b.directory / "obs.h5") as y:
        for key in (
            "members/tx_id",
            "members/link_id",
            "index/observation_id",
            "signal/rx_iq",
            "signal/rx_grid",
            "estimates/cfr",
            "status/noise_variance",
            "sampling/record_bounds",
        ):
            np.testing.assert_array_equal(x[key][:], y[key][:], err_msg=key)


def test_tx_and_rx_identity_across_blocks_and_clean_receiver_replay(truth, tmp_path):
    raw = _config("srs-joint-tx")
    spec = parse_observation(raw)
    clean = observe(spec, truth.directory, tmp_path / "tx")
    assert open_obs(clean.directory, truth) == clean
    recipe = _recipe(clean)
    assert recipe["operators"] == [] and recipe["spec"]["impairments"] == []
    assert recipe["transmitter"] == {
        "version": 1,
        "point": "after_cp_before_fir",
        "origin": "tx_frame_sample_zero",
        "device_key": "tx_id",
        "chains": recipe["spec"]["tx_effects"],
    }
    assert [v["tx_id"] for v in recipe["transmitter"]["chains"]] == [0, 1]
    with h5py.File(clean.directory / "obs.h5") as o:
        np.testing.assert_array_equal(o["members/tx_id"][:], np.tile([0, 1], (4, 1)))
        assert len(np.unique(o["index/rx_id"][:])) == 2
        assert len(np.unique(o["index/snapshot_id"][:])) == 2
        assert o["signal/rx_grid"].shape == (4, 2, 14, 48)
        assert not o["status/noise_variance"][:].any()
    blocked = observe(
        spec, truth.directory, tmp_path / "blocked", block_frames=1, work_dir=tmp_path / "cache"
    )
    _same_obs(clean, blocked)
    assert _recipe(blocked)["transmitter"] == recipe["transmitter"]

    raw["impairments"] = [{"kind": "awgn", "snr_db": 16}, {"kind": "cfo", "hz": -310}]
    rx_spec = parse_observation(raw)
    direct = observe(rx_spec, truth.directory, tmp_path / "direct", block_frames=3)
    replayed = observe(
        rx_spec, truth.directory, tmp_path / "replay", replay=clean.directory, block_frames=1
    )
    _same_obs(direct, replayed)
    assert _recipe(replayed)["replay"]["manifest_sha256"] == clean.manifest_sha256
    with h5py.File(direct.directory / "obs.h5") as noisy:
        assert (noisy["status/noise_variance"][:] > 0).any()

    # Mixed receiver samples no longer contain separable per-user input waveforms.
    raw["tx_effects"][0]["effects"][0]["hz"] += 100
    for name, updated in (("changed", raw), ("removed", dict(raw, tx_effects=[]))):
        with pytest.raises(ValueError, match="transmitter or channel mismatch"):
            observe(
                parse_observation(updated), truth.directory, tmp_path / name, replay=clean.directory
            )
        assert not (tmp_path / name).exists()
    # RX processing cannot be applied a second time from an already impaired source.
    with pytest.raises(ValueError, match="clean receive"):
        observe(rx_spec, truth.directory, tmp_path / "double", replay=direct.directory)

    with h5py.File(truth.directory / "truth.h5") as t, h5py.File(clean.directory / "obs.h5") as o:
        recipe["transmitter"]["chains"][0]["tx_id"] = 1
        with pytest.raises(ValueError, match="transmitter contract"):
            list(aligned_frames(t, o, recipe))


def _quarter_turn(user):
    return [{"tx_id": user, "effects": [{"kind": "cfo", "hz": 0, "phase_rad": np.pi / 2}]}]


@pytest.mark.parametrize("user", [0, 1])
def test_one_user_phase_only_rotates_its_comb(truth, tmp_path, user):
    # No ICI at zero CFO and sufficient CP. Disjoint pilots give an independent per-user oracle.
    base = dict(_config("srs-joint"), iq=_config("srs-joint-tx")["iq"])
    ref = observe(parse_observation(base), truth.directory, tmp_path / "ref")
    chosen = dict(base, groups=[[1, 0]], tx_effects=_quarter_turn(user))
    test = observe(parse_observation(chosen), truth.directory, tmp_path / "test", block_frames=1)
    assert "transmitter" not in _recipe(ref)
    with h5py.File(ref.directory / "obs.h5") as a, h5py.File(test.directory / "obs.h5") as b:
        np.testing.assert_array_equal(a["members/tx_id"][:], b["members/tx_id"][:])
        assert a["sampling/cp_sufficient"][:].all()
        x, y = a["signal/rx_grid"][:], b["signal/rx_grid"][:]
        active = np.abs(a["resources/pilots"][:]) > 0
        assert not (active[0] & active[1]).any()
        for member in (0, 1):
            tones = x[:, :, active[member]]
            peak = np.max(np.abs(tones))
            assert peak > 0
            expected = tones * (1j if member == user else 1)
            np.testing.assert_allclose(
                y[:, :, active[member]], expected, atol=peak * 1e-9, rtol=1e-7
            )


def test_nonjoint_uses_global_ue_not_local_link_index(truth, tmp_path):
    base = dict(_config("srs-clean"), iq=_config("srs-joint-tx")["iq"])
    ref = observe(parse_observation(base), truth.directory, tmp_path / "ref")
    changed = observe(
        parse_observation(dict(base, tx_effects=_quarter_turn(1))),
        truth.directory,
        tmp_path / "one",
        block_frames=1,
    )
    with h5py.File(ref.directory / "obs.h5") as a, h5py.File(changed.directory / "obs.h5") as b:
        mask = (a["index/link_id"][:] >> 32) == 1
        assert mask.sum() == 4 and (~mask).sum() == 4
        x, y = a["signal/rx_iq"][:], b["signal/rx_iq"][:]
        assert np.any(x[mask]) and np.any(x[~mask])
        np.testing.assert_array_equal(y[~mask], x[~mask])
        np.testing.assert_allclose(y[mask], 1j * x[mask], atol=np.max(np.abs(x)) * 1e-9, rtol=1e-7)


def test_unknown_ue_or_invalid_dmrs_prior_never_publishes(truth, tmp_path):
    raw = _config("srs-joint-tx")
    bad = parse_observation(dict(raw, tx_effects=_quarter_turn(100)))
    with pytest.raises(ValueError, match="unknown TX"):
        observe(bad, truth.directory, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    pusch = dict(
        _config("pusch-joint"), iq=raw["iq"], tx_effects=raw["tx_effects"], receiver_noise="dmrs"
    )
    with pytest.raises(ValueError, match="DMRS differences"):
        observe(parse_observation(pusch), truth.directory, tmp_path / "dmrs")
    assert not (tmp_path / "dmrs").exists()


def test_tx_requires_iq_and_unambiguous_users():
    raw = _config("srs-joint-tx")
    with pytest.raises(ValueError, match="TX effects require IQ"):
        parse_observation(dict(raw, iq=None))
    with pytest.raises(ValueError, match="duplicate TX"):
        parse_observation(dict(raw, tx_effects=raw["tx_effects"] * 2))


@pytest.mark.parametrize("name", ["srs-joint", "pusch-joint", "srs-clean", "wifi-iq-clean"])
def test_no_tx_chain_preserves_old_recipe(name):
    raw = _config(name)
    legacy = parse_observation(raw)
    before = legacy.model_dump(mode="json")
    assert "tx_effects" not in before and legacy.transmitter_contract() is None
    explicit = parse_observation(dict(raw, tx_effects=[]))
    assert explicit.model_dump(mode="json") == before
    assert json.loads(legacy.model_dump_json()) == before

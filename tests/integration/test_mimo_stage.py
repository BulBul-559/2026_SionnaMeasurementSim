"""End-to-end effective channel, waveform replay and publication checks."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observation_batch import _preflight_encoders, _recipes
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_alignment import check_transmitter
from sionna_measurement_sim.io.stage_contract import OBS, validate_stage
from sionna_measurement_sim.postprocess.observation_qa import build_observation_qa


def config(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


@pytest.fixture
def truth(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return simulate(TruthSpec.model_validate(config("truth-mimo")), tmp_path / "t").directory


@pytest.mark.parametrize("layers", [1, 2])
def test_reference_and_one_transport_block_per_frame(tmp_path, truth, layers):
    spec = dict(config("pusch-mimo"), port_order=[1, 0], layers=layers)
    request = parse_observation(spec)
    clean = observe(request, truth, tmp_path / "clean", block_frames=1).directory
    qa = build_observation_qa([clean], tmp_path / "qa")
    assert qa["totals"]["members"] == 2
    metrics = evaluate(truth, clean, tmp_path / "c", details=True, block_frames=1)
    assert metrics["channel_reference"] == "effective_hw"
    assert metrics["metrics"]["measured"]["nmse"] < 1e-9
    assert metrics["total"] == metrics["decoder"]["completed"] == 2
    assert metrics["decoder"]["bit_errors"] == 0
    recipe = json.loads((clean / "manifest.json").read_bytes())["recipe"]
    with h5py.File(clean / "obs.h5", "r+") as o:
        assert o["resources/precoder"].shape == (2, layers)
        assert o["estimates/cfr"].shape == (2, 2, layers, 48)
        assert o["estimates/cfr"].attrs["index_order"] == "observation,rx_ant,layer,subcarrier"
        w = o["resources/precoder"][:]
        o["resources/precoder"][:] = -w
        with pytest.raises(ValueError, match="MIMO reference"):
            check_transmitter(o, recipe, request)
        o["resources/precoder"][:] = w * 2
        with pytest.raises(ValueError, match="precoder"):
            validate_stage(o, OBS)
        o["resources/precoder"][:] = w
        o["resources/dmrs_ports"][0] = 3
        with pytest.raises(ValueError, match="DMRS"):
            validate_stage(o, OBS)


def test_mimo_tx_replay_and_changed_mapping(tmp_path, truth):
    spec = dict(
        config("pusch-mimo"),
        iq={"fft_size": 64, "cp_length": 16, "half_width": 6},
        tx_effects=[{"tx_id": 0, "effects": [{"kind": "cfo", "hz": 110}]}],
    )
    clean = observe(parse_observation(spec), truth, tmp_path / "clean", block_frames=1)
    spec.update(impairments=[{"kind": "awgn", "snr_db": 30}], receiver_noise="none")
    req = parse_observation(spec)
    direct = observe(req, truth, tmp_path / "direct")
    replay = observe(req, truth, tmp_path / "replay", replay=clean.directory, block_frames=1)
    with h5py.File(direct.directory / "obs.h5") as a, h5py.File(replay.directory / "obs.h5") as b:
        for k in ("signal/rx_grid", "signal/rx_iq", "estimates/cfr", "estimates/decoded_bits"):
            np.testing.assert_array_equal(a[k][:], b[k][:])
    with pytest.raises(ValueError, match="transmitter or channel mismatch"):
        observe(
            parse_observation(dict(spec, tpmi=1)), truth, tmp_path / "bad", replay=clean.directory
        )
    with pytest.raises(ValueError, match="matching TX ports"):
        observe(
            parse_observation(dict(spec, tx_ports=4, port_order=None)), truth, tmp_path / "wrong"
        )


def test_reject_unsupported_low_rate_before_batch(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = dict(config("pusch-mimo"), pusch={"mcs_index": 0})
    with pytest.raises(ValueError, match="PRB=4, layers=2, MCS=0"):
        _preflight_encoders(_recipes([{"spec": spec}]))

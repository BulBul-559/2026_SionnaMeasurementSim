"""Single shared receiver per BS, including a receiver with no propagated signal."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_contract import OBS, validate_stage
from sionna_measurement_sim.io.stage_store import open_truth


def _config(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


@pytest.mark.parametrize("name", ["srs-joint", "pusch-joint"])
def test_shared_reception_count_and_order(tmp_path, monkeypatch, name):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = _config("truth")
    spec["input"]["max_bs"] = 2
    truth = simulate(TruthSpec.model_validate(spec), tmp_path / "truth")
    recipe = _config(name)
    clean = observe(parse_observation(recipe), truth.directory, tmp_path / "clean")
    result = evaluate(truth.directory, clean.directory, tmp_path / "evaluation")
    assert result["total"] == 8 and result["received_frames"] == 4
    assert result["metrics"]["measured"]["nmse"] < 1e-9
    with h5py.File(clean.directory / "obs.h5") as o:
        assert o["signal/rx_grid"].shape == (4, 2, 14, 48)
        assert o["estimates/cfr"].shape == (4, 2, 2, 48)
        assert o["status/estimation_success"].shape == (4, 2)
        assert o["status/noise_variance"].shape == (4,)
        assert o["members/link_id"].shape == (4, 2)
        assert "index/link_id" not in o
        np.testing.assert_array_equal(o["members/tx_id"][:], np.tile([0, 1], (4, 1)))
        if name == "pusch-joint":
            d = result["decoder"]
            assert (
                d["completed"]
                == np.isin(o["status/decoding"].asstr()[:], ["crc_pass", "crc_fail"]).sum()
            )
            assert d["scored_bits"] == d["completed"] * o["estimates/decoded_bits"].shape[-1]
            assert 0 < d["completed"] <= 8 and d["completed"] + d["not_completed"] == 8
        else:
            assert "decoder" not in result
    recipe["impairments"] = [{"kind": "awgn", "snr_db": 18}]
    request = parse_observation(recipe)
    direct = observe(request, truth.directory, tmp_path / "noisy")
    replay = observe(request, truth.directory, tmp_path / "replayed", replay=clean.directory)
    with (
        h5py.File(direct.directory / "obs.h5") as a,
        h5py.File(replay.directory / "obs.h5", "r+") as b,
    ):
        for k in ("signal/rx_grid", "status/noise_variance", "estimates/cfr"):
            np.testing.assert_array_equal(a[k][:], b[k][:])
        b["members/link_id"][0, 1] = b["members/link_id"][0, 0]
        with pytest.raises(ValueError, match="member ID"):
            validate_stage(b, OBS)
    assert open_truth(truth.directory) == truth
    recipe["groups"] = [[1, 0]]
    reversed_obs = observe(parse_observation(recipe), truth.directory, tmp_path / "reversed")
    with (
        h5py.File(reversed_obs.directory / "obs.h5") as a,
        h5py.File(direct.directory / "obs.h5") as b,
    ):
        np.testing.assert_array_equal(a["signal/rx_grid"][:], b["signal/rx_grid"][:])
        np.testing.assert_array_equal(a["members/link_id"][:], b["members/link_id"][:])

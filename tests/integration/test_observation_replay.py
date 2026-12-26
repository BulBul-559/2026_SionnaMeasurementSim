"""Check identical measurements with and without the clean receive cache."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.cli import main
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_store import checksum, open_obs


def config(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


@pytest.mark.parametrize("signal", ["wifi-he", "wifi-iq-clean", "srs-clean", "pusch-clean"])
def test_replay(tmp_path, monkeypatch, signal):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    wifi = signal.startswith("wifi")
    truth = config("truth-wifi" if wifi else "truth-siso")
    t = simulate(TruthSpec.model_validate(truth), tmp_path / "T")
    spec = config(signal)
    clean = observe(parse_observation(spec), t.directory, tmp_path / "clean")
    before = checksum(clean.directory / "obs.h5")
    spec["impairments"] = [{"kind": "awgn", "snr_db": 18}]
    if "iq" in spec:
        spec["impairments"] = [
            {"kind": "cfo", "hz": 82.1, "phase_rad": 0.01},
            {"kind": "clock", "ppm": 10, "delay_samples": 0.01},
            {"kind": "iq_imbalance", "gain_db": 0.2, "phase_rad": 0.01},
            *spec["impairments"],
            {"kind": "clip", "amplitude": 0.01},
        ]
    spec["trial_id"] = 9
    request = parse_observation(spec)
    direct = observe(request, t.directory, tmp_path / "direct")

    def forbidden(*args, **kwargs):
        raise AssertionError("replay must skip channel synthesis")

    monkeypatch.setattr("sionna_measurement_sim.app.observe.convolve", forbidden)
    monkeypatch.setattr("sionna_measurement_sim.app.observe.channel_at", forbidden)
    p = tmp_path / "replay.yaml"
    p.write_text(yaml.safe_dump(spec))
    dest = tmp_path / "replayed"
    main(
        [
            "observe",
            "--truth",
            str(t.directory),
            "--config",
            str(p),
            "--replay",
            str(clean.directory),
            "--output-dir",
            str(dest),
        ]
    )
    replay = open_obs(dest, t)
    source = json.loads((dest / "manifest.json").read_text())["recipe"]["replay"]
    assert source == {"obs_id": clean.obs_id, "manifest_sha256": clean.manifest_sha256}
    assert replay.obs_id != direct.obs_id
    assert checksum(clean.directory / "obs.h5") == before
    with h5py.File(direct.directory / "obs.h5") as a, h5py.File(dest / "obs.h5") as b:
        for group in ("estimates", "status", "signal", "resources", "index"):
            for name in a[group]:
                np.testing.assert_array_equal(a[group][name][()], b[group][name][()])
    with pytest.raises(ValueError, match="clean receive"):
        observe(request, t.directory, tmp_path / "duplicate_noise", replay=direct.directory)
    with pytest.raises(ValueError, match="mismatch"):
        observe(
            request.model_copy(update={"tx_power_dbm": 3}),
            t.directory,
            tmp_path / "mismatch",
            replay=clean.directory,
        )
    assert not (tmp_path / "mismatch").exists()

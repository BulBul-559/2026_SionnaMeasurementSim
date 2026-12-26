"""The same physical experiment must survive arbitrary receive-frame boundaries."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.cli import main
from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io import channel_source, observation_stream
from sionna_measurement_sim.io.stage_store import open_truth


def recipe(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


def compare(a, b, *, measurements_only=False):
    if not measurements_only:
        assert a.obs_id == b.obs_id
    with h5py.File(a.directory / "obs.h5") as x, h5py.File(b.directory / "obs.h5") as y:
        first = []
        second = []
        x.visit(first.append)
        y.visit(second.append)
        assert first == second
        for key in first:
            if measurements_only and key.startswith("meta/"):
                continue
            if isinstance(x[key], h5py.Dataset):
                assert dict(x[key].attrs) == dict(y[key].attrs)
                np.testing.assert_array_equal(x[key][()], y[key][()], err_msg=key)


@pytest.mark.parametrize(
    "name", ["srs-clean", "srs-joint", "pusch-clean", "pusch-joint", "wifi-he", "wifi-iq-clean"]
)
def test_blocked_direct_replay_and_scoring(tmp_path, monkeypatch, name):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    wifi = name.startswith("wifi")
    spec = recipe("truth-wifi" if wifi else "truth")
    spec.update(snapshots=2, sampling_hz=1000)
    spec["input"].update(max_bs=2, max_ue=2)
    if name == "pusch-clean":
        spec.pop("bs")
    truth = simulate(TruthSpec.model_validate(spec), tmp_path / "T")
    cfg = recipe(name)
    cfg["save_rx"] = True
    clean = observe(parse_observation(cfg), truth.directory, tmp_path / "clean", block_frames=3)
    cfg["impairments"] = [{"kind": "awgn", "snr_db": 15}]
    if cfg.get("iq"):
        cfg["impairments"] += [{"kind": "clock", "ppm": 7.0}, {"kind": "cfo", "hz": 150}]
    req = parse_observation(cfg)
    all_frames = observe(req, truth.directory, tmp_path / "whole", block_frames=50)
    reads = []
    original = channel_source._read_rows

    def record(ds, rows, *args, **kwargs):
        assert rows is not None
        reads.append(len(rows))
        return original(ds, rows, *args, **kwargs)

    monkeypatch.setattr(channel_source, "_read_rows", record)
    split = observe(req, truth.directory, tmp_path / "split", block_frames=1)
    assert len(reads) >= 4 and max(reads) == 1
    compare(all_frames, split)
    reads.clear()
    replay = observe(
        req, truth.directory, tmp_path / "replay", block_frames=3, replay=clean.directory
    )
    assert not reads
    compare(all_frames, replay, measurements_only=True)
    one = evaluate(truth.directory, split.directory, tmp_path / "C", block_frames=1)
    assert max(reads) == 1
    assert one == evaluate(truth.directory, split.directory, tmp_path / "D", block_frames=3)
    assert one == evaluate(truth.directory, split.directory, tmp_path / "E", block_frames=100)
    assert one["received_frames"] == (4 if "joint" in name else 8)
    assert one["total"] == 8
    assert open_truth(truth.directory) == truth


def test_iq_span_across_record_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = recipe("truth-wifi")
    spec["rt"] = {"max_depth": 0}
    spec["input"].update(max_bs=2)
    truth = simulate(TruthSpec.model_validate(spec), tmp_path / "T")
    cfg = recipe("wifi-iq-clean")
    cfg["impairments"] = [{"kind": "awgn", "snr_db": 20}, {"kind": "clock", "ppm": 7.0}]
    obs = parse_observation(cfg)
    full = observe(obs, truth.directory, tmp_path / "full")
    split = observe(obs, truth.directory, tmp_path / "split", block_frames=1)
    compare(full, split)
    with h5py.File(split.directory / "obs.h5") as f:
        low = f["sampling/record_bounds"][:, 0]
        assert low.min() < 0 and low.max() == 0
        np.testing.assert_array_equal(f["sampling/window_offset"][:], low)


def test_bad_frame_limit_never_creates_outputs(tmp_path):
    for value in [True, -1, 0, 1.5]:
        with pytest.raises(ValueError, match="block_frames"):
            observe(
                parse_observation(recipe("srs-clean")),
                tmp_path / "missing",
                tmp_path / "O",
                block_frames=value,
            )
        with pytest.raises(ValueError, match="block_frames"):
            evaluate(tmp_path / "missing", tmp_path / "O", tmp_path / "C", block_frames=value)
    assert not list(tmp_path.iterdir())


def test_interrupted_writer_and_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    source = simulate(TruthSpec.model_validate(recipe("truth")), tmp_path / "T")
    parent = source.directory
    spec = parse_observation(recipe("srs-clean"))
    target = tmp_path / "out"
    actual = observation_stream.publish_blocks

    def sabotage(directory, first, remaining, count, **kwargs):
        block = next(remaining)
        block.fields["index/observation_id"][0] = 0
        return actual(directory, first, iter((block,)), count, **kwargs)

    with monkeypatch.context() as m:
        m.setattr("sionna_measurement_sim.app.observe.publish_blocks", sabotage)
        with pytest.raises(ValueError, match="out-of-order"):
            observe(spec, parent, target, block_frames=1)
    assert not target.exists()
    assert open_truth(parent) == source
    args = ["--truth", str(parent), "--block-frames", "1"]
    assert (
        main(
            [
                "observe",
                "--config",
                "config/stages/srs-clean.yaml",
                "--output-dir",
                str(target),
                *args,
            ]
        )
        == 0
    )
    assert main(["evaluate", "--obs", str(target), "--output-dir", str(tmp_path / "C"), *args]) == 0
    assert json.loads((tmp_path / "C/metrics.json").read_bytes())["received_frames"] == 4

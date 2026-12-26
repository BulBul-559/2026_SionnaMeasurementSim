"""Recover complete receive frames, including two-member and waveform plans."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import sionna_measurement_sim.app.observe as stage
from sionna_measurement_sim.app.cli import main
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io import observation_checkpoint as ck


def read(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


def _truth(base, wifi=False, siso=False):
    config = read("truth-wifi" if wifi else "truth")
    config.update(snapshots=3, sampling_hz=1000)
    config["input"].update(max_ue=2, max_bs=1)
    if siso:
        config.pop("bs", None)
    return simulate(TruthSpec.model_validate(config), base / "T").directory


def _equal(a, b):
    assert a.obs_id == b.obs_id
    with h5py.File(a.directory / "obs.h5") as f, h5py.File(b.directory / "obs.h5") as g:
        names = []
        other = []
        f.visit(names.append)
        g.visit(other.append)
        assert names == other
        for k in names:
            if isinstance(f[k], h5py.Dataset):
                assert dict(f[k].attrs) == dict(g[k].attrs)
                np.testing.assert_array_equal(f[k][()], g[k][()], err_msg=k)


@pytest.mark.parametrize("name", ["srs-20", "srs-joint", "wifi-iq-clean"])
def test_interruption_and_partial_repair(tmp_path, monkeypatch, name):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    root = tmp_path
    t = _truth(root, wifi=name.startswith("wifi"))
    cfg = read(name)
    cfg.update(save_rx=True, impairments=[dict(kind="awgn", snr_db=15)])
    spec = parse_observation(cfg)
    normal = stage.observe(spec, t, root / "normal")
    work = root / "work"
    out = root / "O"
    original = stage._block
    calls = []

    def compute(*args):
        start = args[4].start
        calls.append(start)
        if start == 2 and fail:
            raise RuntimeError("interrupted")
        return original(*args)

    monkeypatch.setattr(stage, "_block", compute)
    fail = True

    def run(directory):
        return stage.observe(spec, t, directory, work_dir=work, block_frames=1)

    with pytest.raises(RuntimeError, match="interrupted"):
        run(out)
    assert not out.exists() and calls == [0, 1, 2]
    attempts = sorted(work.rglob("frames.npz"))
    assert len(attempts) == 2
    before = [p.stat().st_mtime_ns for p in attempts]
    fail = False
    calls.clear()
    _equal(normal, run(out))
    assert calls[0] == 2 and [p.stat().st_mtime_ns for p in attempts] == before
    calls.clear()
    attempts[1].write_bytes(b"broken")
    _equal(normal, run(root / "repair"))
    assert calls == [1] and attempts[1].read_bytes() == b"broken"
    calls.clear()
    _equal(normal, run(root / "recovered"))
    assert calls == []
    with pytest.raises(FileExistsError):
        run(out)


def test_identity_lock_and_final_verification(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    t = _truth(tmp_path)
    work = tmp_path / "work"
    req = parse_observation(read("srs-20"))
    original = stage._block
    calls = []

    def compute(*args):
        calls.append(args[4].start)
        return original(*args)

    monkeypatch.setattr(stage, "_block", compute)
    for i, (trial, size) in enumerate(((0, 3), (1, 3), (0, 2), (0, 3))):
        calls.clear()
        stage.observe(
            req.model_copy(update={"trial_id": trial}),
            t,
            tmp_path / str(i),
            block_frames=size,
            work_dir=work,
        )
        assert calls == ([] if i == 3 else list(range(0, 6, size)))
    assert len(list(work.glob("*/plan.json"))) == 3
    output = tmp_path / "abort"
    for bad in (t, t / "x", output, output / "x", tmp_path):
        with pytest.raises(ValueError, match="workspace"):
            stage.observe(req, t, output, work_dir=bad)
    with ck.checkpoint_store(work, output, req, stage.open_truth(t), None, 6, 3):
        with pytest.raises(RuntimeError, match="already active"):
            stage.observe(req, t, output, work_dir=work)
    check = ck.FrameCache.check_plan
    seen = []

    def late(self):
        seen.append(True)
        if len(seen) == 2:
            raise ValueError("source drift")
        check(self)

    monkeypatch.setattr(ck.FrameCache, "check_plan", late)
    with pytest.raises(ValueError, match="source drift"):
        stage.observe(req, t, output, block_frames=3, work_dir=work)
    assert not output.exists()


def test_replay_is_separate_and_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    t = _truth(tmp_path)
    work = tmp_path / "work"
    clean = stage.observe(parse_observation(read("srs-clean")), t, tmp_path / "clean")
    args = [
        "observe",
        "--config",
        "config/stages/srs-20.yaml",
        "--truth",
        str(t),
        "--work-dir",
        str(work),
        "--block-frames",
        "3",
        "--output-dir",
    ]
    assert main([*args, str(tmp_path / "A")]) == 0
    assert main([*args, str(tmp_path / "B"), "--replay", str(clean.directory)]) == 0
    plans = [json.loads(p.read_bytes()) for p in work.glob("*/plan.json")]
    assert {p["replay_manifest"] for p in plans} == {None, clean.manifest_sha256}
    with h5py.File(tmp_path / "A/obs.h5") as a, h5py.File(tmp_path / "B/obs.h5") as b:
        np.testing.assert_array_equal(a["signal/rx_grid"][:], b["signal/rx_grid"][:])


@pytest.mark.parametrize("name", ["pusch-clean", "pusch-joint"])
def test_pusch_in_isolated_worker(tmp_path, monkeypatch, name):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    t = _truth(tmp_path, siso=name == "pusch-clean")
    spec = parse_observation(read(name))
    ref = stage.observe(spec, t, tmp_path / "initial", block_frames=2, work_dir=tmp_path / "work")
    other = stage.observe(spec, t, tmp_path / "resumed", block_frames=2, work_dir=tmp_path / "work")
    _equal(ref, other)
    _equal(ref, stage.observe(spec, t, tmp_path / "whole"))

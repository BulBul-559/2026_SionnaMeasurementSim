"""CPU-only interruption and immutable whole-scene recovery checks."""

import fcntl
import json
import shutil
from pathlib import Path

import h5py
import pytest
import yaml

from sionna_measurement_sim.app import truth_batch as batch
from sionna_measurement_sim.io import stage_store
from sionna_measurement_sim.postprocess.stage_qa import build_truth_qa


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    entries = []
    fixture = Path("tests/fixtures/scenes/test")
    for i, sid in enumerate(("room-a", "room-b"), 1):
        assets = tmp_path / sid
        assets.mkdir()
        for name in ("scene.xml", "scene.obj"):
            shutil.copyfile(fixture / name, assets / name)
        labels = {
            "bs_points": [{"position": [2, 4, 2.4], "label": "BS0"}],
            "ue_points": [{"x": 2, "y": 4, "z": 1.0 + 0.2 * j, "label": f"U{j}"} for j in range(2)],
        }
        (assets / "points.json").write_text(json.dumps(labels))
        spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
        spec["input"].update(
            scene_id=sid,
            scene_file=str(assets / "scene.xml"),
            label_file=str(assets / "points.json"),
            max_ue=i,
        )
        spec["products"] = ["cfr"]
        entries.append({"scene_id": sid, "split": "train", "spec": spec})
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps({"scenes": entries}))
    return path, tmp_path / "runs"


def _entries(plan):
    scenes = json.loads(plan.read_bytes())["scenes"]
    return [(plan.parent / item["truth_dir"]).resolve() for item in scenes]


def _record_calls(monkeypatch):
    original = batch.simulate
    called = []

    def track(spec, *args, **kwargs):
        called.append(spec.input.scene_id)
        return original(spec, *args, **kwargs)

    monkeypatch.setattr(batch, "simulate", track)
    return called


def test_interrupt_second_resume_and_publish_qa(jobs, tmp_path, monkeypatch):
    source, root = jobs
    original = batch.simulate

    def interrupt(spec, *args, **kwargs):
        if spec.input.scene_id == "room-b":
            raise KeyboardInterrupt
        return original(spec, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(batch, "simulate", interrupt)
        with pytest.raises(KeyboardInterrupt):
            batch.run_truth_batch(*jobs)
    assert not (root / "plans").exists()
    marker = root / "pending-scenes.json"
    before_request = marker.read_bytes()
    (first,) = (root / "scenes").glob("*/t-*/manifest.json")
    before = stage_store.checksum(first)
    cfg = json.loads(source.read_bytes())
    saved = source.read_bytes()
    cfg["scenes"][1]["spec"]["seed"] += 1
    source.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="unfinished whole-scene solve plan"):
        batch.run_truth_batch(*jobs)
    assert marker.read_bytes() == before_request and stage_store.checksum(first) == before
    source.write_bytes(saved)
    called = _record_calls(monkeypatch)
    plan = batch.run_truth_batch(source, root)
    assert called == ["room-b"]
    assert not marker.exists()
    assert _entries(plan)[0] == first.parent
    assert before == stage_store.checksum(first)
    assert build_truth_qa(plan, tmp_path / "qa")["links"] == 3
    assert batch.run_truth_batch(*jobs) == plan
    assert called == ["room-b"]


def test_recompute_only_bad_or_missing_and_changed_recipe(jobs, monkeypatch):
    source, root = jobs
    original = batch.run_truth_batch(*jobs)
    old = original.read_bytes()
    a, b = _entries(original)
    called = _record_calls(monkeypatch)
    (a / "truth.h5").write_bytes(b"short")
    repaired = batch.run_truth_batch(*jobs)
    new_a, unchanged = _entries(repaired)
    assert called == ["room-a"] and new_a != a and unchanged == b
    assert (a / "truth.h5").read_bytes() == b"short" and original.read_bytes() == old
    (b / "manifest.json").unlink()
    replaced = batch.run_truth_batch(*jobs)
    left, right = _entries(replaced)
    assert left == new_a and right != b and called == ["room-a", "room-b"]
    cfg = json.loads(source.read_text())
    cfg["scenes"][1]["spec"]["seed"] += 1
    source.write_text(json.dumps(cfg))
    revised = batch.run_truth_batch(*jobs)
    assert _entries(revised)[0] == left and _entries(revised)[1] != right
    assert called == ["room-a", "room-b", "room-b"]
    assert replaced.exists() and original.exists()


def test_interrupted_whole_scene_batch_keeps_groups_but_allows_dispatch_order(jobs, monkeypatch):
    source, root = jobs
    cfg = json.loads(source.read_bytes())

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(batch, "_acquire", interrupt)
        with pytest.raises(KeyboardInterrupt):
            batch.run_truth_batch(*jobs)
    marker = root / "pending-scenes.json"
    before = marker.read_bytes()
    source.write_text(json.dumps({"scenes": cfg["scenes"][:1]}))
    with pytest.raises(ValueError, match="unfinished whole-scene"):
        batch.run_truth_batch(*jobs)
    assert marker.read_bytes() == before
    cfg["scenes"].reverse()
    source.write_text(json.dumps(cfg))
    plan = batch.run_truth_batch(*jobs)
    assert not marker.exists()
    assert [r["scene_id"] for r in json.loads(plan.read_bytes())["scenes"]] == ["room-b", "room-a"]


def test_changed_pending_plan_cannot_be_published(jobs, monkeypatch):
    _, root = jobs
    marker = root / "pending-scenes.json"
    original = batch.write_record

    def corrupt_request(path, record):
        original(path, record)
        marker.write_bytes(b"{}")

    monkeypatch.setattr(batch, "write_record", corrupt_request)
    with pytest.raises(ValueError, match="unfinished whole-scene"):
        batch.run_truth_batch(*jobs)
    assert not list((root / "plans").glob("*/plan.json"))
    assert marker.read_bytes() == b"{}"


def test_plan_write_failure_never_visible(jobs, monkeypatch):
    source, root = jobs

    def fail(path, record):
        path.write_bytes(b"{")
        raise OSError("injected disk failure")

    with monkeypatch.context() as patch:
        patch.setattr(batch, "write_record", fail)
        with pytest.raises(OSError, match="disk failure"):
            batch.run_truth_batch(source, root)
    assert not list((root / "plans").glob("*/plan.json"))
    called = _record_calls(monkeypatch)
    plan = batch.run_truth_batch(*jobs)
    assert not called and len(_entries(plan)) == 2
    plan.write_bytes(b"{")
    replacement = batch.run_truth_batch(*jobs)
    assert replacement != plan and len(_entries(replacement)) == 2
    assert not called and plan.read_bytes() == b"{"


def test_producer_and_input_fingerprints(jobs, monkeypatch):
    source, _ = jobs
    plan = batch.run_truth_batch(*jobs)
    first, second = _entries(plan)
    called = _record_calls(monkeypatch)
    for name in ("scene.obj", "scene.xml", "points.json"):
        with (source.parent / "room-b" / name).open("ab") as f:
            f.write(b"\n")
        new_plan = batch.run_truth_batch(*jobs)
        left, right = _entries(new_plan)
        assert left == first and right != second
        second = right
    assert called == ["room-b"] * 3
    producer = batch.producer

    def changed(stage):
        return dict(producer(stage), source_sha256="1" * 64)

    monkeypatch.setattr(stage_store, "producer", changed)
    monkeypatch.setattr(batch, "producer", changed)
    final = batch.run_truth_batch(*jobs)
    assert called[-2:] == ["room-a", "room-b"] and len(called) == 5
    assert final != plan and plan.exists()


def test_concurrent_lock(jobs):
    _, root = jobs
    root.mkdir()
    with (root / ".truth_batch.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already active"):
            batch.run_truth_batch(*jobs)
    assert not (root / "scenes").exists()


@pytest.mark.parametrize("mode", ["duplicate", "split", "wrong_id", "empty"])
def test_reject_inconsistent_or_empty_before_rt(jobs, mode):
    source, root = jobs
    cfg = json.loads(source.read_text())
    a, b = cfg["scenes"]
    if mode == "split":
        b["split"] = "test"
    elif mode == "duplicate":
        cfg["scenes"][1] = a
    elif mode == "wrong_id":
        b["scene_id"] = "unknown"
    else:
        cfg["scenes"] = []
    source.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        batch.run_truth_batch(*jobs)
    assert not (root / "scenes").exists()


def test_plan_changed_during_batch(jobs, monkeypatch):
    source, root = jobs
    original = batch.simulate

    def modify(*args, **kwargs):
        ref = original(*args, **kwargs)
        source.write_bytes(source.read_bytes() + b"\n")
        return ref

    monkeypatch.setattr(batch, "simulate", modify)
    with pytest.raises(ValueError, match="changed during"):
        batch.run_truth_batch(*jobs)
    assert not (root / "plans").exists()


def test_reject_resealed_wrong_endpoint_even_at_same_count(jobs, monkeypatch):
    _, root = jobs
    original = batch.simulate

    def corrupt(*args, **kwargs):
        ref = original(*args, **kwargs)
        path = ref.directory / "truth.h5"
        with h5py.File(path, "r+") as f:
            f["links/tx_id"][0] = 8
            f["links/link_id"][0] = 8 << 32
        manifest = ref.directory / "manifest.json"
        record = json.loads(manifest.read_bytes())
        record["file"]["sha256"] = stage_store.checksum(path)
        manifest.write_text(json.dumps(record))
        return stage_store.open_truth(ref.directory)

    monkeypatch.setattr(batch, "simulate", corrupt)
    with pytest.raises(ValueError, match="endpoint coverage"):
        batch.run_truth_batch(*jobs)
    assert not list((root / "scenes").glob("*/t-*"))
    assert not (root / "plans").exists()


def test_mixed_axes_cannot_publish_qa(jobs):
    source, root = jobs
    cfg = json.loads(source.read_bytes())
    cfg["scenes"][1]["spec"]["grid"]["carrier_hz"] += 1
    source.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="incompatible axes"):
        batch.run_truth_batch(*jobs)
    assert not (root / "plans").exists()


def test_cli_returns_pinned_plan(jobs, monkeypatch, capsys):
    import sys

    source, root = jobs
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "truth_batch",
            "--plan",
            str(source),
            "--work-dir",
            str(root),
            "--device",
            "cpu",
        ],
    )
    batch.main()
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    path = Path(result["plan"])
    assert result["sha256"] == stage_store.checksum(path)
    assert len(_entries(path)) == 2

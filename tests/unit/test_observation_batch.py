"""Failure injection for immutable multi-scene observation batches. No ray tracer."""

import fcntl
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from test_stage_alignment import _truth

from sionna_measurement_sim.app import observation_batch as batch
from sionna_measurement_sim.io import observation_checkpoint, stage_store
from sionna_measurement_sim.io.stage_store import checksum, digest, publish_truth


def _recipe(trial=1, ids=None, **extra):
    request = {
        "spec": {
            "protocol": "nr_srs",
            "spacing_hz": 30000,
            "num_prb": 3,
            "trial_id": trial,
            "save_rx": True,
            "impairments": [{"kind": "awgn", "snr_db": 20}],
            **extra,
        }
    }
    if ids is not None:
        request["selected_observation_ids"] = ids
    return request


def _write(path, record):
    path.write_text(json.dumps(record))
    return path


def _setup(tmp, requests=None, *, scenes=1, duplicated=False, inputs=True, cir=False):
    plan = tmp / "A" / "plan.json"
    entries = []
    for index, name in enumerate(("left", "right")[:scenes]):
        truth = _truth()
        fields = truth.fields
        fields["links/scene_id"] = np.repeat(name, len(fields["links/link_id"]))
        if cir:
            values = fields["channel/cfr"][..., :1].copy()
            fields["channel/cir/coefficients"] = values
            fields["channel/cir/delays_s"] = np.zeros(values.shape)
            fields["channel/cir/valid"] = np.ones(values.shape, bool)
            truth = replace(truth, products=("cfr", "cir"))
        truth.recipe["spec"] = {"input": {"scene_id": name}}
        if inputs:
            truth.recipe["inputs"] = {name + ".xml": digest("same" if duplicated else name)}
        ref = publish_truth(plan.parent / name, truth)
        entries.append(
            {
                "scene_id": name,
                "split": ("train", "test")[index],
                "truth_dir": name,
                "expected_links": 8,
                "manifest_sha256": ref.manifest_sha256,
            }
        )
    _write(plan, {"scenes": entries})
    recipes = _write(
        tmp / "recipes.json", {"recipes": requests if requests is not None else [_recipe()]}
    )
    return plan, recipes, tmp / "B"


def _run(args, block=32):
    return batch.run_observation_batch(*args, plan_sha256=checksum(args[0]), block_frames=block)


def _snapshot(root):
    return {str(p.relative_to(root)): checksum(p) for p in root.rglob("*") if p.is_file()}


def _track(monkeypatch):
    compute = batch._compute
    calls = []

    def spy(spec, truth, *args):
        calls.append((truth.directory.name, spec["trial_id"]))
        return compute(spec, truth, *args)

    monkeypatch.setattr(batch, "_compute", spy)
    return calls


def test_interrupt_resume_and_immutable_history(tmp_path, monkeypatch):
    args = _setup(tmp_path, [_recipe(1), _recipe(2)], scenes=2)
    plan, source, root = args
    initial = _snapshot(plan.parent)
    compute = batch._compute

    def cancel(spec, truth, *rest):
        if truth.directory.name == "right" and spec["trial_id"] == 2:
            raise KeyboardInterrupt
        return compute(spec, truth, *rest)

    with monkeypatch.context() as m:
        m.setattr(batch, "_compute", cancel)
        with pytest.raises(KeyboardInterrupt):
            _run(args)
    assert not list(root.rglob("index.json"))
    manifests = {p: checksum(p) for p in root.glob("observations/*/o-*/manifest.json")}
    assert len(manifests) == 3
    calls = _track(monkeypatch)
    index, pin = _run(args)
    result = batch.open_observation_batch(index, pin)
    assert [(e.scene_id, e.trial_id) for e in result.entries] == [
        ("left", 1),
        ("left", 2),
        ("right", 1),
        ("right", 2),
    ]
    assert result.plan == plan and result.plan_sha256 == checksum(plan)
    assert _run(args, block=3) == (index, pin)
    assert calls == [("right", 2)]
    assert all(checksum(p) == sha for p, sha in manifests.items())
    assert _snapshot(plan.parent) == initial
    _write(source, {"recipes": [_recipe(1), _recipe(3)]})
    revised = _run(args)
    assert revised != (index, pin)
    assert calls[1:] == [("left", 3), ("right", 3)]
    assert batch.open_observation_batch(index, pin) == result


@pytest.mark.parametrize("joint", [False, True])
def test_noncontiguous_crops_share_valid_full_but_not_identity(tmp_path, monkeypatch, joint):
    extra = (
        {"protocol": "nr_srs_joint", "groups": [[45, 9], [14, 6]]}
        if joint
        else {"iq": {"fft_size": 64, "cp_length": 16}}
    )
    selectors = [[7, 2, 0], [0, 7, 2], None]
    args = _setup(tmp_path, [_recipe(8, ids, **extra) for ids in selectors], cir=not joint)
    calls = _track(monkeypatch)
    result = batch.open_observation_batch(*_run(args, block=2))
    assert calls == [("left", 8)]
    assert len({e.recipe_id for e in result.entries}) == 3
    assert len({e.obs.obs_id for e in result.entries}) == 3
    full = result.entries[-1]
    with h5py.File(full.obs.directory / "obs.h5") as reference:
        for entry, ids in zip(result.entries[:2], selectors[:2], strict=True):
            assert entry.selected_observation_ids == tuple(ids)
            with h5py.File(entry.obs.directory / "obs.h5") as o:
                for key in (
                    "index/observation_id",
                    "index/snapshot_id",
                    "signal/rx_grid",
                    "estimates/cfr",
                    "members/link_id" if joint else "signal/rx_iq",
                ):
                    np.testing.assert_array_equal(o[key][:], reference[key][:][ids])


def test_relocation_read_only_and_old_version(tmp_path, monkeypatch):
    base = tmp_path / "original"
    args = _setup(base, [_recipe(2, [1, 6])])
    path, pin = _run(args)
    content = json.loads(path.read_bytes())
    assert not Path(content["plan"]).is_absolute()
    assert not Path(content["entries"][0]["obs_dir"]).is_absolute()
    args[1].unlink()  # the original job request is not required by readers
    new = tmp_path / "moved"
    base.rename(new)
    index = new / path.relative_to(base)
    before = _snapshot(new)

    def forbidden(*args):
        raise AssertionError("reader required the current producer")

    monkeypatch.setattr(batch, "producer", forbidden)
    result = batch.open_observation_batch(index, pin)
    assert result.entries[0].truth.directory == new / "A/left"
    assert result.entries[0].obs.directory.is_relative_to(new)
    code = """
import sys
from sionna_measurement_sim.app.observation_batch import open_observation_batch
assert len(open_observation_batch(*sys.argv[1:]).entries) == 1
forbidden = ("torch", "sionna.", "sionna_measurement_sim.phy", "sionna_measurement_sim.app.observe")
assert not any(k.startswith(forbidden) for k in sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(index), pin], check=True, timeout=60)
    assert _snapshot(new) == before


def test_recompute_wrong_receipt_damaged_and_missing_only(tmp_path, monkeypatch):
    args = _setup(tmp_path, [_recipe(1), _recipe(2)])
    old = _run(args)
    before = batch.open_observation_batch(*old)
    a, b = (entry.obs for entry in before.entries)
    (a.directory / "obs.h5").write_bytes(b"short")
    # A locally valid O for the same T and different trial must not qualify.
    shutil.copytree(b.directory, a.directory.parent / b.directory.name)
    with pytest.raises(ValueError, match="checksum"):
        batch.open_observation_batch(*old)
    calls = _track(monkeypatch)
    restored = batch.open_observation_batch(*_run(args))
    assert calls == [("left", 1)]
    assert restored.entries[0].obs.directory != a.directory
    assert restored.entries[1].obs == b
    assert (a.directory / "obs.h5").read_bytes() == b"short"
    (b.directory / "manifest.json").unlink()
    fixed = batch.open_observation_batch(*_run(args))
    assert calls == [("left", 1), ("left", 2)]
    assert fixed.entries[1].obs.directory != b.directory


def test_history_does_not_satisfy_new_producer(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    old = _run(args)
    calls = _track(monkeypatch)
    original = batch.producer

    def changed(stage):
        value = original(stage)
        if stage == "obs":
            value["source_sha256"] = "a" * 64
        return value

    for module in (stage_store, observation_checkpoint, batch):
        monkeypatch.setattr(module, "producer", changed)
    fresh = _run(args)
    assert calls == [("left", 1)]
    assert fresh != old
    left, right = (batch.open_observation_batch(*key).entries[0] for key in (old, fresh))
    assert left.truth == right.truth and left.obs.obs_id != right.obs.obs_id


def test_lock_and_final_index_failure(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    work = args[-1]
    work.mkdir()
    with (work / ".observation_batch.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already active"):
            _run(args)

    def interrupt(path, record):
        path.write_bytes(b"{")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(batch, "write_record", interrupt)
        with pytest.raises(OSError, match="disk full"):
            _run(args)
    assert not list(work.rglob("index.json"))
    calls = _track(monkeypatch)
    index, _ = _run(args)
    index.write_bytes(b"{")
    recovered = _run(args)
    assert index.read_bytes() == b"{" and recovered[0] != index
    assert not calls
    batch.open_observation_batch(*recovered)


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "repeat",
        "swap",
        "recipe",
        "selection",
        "schema",
        "split",
        "producer",
        "plan",
        "absolute",
        "sha",
    ],
)
def test_reject_false_coverage(tmp_path, kind):
    args = _setup(tmp_path, [_recipe(2), _recipe(2, [1, 6])])
    index, pin = _run(args)
    record = json.loads(index.read_bytes())
    rows = record["entries"]
    if kind == "missing":
        rows.pop()
    elif kind == "repeat":
        rows[1] = rows[0]
    elif kind == "swap":
        rows.reverse()
    elif kind == "recipe":
        record["recipes"][1]["spec"]["trial_id"] += 1
        record["recipes_sha256"] = digest(record["recipes"])
    elif kind == "selection":
        record["recipes"][1]["selected_observation_ids"].reverse()
        record["recipes_sha256"] = digest(record["recipes"])
    elif kind == "schema":
        record["schema"] = "future"
    elif kind == "split":
        rows[0]["split"] = "test"
    elif kind == "producer":
        record["producer"]["source_sha256"] = "b" * 64
    elif kind == "plan":
        args[0].write_bytes(args[0].read_bytes() + b" ")
    elif kind == "absolute":
        rows[0]["obs_dir"] = str((index.parent / rows[0]["obs_dir"]).resolve())
    _write(index, record)
    with pytest.raises(ValueError):
        batch.open_observation_batch(index, pin if kind == "sha" else checksum(index))


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "identity",
        "links",
        "source",
        "missing_inputs",
        "bad_pin",
        "parent_workspace",
    ],
)
def test_preflight_rejects_wrong_a_and_cross_split_sources(tmp_path, kind):
    plan, recipes, root = _setup(
        tmp_path,
        scenes=2,
        duplicated=kind == "source",
        inputs=kind != "missing_inputs",
    )
    data = json.loads(plan.read_bytes())
    if kind == "duplicate":
        data["scenes"][1]["scene_id"] = "left"
    if kind == "identity":
        data["scenes"][1]["scene_id"] = "not-right"
    if kind == "links":
        data["scenes"][1]["expected_links"] += 1
    if kind == "parent_workspace":
        root = plan.parent / "left" / "B"
    _write(plan, data)
    with pytest.raises(ValueError):
        batch.run_observation_batch(
            plan, recipes, root, plan_sha256="a" * 64 if kind == "bad_pin" else checksum(plan)
        )
    assert not (root / "observations").exists()
    if kind == "parent_workspace":
        assert not root.exists()


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_recipe(), _recipe()],
        [_recipe(ids=[])],
        [_recipe(ids=[False])],
        [_recipe(ids=[2, 2])],
        [_recipe(ids=[16])],
        [_recipe(ids=[-1])],
        [_recipe(iq={"fft_size": 64, "cp_length": 16})],
        [{"spec": {}, "replay": "unknown"}],
    ],
)
def test_reject_unplanned_recipe_or_selection(tmp_path, rows):
    args = _setup(tmp_path, rows)
    with pytest.raises(ValueError):
        _run(args)
    assert not list(args[-1].rglob("obs.h5"))


@pytest.mark.parametrize("which", ["plan", "recipes"])
def test_mutating_input_aborts_final_index(tmp_path, monkeypatch, which):
    args = _setup(tmp_path)
    compute = batch._compute
    changed = args[0 if which == "plan" else 1]

    def perturb(*params):
        ref = compute(*params)
        changed.write_bytes(changed.read_bytes() + b" ")
        return ref

    monkeypatch.setattr(batch, "_compute", perturb)
    with pytest.raises(ValueError, match="digest mismatch|changed during batch"):
        _run(args)
    assert not list(args[-1].rglob("index.json"))


def test_frozen_pusch_does_not_add_future_defaults():
    row = {"spec": {"protocol": "nr_pusch", "num_prb": 4, "trial_id": 0}}
    assert batch._recipes([row], frozen=True) == {digest(row): row}
    assert "receiver_noise" in next(iter(batch._recipes([row]).values()))["spec"]


def test_command_line_and_frozen_index(tmp_path):
    plan, config, root = _setup(tmp_path)
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "sionna_measurement_sim.app.observation_batch",
            "--plan",
            str(plan),
            "--plan-sha256",
            checksum(plan),
            "--recipes",
            str(config),
            "--work-dir",
            str(root),
            "--block-frames",
            "4",
        ],
        check=True,
        timeout=90,
        capture_output=True,
        text=True,
    )
    line = json.loads(process.stdout)
    result = batch.open_observation_batch(Path(line["index"]), line["sha256"])
    assert result.plan == plan and len(result.entries) == 1


def test_late_aggregate_write_revalidates_each_o(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    write = batch.write_record

    def corrupt(path, record):
        write(path, record)
        target = next(args[-1].glob("observations/*/o-*/obs.h5"))
        with target.open("ab") as f:
            f.write(b"late corruption")

    monkeypatch.setattr(batch, "write_record", corrupt)
    with pytest.raises(ValueError, match="checksum"):
        _run(args)
    assert not list(args[-1].rglob("index.json"))


def test_work_directory_cannot_modify_a_plan(tmp_path):
    original, config, _ = _setup(tmp_path)
    plan = original.parent / "plans/version/plan.json"
    plan.parent.mkdir(parents=True)
    record = json.loads(original.read_bytes())
    record["scenes"][0]["truth_dir"] = "../../left"
    _write(plan, record)
    with pytest.raises(ValueError, match="published A plan"):
        _run((plan, config, plan.parent / "B"))
    assert list(plan.parent.iterdir()) == [plan]


def test_pusch_selection_preserves_receiver_prior_and_bits(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = {"protocol": "nr_pusch", "num_prb": 4, "receiver_noise": "injected"}
    ids = [8, 0, 2]
    args = _setup(tmp_path, [_recipe(**spec), _recipe(ids=ids, **spec)], cir=True)
    full, selection = batch.open_observation_batch(*_run(args)).entries
    with (
        h5py.File(full.obs.directory / "obs.h5") as a,
        h5py.File(selection.obs.directory / "obs.h5") as b,
    ):
        for name in ("status/receiver_noise_variance", "estimates/decoded_bits", "status/decoding"):
            np.testing.assert_array_equal(a[name][:][ids], b[name][:])
        assert np.ptp(b["status/receiver_noise_variance"][:]) > 0

"""Real CPU checks for TX-major assembly, partition identity and recovery."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app import truth_batch as batch
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.app.truth_shards import run_truth_shards
from sionna_measurement_sim.config.stages import TruthSpec
from sionna_measurement_sim.io import stage_shards, stage_store


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
    labels = tmp_path / "points.json"
    labels.write_text(
        json.dumps(
            {
                "bs_points": [
                    {"position": [2 + j * 0.4, 4, 2.4], "label": f"B{j}"} for j in range(2)
                ],
                "ue_points": [
                    {"position": [2 + j * 0.1, 4, 1.1 + j * 0.1], "label": f"U{j}"}
                    for j in range(3)
                ],
            }
        )
    )
    spec["input"].update(max_bs=2, max_ue=3, label_file=str(labels))
    spec["rt"]["max_depth"] = 0
    spec["products"] = ["cfr", "cir", "paths", "labels"]
    config = tmp_path / "case.yaml"
    config.write_text(yaml.safe_dump(spec))
    return config, tmp_path / "work", tmp_path / "out"


def _manifest(ref):
    return json.loads((ref.directory / "manifest.json").read_bytes())


@pytest.mark.parametrize("direction", ["uplink", "downlink"])
def test_uneven_land_in_global_order(setup, direction):
    config, work, out = setup
    spec = yaml.safe_load(config.read_bytes())
    spec["direction"] = direction
    config.write_text(yaml.safe_dump(spec))
    full = simulate(TruthSpec.model_validate(spec), out.parent / "whole")
    merged = run_truth_shards(*setup, 2)
    assert full.truth_id != merged.truth_id
    parts = _manifest(merged)["recipe"]["sharding"]["parts"]
    assert [p["ue_indices"] for p in parts] == [[0, 1], [2]]
    assert len({p["manifest_sha256"] for p in parts}) == 2
    with h5py.File(full.directory / "truth.h5") as a, h5py.File(out / "truth.h5") as b:
        names = []
        a.visititems(
            lambda name, item: names.append(name) if isinstance(item, h5py.Dataset) else None
        )
        for name in names:
            if name.startswith("meta/"):
                continue
            if a[name].dtype.kind in "fc":
                np.testing.assert_allclose(
                    a[name][()], b[name][()], rtol=2e-5, atol=1e-10, equal_nan=True, err_msg=name
                )
            else:
                np.testing.assert_array_equal(a[name][()], b[name][()], err_msg=name)
    with pytest.raises(FileExistsError):
        run_truth_shards(*setup, 2)
    replay = run_truth_shards(config, work, out.parent / "second", 2)
    assert replay.truth_id == merged.truth_id
    with pytest.raises(ValueError, match="new work directory"):
        run_truth_shards(config, work, out.parent / "other", 1)
    other = run_truth_shards(config, out.parent / "new-work", out.parent / "other", 1)
    assert other.truth_id != merged.truth_id


def test_interrupted_then_corrupt_checkpoint(setup, monkeypatch):
    config, work, out = setup
    original = batch.simulate
    calls = []

    def run(spec, *args, **kwargs):
        calls.append(spec.ue_indices)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(spec, *args, **kwargs)

    monkeypatch.setattr(batch, "simulate", run)
    with pytest.raises(KeyboardInterrupt):
        run_truth_shards(*setup, 2)
    assert not out.exists()
    (saved,) = work.glob("scenes/*/t-*/truth.h5")
    before = stage_store.checksum(saved)
    result = run_truth_shards(*setup)
    (plan,) = (work / "solve-plan").glob("plan-*.json")
    pinned = _manifest(result)["recipe"]["sharding"]["solve_plan_sha256"]
    assert pinned == stage_store.checksum(plan)
    assert calls == [(0, 1), (2,), (2,)]
    assert before == stage_store.checksum(saved)
    saved.write_bytes(b"bad")
    retry = run_truth_shards(config, work, out.parent / "retry", 2)
    assert calls[3:] == [(0, 1)]
    assert saved.read_bytes() == b"bad"
    assert stage_store.open_truth(out) == result
    assert retry.directory != result.directory


@pytest.mark.parametrize(
    "failure", ["mutated_plan", "changed_shard", "merge_exception", "changed_groups"]
)
def test_fail_closed_during_publication(setup, monkeypatch, failure):
    config, work, out = setup
    original = stage_shards._write

    def fail(*args):
        original(*args)
        if failure == "changed_groups":
            next((work / "solve-plan").glob("*.json")).write_bytes(b"{}")
        elif failure == "mutated_plan":
            config.write_bytes(config.read_bytes() + b"\n")
        elif failure == "changed_shard":
            next(work.glob("scenes/*/t-*/truth.h5")).write_bytes(b"bad")
        else:
            raise OSError("failed write")

    monkeypatch.setattr(stage_shards, "_write", fail)
    with pytest.raises(
        (ValueError, OSError), match="changed during assembly|failed write|solve plan digest"
    ):
        run_truth_shards(*setup, 2)
    assert not out.exists()


@pytest.mark.parametrize("ids", [[0, 0], [], [-1], [3], [1, 0]])
def test_out_of_scope_ids_rejected(setup, ids):
    spec = yaml.safe_load(setup[0].read_bytes())
    with pytest.raises(ValueError, match="ue_indices"):
        TruthSpec.model_validate(dict(spec, ue_indices=ids))


def test_automatic_bs_cannot_be_repointed_between_solves(setup):
    config, work, out = setup
    spec = yaml.safe_load(config.read_bytes())
    spec.update(direction="downlink", bs={"orientation_mode": "look_at_centroid"})
    config.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="fixed BS"):
        run_truth_shards(*setup, 2)
    assert not (work / "scenes").exists() and not out.exists()
    with pytest.raises(ValueError, match="separate"):
        run_truth_shards(config, work, work / "out", 2)
    with pytest.raises(ValueError, match="positive"):
        run_truth_shards(*setup, 0)


@pytest.mark.parametrize("first_has_paths", [False, True])
def test_disjoint_indices_and_ragged_paths(setup, first_has_paths):
    config, work, out = setup
    spec = yaml.safe_load(config.read_bytes())
    labels = Path(spec["input"]["label_file"])
    points = json.loads(labels.read_bytes())
    # One UE is outside the opaque cube. One solve sees no paths at all.
    outside = 2 if first_has_paths else 0
    points["ue_points"][outside]["position"][0] = 8
    labels.write_text(json.dumps(points))
    spec["ue_indices"] = [0, 2]
    config.write_text(yaml.safe_dump(spec))
    run_truth_shards(*setup, 1)
    with h5py.File(out / "truth.h5") as h5:
        np.testing.assert_array_equal(h5["links/tx_id"][:], [0, 0, 2, 2])
        missing = h5["links/tx_id"][:] == outside
        assert not h5["quality/path_count"][:][missing].any()
        assert h5["quality/path_count"][:][~missing].all()
        assert not h5["paths/valid"][:][missing].any()
        assert not h5["channel/cir/valid"][:][:, missing].any()
        assert not h5["channel/cir/coefficients"][:][:, missing].any()
        assert (h5["channel/cir/delays_s"][:][:, missing] == -1).all()
        assert h5["paths/valid"].shape[-1] == h5["channel/cir/valid"].shape[-1] == 1


def test_different_pins_cannot_silently_select_first(setup):
    import shutil

    config, work, out = setup
    run_truth_shards(*setup, 2)
    saved = next(work.glob("scenes/*/t-*"))
    # Same semantic recipe and checksum, a different pinned manifest.
    raw = (saved / "manifest.json").read_bytes() + b" "
    import hashlib

    target = saved.parent / f"t-{hashlib.sha256(raw).hexdigest()}-copy"
    shutil.copytree(saved, target)
    (target / "manifest.json").write_bytes(raw)
    with pytest.raises(ValueError, match="ambiguous valid"):
        run_truth_shards(config, work, out.parent / "conflict", 2)
    assert not (out.parent / "conflict").exists()

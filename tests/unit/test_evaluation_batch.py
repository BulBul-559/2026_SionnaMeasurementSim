"""Exercise the B -> C and B -> training boundaries using actual, analytic SRS records."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_training_view import _plan, _scene

from sionna_measurement_sim.app import evaluation_batch as c
from sionna_measurement_sim.app import training_index
from sionna_measurement_sim.app.observation_batch import (
    open_observation_batch,
    run_observation_batch,
)
from sionna_measurement_sim.io.stage_store import checksum, write_record
from sionna_measurement_sim.training.stage_index import build_batch_index
from sionna_measurement_sim.training.stage_view import TrainingView


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root = tmp_path_factory.mktemp("matrix")
    entries = [_scene(root, name=name, asset=asset)[1] for name, asset in (("a", "a"), ("b", "b"))]
    plan = _plan(root, *entries)
    config = root / "recipes.json"
    recipes = [
        {
            "spec": {
                "protocol": "nr_srs",
                "num_prb": 3,
                "spacing_hz": 30000,
                "interpolation": "linear",
                "trial_id": 4,
                "impairments": [{"kind": "awgn", "snr_db": value}],
            }
        }
        for value in (10, 20)
    ]
    recipes[1]["selected_observation_ids"] = [7, 2, 0]
    write_record(config, {"recipes": recipes})
    index, pin = run_observation_batch(
        plan, config, root / "B", plan_sha256=checksum(plan), block_frames=4
    )
    return index, pin


def test_training_entire_column_and_cli(cohort, tmp_path, monkeypatch, capsys):
    index, pin = cohort
    batch = open_observation_batch(index, pin)
    column = batch.entries[1].recipe_id
    out = tmp_path / "train"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "training_index",
            "--batch",
            str(index),
            "--batch-pin",
            pin,
            "--mode",
            "paired",
            "--recipe-id",
            column,
            "--output",
            str(out),
        ],
    )
    training_index.main()
    sha = json.loads(capsys.readouterr().out.splitlines()[-1])["manifest_sha256"]
    assert checksum(out / "manifest.json") == sha
    meta = json.loads((out / "manifest.json").read_bytes())
    assert meta["coverage"]["scope"] == "verified_matrix"
    assert meta["coverage"]["batch_sha256"] == pin
    assert meta["coverage"]["recipe_ids"] == [column]
    with TrainingView(out, sha, split="train") as view:
        assert len(view) == 6
        ids = view.identities(range(6))
        assert [i["observation_id"] for i in ids] == [7, 2, 0] * 2
        assert [i["scene_id"] for i in ids] == ["a"] * 3 + ["b"] * 3
        assert np.array_equal(view.read([3, 0, 3]).target[0], view.read([3]).target[0])
    for bad in ((), (column, column), ("0" * 64,)):
        with pytest.raises(ValueError, match="recipe"):
            build_batch_index(index, pin, tmp_path / "bad", mode="paired", recipe_ids=bad)
        assert not (tmp_path / "bad").exists()


def test_counts_denominators_drilldown_and_reuse(cohort, tmp_path):
    out = tmp_path / "report"
    cache = tmp_path / "cache"
    report = c.evaluate_batch(*cohort, out, details=True, work_dir=cache, block_frames=1)
    assert json.loads((out / "summary.json").read_bytes()) == report
    assert report["counts"]["observations"] == 4 and report["reused"] == 0
    assert report["counts"]["received_frames"] == 38 and report["counts"]["selected_frames"] == 6
    assert len(report["groups"]) == 2
    page = (out / "index.html").read_text()
    data = json.loads(page.split('id="result">')[1].split("</script>")[0])
    assert data["groups"] == report["groups"] and data["counts"] == report["counts"]
    flat = pq.read_table(out / "scenes.parquet").to_pylist()
    assert len(flat) == len(data["points"]) == 4
    for g in report["groups"]:
        records = [r for r in flat if r["recipe_id"] == g["recipe_id"]]
        assert len(records) == 2
        assert g["received_frames"] == (32 if g["snr_db"] == 10 else 6)
        frames = [
            r
            for row in records
            for r in pq.read_table(out / row["path"] / "details.parquet").to_pylist()
        ]
        for key, stats in g["metrics"].items():
            scored = [r for r in frames if r[key + "_state"] == "scored"]
            ref = sum(r[key + "_reference_energy"] for r in scored)
            err = sum(r[key + "_error_energy"] for r in scored)
            assert stats["reference_energy"] == pytest.approx(ref)
            assert stats["error_energy"] == pytest.approx(err)
            if ref:
                assert stats["nmse"] == pytest.approx(err / ref)
            else:
                assert stats["nmse"] is None
    again = c.evaluate_batch(*cohort, tmp_path / "resumed", work_dir=cache, details=True)
    assert again["reused"] == 4 and again["groups"] == report["groups"]
    assert again["files"] == report["files"]
    damaged = next(cache.glob("*/*/metrics.json"))
    damaged.write_bytes(b"broken")
    recovered = c.evaluate_batch(*cohort, tmp_path / "fixed", work_dir=cache, details=True)
    assert recovered["reused"] == 3 and recovered["groups"] == report["groups"]
    assert damaged.read_bytes() == b"broken"


def test_c_retry_and_no_partial_publication(cohort, tmp_path, monkeypatch):
    out, work = tmp_path / "C", tmp_path / "work"
    original = c._write_verified
    calls = []

    def fail(*args, **kw):
        calls.append(args[1].obs_id)
        if len(calls) == 2:
            raise RuntimeError("interruption")
        return original(*args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(c, "_write_verified", fail)
        with pytest.raises(RuntimeError, match="interruption"):
            c.evaluate_batch(*cohort, out, work_dir=work)
    assert not out.exists()
    report = c.evaluate_batch(*cohort, out, work_dir=work)
    assert report["reused"] == 1


def test_unverified_matrix_rejected_by_both_consumers(cohort, tmp_path):
    index, pin = cohort
    altered = tmp_path / "partial.json"
    matrix = json.loads(index.read_bytes())
    matrix["entries"].pop()
    write_record(altered, matrix)
    for path, sha in ((index, "0" * 64), (altered, pin)):
        with pytest.raises(ValueError):
            c.evaluate_batch(path, sha, tmp_path / "bad")
        with pytest.raises(ValueError):
            build_batch_index(path, sha, tmp_path / "bad", mode="obs")
        assert not (tmp_path / "bad").exists()


def test_writes_inside_input_rejected(cohort):
    entry = open_observation_batch(*cohort).entries[0]
    for parent in (entry.truth.directory, entry.obs.directory, Path(cohort[0]).parent):
        with pytest.raises(ValueError, match="outside|separate"):
            c.evaluate_batch(*cohort, parent / "bad")
        with pytest.raises(ValueError, match="outside|separate"):
            build_batch_index(*cohort, parent / "bad", mode="paired")
        assert not (parent / "bad").exists()


def test_unselected_member_modified_during_training_index_build(tmp_path, monkeypatch):
    from sionna_measurement_sim.training import stage_index

    _, entry = _scene(tmp_path)
    plan = _plan(tmp_path, entry)
    recipes = tmp_path / "conditions.json"
    write_record(
        recipes,
        {
            "recipes": [
                {"spec": {"protocol": "nr_srs", "spacing_hz": 30000, "num_prb": 3, "trial_id": i}}
                for i in (1, 2)
            ]
        },
    )
    index, pin = run_observation_batch(plan, recipes, tmp_path / "B", plan_sha256=checksum(plan))
    batch = open_observation_batch(index, pin)
    unselected = batch.entries[-1].obs.directory / "obs.h5"
    original = stage_index.write_record

    def changed(path, record):
        original(path, record)
        with unselected.open("ab") as f:
            f.write(b"trailing data")

    monkeypatch.setattr(stage_index, "write_record", changed)
    output = tmp_path / "view"
    with pytest.raises(ValueError):
        build_batch_index(index, pin, output, mode="obs", recipe_ids=(batch.entries[0].recipe_id,))
    assert not output.exists()


def test_array_spacing_splits_equal_size_measurements(tmp_path):
    from test_stage_alignment import _truth
    from test_training_view import _entry

    from sionna_measurement_sim.io.stage_store import publish_truth

    _, first = _scene(tmp_path)
    data = _truth()
    data.fields["links/scene_id"] = np.full(8, "other")
    data.fields["devices/rx_spacing_lambda"] = [0.5, 0.75]
    second = publish_truth(tmp_path / "other", data)
    plan = _plan(tmp_path, first, _entry(second, name="other"))
    config = tmp_path / "recipes.json"
    write_record(
        config, {"recipes": [{"spec": {"protocol": "nr_srs", "spacing_hz": 30000, "num_prb": 3}}]}
    )
    index, pin = run_observation_batch(plan, config, tmp_path / "B", plan_sha256=checksum(plan))
    report = c.evaluate_batch(index, pin, tmp_path / "C")
    assert len(report["groups"]) == 2
    assert len({g["axis_sha256"] for g in report["groups"]}) == 2
    with pytest.raises(ValueError, match="incompatible channel axes"):
        build_batch_index(index, pin, tmp_path / "view", mode="obs")


@pytest.fixture(scope="module")
def selection_cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("overlap")
    _, scene = _scene(root)
    config = root / "recipes.json"

    def request(ids=None, *, trial=1, level=10, save=False):
        spec = {
            "protocol": "nr_srs",
            "num_prb": 3,
            "spacing_hz": 30000,
            "trial_id": trial,
            "save_rx": save,
            "impairments": [{"kind": "awgn", "snr_db": level}],
        }
        return {"spec": spec, **({"selected_observation_ids": ids} if ids else {})}

    write_record(
        config,
        {
            "recipes": [
                request(),
                request([7, 2, 0]),
                request([0, 2, 7]),
                request([2, 4]),
                request([5, 4]),
                request([7, 2, 0], trial=2),
                request([2, 3], save=True),
                request([7, 2, 0], level=20),
            ]
        },
    )
    plan = _plan(root, scene)
    matrix = run_observation_batch(plan, config, root / "B", plan_sha256=checksum(plan))
    return matrix, [e.recipe_id for e in open_observation_batch(*matrix).entries]


@pytest.mark.parametrize("choice", [None, (0, 1), (1, 0), (1, 2), (1, 3), (1, 6), (1, 4, 3)])
def test_training_rejects_overlapping_columns(selection_cases, tmp_path, choice):
    matrix, ids = selection_cases
    selected = None if choice is None else tuple(ids[i] for i in choice)
    output = tmp_path / "view"
    with pytest.raises(ValueError, match="overlapping training recipes"):
        build_batch_index(*matrix, output, mode="obs", recipe_ids=selected)
    assert not output.exists()


def test_training_disjoint_crops_and_independent_trials_keep_batch_order(selection_cases, tmp_path):
    matrix, ids = selection_cases
    selected = tuple(ids[i] for i in (7, 5, 4, 1))
    output = tmp_path / "view"
    pin = build_batch_index(*matrix, output, mode="paired", recipe_ids=selected)
    meta = json.loads((output / "manifest.json").read_bytes())
    assert meta["coverage"]["recipe_ids"] == list(reversed(selected))
    with TrainingView(output, pin, split="train") as view:
        assert len(view) == 11
        rows = view.identities(range(len(view)))
        assert [r["observation_id"] for r in rows] == [7, 2, 0, 5, 4, 7, 2, 0, 7, 2, 0]
        x = view.read([0, 5, 8]).cfr
        assert not np.array_equal(x[0], x[1]) and not np.array_equal(x[0], x[2])


@pytest.mark.parametrize("damage", ["manifest", "samples", "row_count"])
def test_corruption_of_training_output_prevents_publication(cohort, tmp_path, monkeypatch, damage):
    from sionna_measurement_sim.training import stage_index

    if damage == "row_count":
        original = stage_index._write

        def wrong_count(writer, meta, *args):
            original(writer, meta, *args)
            meta["blocks"][-1][1] -= 1

        monkeypatch.setattr(stage_index, "_write", wrong_count)
    else:
        original = stage_index.write_record

        def corrupt(path, record):
            original(path, record)
            if damage == "manifest":
                path.write_text(json.dumps({**record, "blocks": []}))
            else:
                with (path.parent / "samples.parquet").open("ab") as f:
                    f.write(b"unexpected bytes")

        monkeypatch.setattr(stage_index, "write_record", corrupt)
    output = tmp_path / "view"
    with pytest.raises(ValueError, match="row group count|before publication"):
        build_batch_index(*cohort, output, mode="paired")
    assert not output.exists() and not list(tmp_path.glob(".view-*"))


@pytest.mark.parametrize("product", ["paths", "labels"])
def test_channel_free_truth_is_publishable_but_not_a_csi_index(tmp_path, product):
    from test_device_witness import _fixture

    from sionna_measurement_sim.domain.stages import TruthData
    from sionna_measurement_sim.io.stage_contract import PRODUCTS, TRUTH_KEYS
    from sionna_measurement_sim.io.stage_store import publish_truth
    from sionna_measurement_sim.training.stage_index import build_index

    data = _fixture()
    keys = (TRUTH_KEYS - {"meta/truth_id"}) | PRODUCTS[product]
    values = {key: data.fields[key] for key in keys}
    truth = publish_truth(tmp_path / "T", TruthData(values, {"fixture": "tiny"}, (product,)))
    plan = _plan(
        tmp_path,
        {
            "scene_id": "fixture",
            "split": "train",
            "expected_links": 2,
            "manifest_sha256": truth.manifest_sha256,
            "truth_dir": truth.directory.name,
        },
    )
    output = tmp_path / "view"
    with pytest.raises(ValueError, match="requires published CFR or CIR"):
        build_index(plan, [], output, mode="truth")
    assert not output.exists()

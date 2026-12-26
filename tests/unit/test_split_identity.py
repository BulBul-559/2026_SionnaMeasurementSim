"""Cross-split leakage checks on CPU. Source files are never needed by readers."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_stage_contract import fixture, srs

from sionna_measurement_sim.app import truth_batch
from sionna_measurement_sim.app.observation_batch import run_observation_batch
from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.io.split_identity import SplitIdentity
from sionna_measurement_sim.io.stage_store import checksum, digest, publish_truth, write_record
from sionna_measurement_sim.postprocess.stage_qa import build_truth_qa
from sionna_measurement_sim.training.stage_index import build_index

_GRID = {"carrier_hz": 3.5e9, "spacing_hz": 30000, "count": 48}


def test_a_resolves_relative_paths_and_linked_directories_before_solver(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs = []
    for i, name in enumerate(("east", "west")):
        room = tmp_path / "assets" / name
        room.mkdir(parents=True)
        # A relative alias for one XML and an absolute path for the other.
        folder = room
        if i == 0:
            folder = Path("alias")
            folder.symlink_to(room, target_is_directory=True)
        (room / "room.xml").write_text('<scene><include filename="nested.xml"/></scene>')
        (room / "nested.xml").write_text(
            '<scene><shape><string name="filename" value="wall.obj"/></shape></scene>'
        )
        (room / "wall.obj").write_text("v 0 0 0")
        labels = room / f"{name}.json"
        write_record(
            labels,
            {
                "bs_points": [{"position": [1, 0, 1.5], "label": "BS0"}],
                "ue_points": [{"x": i, "y": 1, "z": 1, "label": "UE0"}],
            },
        )
        inputs = dict(
            scene_file=str(folder / "room.xml"), label_file=str(folder / labels.name), scene_id=name
        )
        jobs.append(
            dict(scene_id=name, split=("train", "test")[i], spec=dict(input=inputs, grid=_GRID))
        )
    plan = tmp_path / "jobs.json"
    write_record(plan, {"scenes": jobs})

    def forbidden(*args, **kwargs):
        pytest.fail("solver called on overlapping splits")

    monkeypatch.setattr(truth_batch, "simulate", forbidden)
    with pytest.raises(ValueError, match="cross-split copy of scene geometry"):
        truth_batch.run_truth_batch(plan, tmp_path / "A")
    assert not (tmp_path / "A/scenes").exists()
    (room / "wall.obj").write_text("v 1 1 0")
    assert len(truth_batch._prepare(truth_batch.Batch(scenes=jobs))) == 2


def _released(tmp_path, *, different_mesh=False, shared_split=False):
    entries = []
    for i, name in enumerate(("west", "east")):
        prefix = f"/old/archive/{name}/"
        cfg = dict(
            scene_id=name, scene_file=f"source/{name}/scene.xml", label_file=f"{name}/p{i}.json"
        )
        tokens = {
            prefix + "scene.xml": digest("template"),
            prefix + "parts/scene.xml": digest("included"),
            prefix + "parts/a.obj": digest("other" if i and different_mesh else "shared"),
            prefix + "material.xml": digest("common"),
            prefix + f"p{i}.json": digest(name),
        }
        # Match against historical producer paths, even with no original assets available.
        data = fixture()
        data.fields["links/scene_id"] = np.repeat(name, 2)
        data.recipe.update(
            spec=TruthSpec(input=cfg, grid=_GRID).model_dump(mode="json"),
            inputs=tokens,
            gain_normalization="none",
            coefficient_reference="baseband_including_carrier_phase",
        )
        ref = publish_truth(tmp_path / name, data)
        entries.append(
            dict(
                scene_id=name,
                split="train" if shared_split or not i else "test",
                expected_links=2,
                truth_dir=name,
                manifest_sha256=ref.manifest_sha256,
            )
        )
    plan = tmp_path / "plan.json"
    write_record(plan, {"scenes": entries})
    return plan


@pytest.mark.parametrize("reader", ["obs", "qa", "training"])
def test_readers_reject_changed_labels_on_relocated_geometry(tmp_path, reader):
    plan = _released(tmp_path)
    recipes = tmp_path / "recipes.json"
    write_record(recipes, {"recipes": [{"spec": srs().model_dump(mode="json")}]})
    output = tmp_path / "target"
    with pytest.raises(ValueError, match="cross-split copy of scene geometry"):
        if reader == "obs":
            run_observation_batch(plan, recipes, output, plan_sha256=checksum(plan))
        elif reader == "qa":
            build_truth_qa(plan, output)
        else:
            build_index(plan, [], output, mode="truth")
    assert not (output / "observations").exists()
    assert not (output / "manifest.json").exists()
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize("options", [{"different_mesh": True}, {"shared_split": True}])
def test_common_template_or_same_split_allowed(tmp_path, options):
    plan = _released(tmp_path, **options)
    assert build_index(plan, [], tmp_path / "idx", mode="truth")
    assert build_truth_qa(plan, tmp_path / "qa")["links"] == 4


@pytest.mark.parametrize("names", [("raw_sha256", "packed_sha256", "config_sha256"), ("asset",)])
def test_opaque_inputs_keep_the_full_asset_rule(names):
    items = [SimpleNamespace(scene_id=i, split=i) for i in ("train", "test")]
    config = {"scene_file": "old/scene.xml", "label_file": "points.json"}
    guard = SplitIdentity(items)
    a = {name: digest(name) for name in names}
    guard.check(items[0], a, config)
    guard.check(items[1], {**a, names[0]: digest("different")}, config)
    with pytest.raises(ValueError, match="cross-split copy of source assets"):
        guard.check(items[1], dict(reversed(list(a.items()))), config)


def test_ambiguous_source_paths_are_not_guessed():
    items = [SimpleNamespace(scene_id=i, split=i) for i in ("train", "test")]
    guard = SplitIdentity(items)
    config = {"scene_file": "scene.xml", "label_file": "labels.json"}
    inputs = {
        "/a/scene.xml": digest("a"),
        "/a/labels.json": digest("b"),
        "/b/labels.json": digest("c"),
    }
    with pytest.raises(ValueError, match="ambiguous"):
        guard.check(items[0], inputs, config)

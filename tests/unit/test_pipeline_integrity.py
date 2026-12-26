"""Publication guards at the scene and physical shard boundaries."""

import io
import json
from pathlib import Path

import h5py
import pytest

from sionna_measurement_sim.app import scene_index
from sionna_measurement_sim.io.manifest import validate_shard_coverage, write_manifest
from sionna_measurement_sim.rt.truth_pipeline import ShardSpec


@pytest.mark.parametrize(
    "scheduled,finished,writes,status",
    [(0, 0, 0, "cancelled"), (1, 1, 0, "interrupted"), (2, 2, 1, "interrupted")],
)
def test_scheduler_shutdown_cannot_publish_incomplete_scene(
    tmp_path: Path, scheduled: int, finished: int, writes: int, status: str, monkeypatch
):
    plan = scene_index._SceneRunPlan(
        entry={}, base_entry={}, scene_config={}, output_dir=tmp_path,
        generated_config_path=tmp_path / "config.yaml", run_log_path=tmp_path / "run.log",
        planned_shard_count=2, scheduled_shard_count=scheduled,
        completed_shard_count=finished, pending_write_count=writes,
    )
    monkeypatch.setattr(scene_index, "_publish_pipeline_scene", lambda *_: pytest.fail("published"))
    events = io.StringIO()
    counts = {}
    assert not scene_index._pipeline_scene_ready_to_finalize(plan)
    scene_index._finalize_pipeline_scene(plan, events, counts, {})
    scene_index._finalize_pipeline_scene(plan, events, counts, {})
    assert counts == {status: 1}
    assert json.loads(events.getvalue())["returncode"] != 0
    assert not (tmp_path / "manifest/manifest.json").exists()


def test_publication_checks_actual_leaf_coverage(tmp_path: Path):
    specs = [ShardSpec(shard_index=0, shard_count=1, axis="ue", ue_start=0, ue_count=2)]
    leaves = []
    for i in range(2):
        path = tmp_path / f"leaf{i}.h5"
        with h5py.File(path, "w") as h5:
            h5["shard/global_tx_indices"] = [i]
            h5["shard/global_rx_indices"] = [0]
        leaves.append(dict(
            result_h5=str(path), shard_id=f"000_{i}", parent_shard_index=0,
            global_tx_indices=[i], global_rx_indices=[0],
            global_ue_indices=[i], global_bs_indices=[0],
        ))
    validate_shard_coverage(specs, leaves, bs_count=1, tx_role="ue")
    mixed = [*leaves, dict(leaves[0], shard_id="000")]
    for broken in ([], leaves[:1], [leaves[0], leaves[0]], mixed):
        with pytest.raises(ValueError):
            validate_shard_coverage(specs, broken, bs_count=1, tx_role="ue")
    leaves[1]["global_tx_indices"] = [0]
    with pytest.raises(ValueError, match="identities"):
        validate_shard_coverage(specs, leaves, bs_count=1, tx_role="ue")


def test_atomic_manifest_serialization_failure_keeps_prior_version(tmp_path: Path):
    path = write_manifest(tmp_path / "manifest.json", {"version": 1})
    with pytest.raises(TypeError):
        write_manifest(path, {"version": 2, "broken": object()})
    assert json.loads(path.read_text()) == {"version": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_reuse_requires_matching_assets_settings_and_artifacts(tmp_path: Path):
    mesh = tmp_path / "mesh.obj"
    mesh.write_text("first")
    label = tmp_path / "label.json"
    label.write_text("{}")
    xml = tmp_path / "scene.xml"
    xml.write_text('<scene><string name="filename" value="mesh.obj"/></scene>')
    config = {
        "input": {"scene_id": "sample", "scene_file": str(xml), "label_file": str(label)},
        "output": {
            "products": ["cfr_truth"],
            "sharding": {"enabled": True, "manifest_dir": "records"},
        },
        "phy": {"enabled": False},
    }
    plan = scene_index._SceneRunPlan(
        entry={"scene_key": "sample"}, base_entry={}, scene_config=config,
        output_dir=tmp_path / "run", generated_config_path=tmp_path / "cfg.yaml",
        run_log_path=tmp_path / "log",
    )

    def check():
        return scene_index._check_scene_reuse(plan, skip_existing=True)

    assert check() is None
    scene_index._record_scene_attempt(plan)
    assert check() is None
    scene_index._write_scene_config(config, plan.generated_config_path)
    manifest_path = plan.output_dir / "records/manifest.json"
    data = plan.output_dir / "sample.h5"
    with h5py.File(data, "w") as h5:
        h5["example"] = [1]
    write_manifest(manifest_path, {
        "scene_id": "sample", "sharding": {"enabled": True, "planned_shard_count": 1},
        "results": [{"result_h5": str(data)}],
    })
    assert check()["status"] == "failed"  # no receipt
    scene_index._seal_scene_run(plan)
    assert check()["status"] == "skipped"
    config["carrier"] = {"center_frequency_hz": 1e9}
    assert check()["status"] == "failed"
    del config["carrier"]
    mesh.write_text("second")
    assert check()["status"] == "failed"
    mesh.write_text("first")
    assert check()["status"] == "skipped"
    data.write_bytes(b"corrupt")
    assert check()["status"] == "failed"
    manifest_path.write_text("{")
    assert check()["status"] == "failed"

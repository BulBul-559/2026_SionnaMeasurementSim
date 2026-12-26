"""Parent IDs may all be present even when one of their fallback leaves is lost."""

import json

import h5py
import pytest
from test_cfr_scene_postprocess import _write_fake_cfr_truth_run
from test_rt_label_scene_postprocess import _write_fake_rt_label_run

from sionna_measurement_sim.postprocess import (
    CFRSceneBuildConfig,
    RTLabelSceneBuildConfig,
    build_cfr_scene_dataset,
    build_rt_label_scene_dataset,
)


@pytest.mark.parametrize(
    ("make", "config", "build"),
    [
        (_write_fake_cfr_truth_run, CFRSceneBuildConfig, build_cfr_scene_dataset),
        (_write_fake_rt_label_run, RTLabelSceneBuildConfig, build_rt_label_scene_dataset),
    ],
)
@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "missing",
        "wrong_plan",
        "wrong_parent",
        "duplicate",
        "wrong_splits",
        "bad_count",
        "old_missing",
        "old_complete",
        "nested_missing",
        "null_id",
    ],
)
def test_fallback_leaf_coverage(tmp_path, make, config, build, case):
    run = make(tmp_path)
    path = run / "manifest/manifest.json"
    manifest = json.loads(path.read_text())
    entries = manifest["results"]
    plan = manifest["sharding"] = {
        "enabled": True,
        "planned_shard_count": 1,
        "result_file_count": 2,
        "fallback": {"split_count": 1, "split_factor": 2},
    }
    # One requested parent was retried as two valid, disjoint children.
    for i, row in enumerate(entries):
        row.update(
            shard_index=0,
            shard_count=1,
            parent_shard_index=0,
            shard_id=f"000_{i:02d}",
            fallback_level=1,
        )
        with h5py.File(row["result_h5"], "r+") as h5:
            h5["shard/shard_count"][()] = 1
            h5["shard/shard_index"][()] = 0
    if case == "missing":
        entries.pop()
    elif case in ("old_missing", "old_complete"):
        del manifest["sharding"]
        if case == "old_missing":
            entries.pop()
    elif case == "nested_missing":
        del manifest["sharding"]
        entries[1].update(fallback_level=2, shard_id="000_01_00")
    elif case == "null_id":
        entries[1]["shard_id"] = None
    elif case == "wrong_plan":
        plan["planned_shard_count"] = 2
        plan["fallback"]["split_count"] = 0
    elif case == "wrong_parent":
        entries[1]["parent_shard_index"] = 1
    elif case == "duplicate":
        entries[1]["shard_id"] = entries[0]["shard_id"]
    elif case == "wrong_splits":
        plan["fallback"]["split_count"] = 2
    elif case == "bad_count":
        plan["result_file_count"] = 2.0
    path.write_text(json.dumps(manifest))
    root = tmp_path / "export"
    result = build(config(run_dirs=(run,), output_root=root, workers=1))
    if case in ("complete", "old_complete"):
        assert result.completed == 1 and result.failed == 0
        assert (root / "manifest.json").is_file()
        with h5py.File(root / "scenes/front3d_fake.h5", "r") as h5:
            assert len(h5["valid_mask"]) == 6
    else:
        assert result.failed == 1
        assert "ValueError" in result.scene_results[0].error
        assert not (root / "manifest.json").exists()
        assert not (root / "scenes/front3d_fake.h5").exists()

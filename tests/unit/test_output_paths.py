"""Legacy run-full must resolve all chosen HDF5 paths before starting writers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sionna_measurement_sim.config.schema import (
    OutputBundleConfig,
    OutputConfig,
    OutputShardingConfig,
)
from sionna_measurement_sim.rt import truth_pipeline as rt


@pytest.mark.parametrize(
    ("model", "field", "value"),
    [
        (OutputConfig, "hdf5_filename", "/tmp/out.h5"),
        (OutputConfig, "hdf5_filename", "other/../out.h5"),
        (OutputConfig, "hdf5_filename", "manifest.json"),
        (OutputShardingConfig, "results_dir", "../../shared"),
        (OutputShardingConfig, "manifest_dir", r"..\common"),
        (OutputBundleConfig, "bundles_dir", "x/../../other"),
        (OutputBundleConfig, "bundles_dir", "C:/scratch"),
        (OutputShardingConfig, "filename_pattern", "{{shard_index}}.h5"),
        (OutputShardingConfig, "filename_pattern", "{shard_index!s:.1}.h5"),
        (OutputShardingConfig, "filename_pattern", "{shard_index:c}.h5"),
        (OutputShardingConfig, "filename_pattern", "{shard_index.real}.h5"),
        (OutputShardingConfig, "filename_pattern", "{shard_index:d}/../../outside.h5"),
        (OutputBundleConfig, "filename_pattern", "{{worker_index}}-{bundle_index}.h5"),
        (OutputBundleConfig, "filename_pattern", "{worker_index}-{{bundle_index}}.h5"),
        (OutputBundleConfig, "filename_pattern", "/{worker_index}-{bundle_index}.h5"),
        (OutputBundleConfig, "filename_pattern", "{worker_index}/{bundle_index:0{n}}.h5"),
    ],
)
def test_reject_ambiguous_or_escaping_configuration(model, field, value):
    with pytest.raises(ValueError, match=field):
        model(**{field: value})


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "count_topology_points", lambda path: (1, 132))
    return rt.RTTruthRunConfig(
        tmp_path / "label.json", tmp_path / "scene.xml", tmp_path / "out",
        max_ue=132, output_sharding_config=OutputShardingConfig(enabled=True, shard_size=1),
    )


def test_bundle_checks_actual_pairs_before_workers(config, monkeypatch):
    # Both (worker 1, bundle 10) and (worker 11, bundle 0) would open b110.h5.
    bundle = OutputBundleConfig(
        enabled=True, max_planned_shards_per_bundle=1,
        filename_pattern="b{worker_index}{bundle_index}.h5",
    )
    config.output_sharding_config.bundle = bundle
    config.output_sharding_config.parallel_workers = 12
    existing = config.output_dir / "bundles" / "b110.h5"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"keep")
    monkeypatch.setattr(rt, "_new_shard_process_pool", lambda *a: pytest.fail("started pool"))
    with pytest.raises(ValueError, match="Duplicate bundle output path"):
        rt.run_sharded_rt_truth_pipeline(config)
    assert existing.read_bytes() == b"keep"
    assert list(existing.parent.iterdir()) == [existing]


@pytest.mark.parametrize(
    "name", ["results", "manifest", "bundles", "results/nested", "bundles/nested"]
)
def test_reject_output_directory_symlinks(config, tmp_path, name):
    outside = tmp_path / "other"
    outside.mkdir()
    link = config.output_dir / name
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    sharding = config.output_sharding_config
    sharding.filename_pattern = "nested/{shard_index:03d}.h5"
    sharding.bundle = OutputBundleConfig(
        enabled=name.startswith("bundles"),
        filename_pattern="nested/{worker_index:d}-{bundle_index:03d}.h5",
    )
    with pytest.raises(ValueError, match="aliased output"):
        rt.run_sharded_rt_truth_pipeline(config)
    assert not list(outside.iterdir())


@pytest.mark.parametrize("link_type", ["symlink", "hardlink"])
@pytest.mark.parametrize(
    "name",
    [
        "results.h5", "results/result_131.h5", "manifest/shard_attempts.jsonl",
        "bundles/bundle_worker000_013.h5",
    ],
)
def test_check_file_aliases_before_first_write(config, tmp_path, monkeypatch, link_type, name):
    original = tmp_path / "other"
    original.write_bytes(b"keep")
    link = config.output_dir / name
    link.parent.mkdir(parents=True)
    if link_type == "symlink":
        link.symlink_to(original)
    else:
        link.hardlink_to(original)
    sharding = config.output_sharding_config
    sharding.enabled = name != "results.h5"
    sharding.bundle.enabled = name.startswith("bundles")
    for worker in ("_run_bundle_worker", "_run_shard_spec_with_fallback", "run_on_device"):
        monkeypatch.setattr(rt, worker, lambda *a: pytest.fail("worker ran"))
    with pytest.raises(ValueError, match="aliased output"):
        rt.run_rt_truth_pipeline(config)
    assert original.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"results_dir": "../external"}, {"manifest_dir": "../external"},
        {"filename_pattern": "../external/{shard_index}.h5"},
        {"filename_pattern": "{{shard_index}}.h5"},
        {"bundle": SimpleNamespace(enabled=True, bundles_dir="../external")},
        {
            "bundle": SimpleNamespace(
                enabled=True, filename_pattern="../{worker_index}{bundle_index}"
            )
        },
    ],
)
def test_runtime_namespace_cannot_bypass_schema(config, kwargs):
    sharding = SimpleNamespace(enabled=True, shard_size=1, **kwargs)
    with pytest.raises(ValueError, match="output.sharding"):
        rt.run_sharded_rt_truth_pipeline(replace(config, output_sharding_config=sharding))
    assert not (config.output_dir.parent / "external").exists()


def test_fallback_keeps_nested_template_and_distinct_names(config):
    sharding = config.output_sharding_config
    sharding.shard_size = 5
    sharding.filename_pattern = "batch-{shard_count}/tag000/shard-{shard_index:02d}.h5"
    spec = rt._build_shard_specs(config)[0]
    parent, sibling = rt._split_shard_spec_for_fallback(spec, "cuda_oom")
    child, _ = rt._split_shard_spec_for_fallback(parent, "cuda_oom")
    names = [
        rt._build_shard_run_config(config, item).hdf5_filename
        for item in (spec, sibling, child)
    ]
    assert names == [
        "results/batch-27/tag000/shard-00.h5",
        "results/batch-27/tag000/shard-00_01.h5",
        "results/batch-27/tag000/shard-00_00_00.h5",
    ]
    path = config.output_dir / names[-1]
    path.parent.mkdir(parents=True)
    path.symlink_to(path.parent / "missing")
    with pytest.raises(ValueError, match="aliased output"):
        rt._build_shard_run_config(config, child)

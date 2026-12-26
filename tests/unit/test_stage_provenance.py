"""Producer fingerprints must track computation, independently of the checkout state."""

import os
from pathlib import Path

import pytest
from test_stage_contract import fixture

from sionna_measurement_sim.app import truth_batch
from sionna_measurement_sim.config.stages import TruthSpec
from sionna_measurement_sim.io import stage_provenance as provenance
from sionna_measurement_sim.io.stage_store import open_truth, publish_truth


def _write(root, name, code):
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(code)
    return path


@pytest.fixture
def tree(tmp_path, monkeypatch):
    # Clone just the resolved A source files. Nothing is imported from this copy.
    original = Path(provenance.__file__).resolve().parents[1]
    root = tmp_path / original.name
    for path, data in provenance._truth_sources(original).items():
        target = root / path.relative_to(original)
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    monkeypatch.setattr(provenance, "__file__", str(root / "io/stage_provenance.py"))
    return root


def _batch_key():
    spec = TruthSpec(
        input=dict(scene_id="probe", max_bs=1, max_ue=1),
        grid=dict(carrier_hz=3.5e9, count=48, spacing_hz=30e3),
    )
    task = truth_batch.Task(scene_id="probe", split="train", spec=spec)
    (job,) = truth_batch._prepare(truth_batch.Batch(scenes=[task]))
    return job.identity


def test_real_scope_includes_shared_but_not_observation():
    root = Path(provenance.__file__).resolve().parents[1]
    paths = {p.relative_to(root).as_posix() for p in provenance._truth_sources(root)}
    assert {
        "app/simulate.py",
        "app/truth_batch.py",
        "app/truth_shards.py",
        "runtime/devices.py",
        "runtime/workers.py",
        "adapters/sionna_rt/rt_solver.py",
        "adapters/sionna_rt/path_adapter.py",
        "domain/validation.py",
        "domain/derived.py",
        "domain/channel_ops.py",
        "domain/__init__.py",
        "config/schema.py",
        "config/truth_spec.py",
        "config/stage_recipe.py",
        "io/label_parser.py",
        "io/manifest.py",
        "io/h5_access.py",
        "io/stage_shards.py",
        "io/stage_store.py",
        "io/stage_contract.py",
        "io/stage_provenance.py",
        "postprocess/stage_qa.py",
    } <= paths
    assert not paths.intersection(
        {
            "domain/observation.py",
            "domain/joint.py",
            "domain/observation_index.py",
            "domain/precoding.py",
            "domain/payload.py",
            "io/stage_alignment.py",
            "io/observation_checkpoint.py",
            "app/observe.py",
            "app/evaluate.py",
            "config/loader.py",
            "config/stages.py",
            "domain/noise.py",
            "config/mappers.py",
        }
    )
    assert not any(p.startswith("phy/") for p in paths)


def test_observation_changes_leave_truth_id_and_batch_key_unchanged(tree, tmp_path):
    first = publish_truth(tmp_path / "old", fixture())
    key = _batch_key()
    before = provenance.producer("obs")
    for name in (
        "domain/observation_index.py",
        "domain/joint.py",
        "io/stage_alignment.py",
        "config/observation_only.py",
        "config/stages.py",
        "domain/noise.py",
        "phy/pusch_receiver.py",
        "app/observe.py",
    ):
        _write(tree, name, "changed = True\n")
        current = provenance.producer("obs")
        assert current != before
        before = current
        assert _batch_key() == key
    assert publish_truth(tmp_path / "unchanged", fixture()).truth_id == first.truth_id
    # A shared source change rotates the key but never re-signs the previous T.
    with (tree / "domain/validation.py").open("a") as f:
        f.write("\n# shared update\n")
    assert _batch_key() != key
    assert publish_truth(tmp_path / "changed", fixture()).truth_id != first.truth_id
    assert open_truth(first.directory) == first


def test_new_backend_follows_deferred_imports_and_same_stat_edits(tree):
    before = provenance.producer("truth")
    _write(
        tree,
        "adapters/sionna_rt/other/solver.py",
        "def run():\n    from ....domain.bridge import build\n",
    )
    _write(tree, "domain/bridge.py", "from ..helpers import kernel\n")
    _write(tree, "helpers/__init__.py", "from .setup import enable\n")
    _write(tree, "helpers/setup.py", "enable = True\n")
    kernel = _write(tree, "helpers/kernel.py", "import sionna_measurement_sim.domain.bridge\nx=1\n")
    with_backend = provenance.producer("truth")
    assert with_backend != before
    stat = kernel.stat()
    kernel.write_text(kernel.read_text().replace("x=1", "x=2"))
    os.utime(kernel, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert provenance.producer("truth") != with_backend
    (tree / "helpers/setup.py").unlink()
    with pytest.raises(FileNotFoundError):
        provenance.producer("truth")


def test_observation_dependency_becomes_shared_if_truth_imports_it(tree):
    name = "io/stage_alignment.py"
    path = _write(tree, name, "value = 1\n")
    with (tree / "io/stage_store.py").open("a") as f:
        f.write("\ndef another_entry():\n    from .stage_alignment import value\n")
    first = provenance.producer("truth")
    path.write_text("value = 2\n")
    assert provenance.producer("truth") != first


def test_dynamic_imports_and_unknown_dependency(tree):
    entry = _write(
        tree,
        "app/truth_extra.py",
        "from importlib import import_module as load\n"
        "load('sionna_measurement_sim.domain.extra')\n",
    )
    extra = _write(tree, "domain/extra.py", "x = 1\n")
    first = provenance.producer("truth")
    extra.write_text("x = 2\n")
    assert provenance.producer("truth") != first
    entry.write_text("import importlib\nimportlib.import_module(variable)\n")
    with pytest.raises(ValueError, match="statically identifiable"):
        provenance.producer("truth")


def test_truth_versions_include_devices_and_solver(tree, monkeypatch):
    first = provenance.producer("truth")
    assert {
        "numpy",
        "h5py",
        "pydantic",
        "sionna",
        "sionna-rt",
        "mitsuba",
        "drjit",
        "torch",
        "pyyaml",
    } <= first["versions"].keys()
    original = provenance.version
    monkeypatch.setattr(
        provenance, "version", lambda lib: "new" if lib == "torch" else original(lib)
    )
    current = provenance.producer("truth")
    assert current["source_sha256"] == first["source_sha256"]
    assert current != first

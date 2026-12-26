"""Two real tiny scene runs, plus controlled mutations of temporary test data."""

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec
from sionna_measurement_sim.io.stage_store import checksum, write_record
from sionna_measurement_sim.postprocess.stage_qa import build_truth_qa


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa")
    spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
    entries = []
    for sid, links in (("s1", 2), ("s2", 1)):
        spec["input"].update(scene_id=sid, max_ue=links)
        spec["products"] = ["cfr"] if sid == "s1" else ["cir"]
        ref = simulate(TruthSpec.model_validate(spec), root / sid, device="cpu")
        entries.append({
            "truth_dir": str(ref.directory), "scene_id": sid, "split": "train",
            "manifest_sha256": ref.manifest_sha256, "expected_links": links,
        })
    return entries


def _copy_with_mutation(root, entry, mutate):
    """Re-pin an altered payload to exercise checks beyond the file checksum."""
    import shutil

    target = root / "mutant"
    shutil.copytree(entry["truth_dir"], target)
    with h5py.File(target / "truth.h5", "r+") as h5:
        mutate(h5)
    path = target / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["file"]["sha256"] = checksum(target / "truth.h5")
    path.unlink()
    write_record(path, manifest)
    return dict(entry, truth_dir="mutant", manifest_sha256=checksum(path))


def test_streaming_qa_from_truth_only(tmp_path, cohort):
    def zero_link(h5):
        h5["channel/cfr"][:, 0] = 0
        h5["quality/nonzero"][:, 0] = False
        h5["quality/mean_cfr_power_db"][:, 0] = -np.inf

    first = _copy_with_mutation(tmp_path, cohort[0], zero_link)
    plan = tmp_path / "qa.json"
    write_record(plan, {"scenes": [first, cohort[1]]})
    output = tmp_path / "qa"
    command = [
        sys.executable, "-B", "-m", "sionna_measurement_sim.postprocess.stage_qa",
        "--plan", str(plan), "--output-dir", str(output), "--block-links", "1",
    ]
    before = checksum(tmp_path / "mutant/truth.h5")
    result = subprocess.run(command, check=True, text=True, capture_output=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=90)
    summary = json.loads((output / "summary.json").read_text())
    assert summary == json.loads(result.stdout)
    assert summary["scenes"] == 2
    assert summary["links"] == 3
    assert summary["cfr_link_snapshots"] == 4
    assert summary["zero_cfr"] >= 2
    assert summary["splits"]["train"]["links"] == 3
    rows = pq.read_table(output / "scenes.parquet").to_pylist()
    assert rows[1]["zero_cfr"] is None and rows[1]["mean_cfr_power_linear"] is None
    anomalies = pq.read_table(output / "anomalies.parquet").to_pylist()
    assert len(anomalies) == summary["anomalies"]
    assert any(r["scene_id"] == "s1" and r["link_id"] == 0 for r in anomalies)
    assert "3 条物理链路" in (output / "index.html").read_text()
    assert checksum(tmp_path / "mutant/truth.h5") == before
    with pytest.raises(FileExistsError):
        build_truth_qa(plan, output)


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ({"scene_id": "s1"}, "duplicate scene"),
        ({"scene_id": "s1", "split": "test"}, "cross-split scene"),
        ({"split": "test"}, "cross-split copy"),
        ({"manifest_sha256": "0" * 64}, "digest mismatch"),
        ({"expected_links": 9}, "expected 9 links"),
        ({"scene_id": "wrong"}, "planned scene ID"),
        ({"truth_dir": "missing"}, "manifest.json"),
    ],
)
def test_invalid_cohort_never_published(tmp_path, cohort, mutation, reason):
    plan = tmp_path / "qa.json"
    output = tmp_path / "report"
    write_record(plan, {"scenes": [cohort[0], dict(cohort[1], **mutation)]})
    with pytest.raises((OSError, ValueError), match=reason):
        build_truth_qa(plan, output)
    assert not output.exists()


def test_same_size_frequency_shift_blocks_publication(tmp_path, cohort):
    def shift(h5):
        h5["axes/frequencies_hz"][:] += 1.0

    altered = _copy_with_mutation(tmp_path, cohort[0], shift)
    plan = tmp_path / "qa.json"
    write_record(plan, {"scenes": [altered]})
    with pytest.raises(ValueError, match="axes|frequenc"):
        build_truth_qa(plan, tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_report_cannot_write_inside_truth(tmp_path, cohort):
    plan = tmp_path / "qa.json"
    write_record(plan, {"scenes": cohort})
    output = Path(cohort[0]["truth_dir"]) / "report"
    with pytest.raises(ValueError, match="outside"):
        build_truth_qa(plan, output)
    assert not output.exists()

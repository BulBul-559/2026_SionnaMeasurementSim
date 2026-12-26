"""The optional paired table is exhaustive, bounded and numerically lossless."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from sionna_measurement_sim.app.cli import main
from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.postprocess import paired_report

_REGIONS = ("measured", "interpolated", "extrapolated")


def _recipe(name):
    return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired")
    spec = _recipe("truth")
    spec["input"]["scene_id"] = "room-paired"
    truth = simulate(TruthSpec.model_validate(spec), root / "T", device="cpu")
    for name in ["srs-10", "srs-joint", "pusch-joint"]:
        recipe = _recipe(name)
        recipe["trial_id"] = 7
        observe(parse_observation(recipe), truth.directory, root / name, block_frames=1)
    return root


def _mutate(src, dst, filename, change):
    shutil.copytree(src, dst)
    with h5py.File(dst / filename, "r+") as h:
        change(h)
    manifest = dst / "manifest.json"
    value = json.loads(manifest.read_text())
    value["file"]["sha256"] = checksum(dst / filename)
    manifest.write_text(json.dumps(value))
    return dst


def _rebuild(metrics, rows):
    assert len(rows) == metrics["total"]
    assert len({(r["observation_id"], r["member"]) for r in rows}) == len(rows)
    assert len({r["observation_id"] for r in rows}) == metrics["received_frames"]
    assert sum(not r["estimation_success"] for r in rows) == metrics["failed"]
    for r in rows:
        assert r["link_id"] == (r["tx_id"] << 32) | r["rx_id"]
        for field in (
            "truth_id",
            "truth_manifest_sha256",
            "obs_id",
            "obs_manifest_sha256",
            "reference",
        ):
            assert r[field] == metrics[field]
    first = rows[0]["observation_id"]
    for region in _REGIONS:
        prefix = region + "_"
        scored = [r for r in rows if r[prefix + "state"] == "scored"]
        error = sum(r[prefix + "error_energy"] for r in scored)
        energy = sum(r[prefix + "reference_energy"] for r in scored)
        assert metrics["energy_sums"][region] == {
            "error_energy": error,
            "reference_energy": energy,
            "zero_reference_error_energy": sum(
                r[prefix + "error_energy"] for r in rows if r[prefix + "state"] == "zero_reference"
            ),
            "no_resources": sum(r[prefix + "state"] == "no_resources" for r in rows),
            "estimation_failed": sum(r[prefix + "state"] == "estimation_failed" for r in rows),
        }
        assert metrics["metrics"][region] == {
            "resource_count": sum(
                r[prefix + "resource_count"] for r in rows if r["observation_id"] == first
            ),
            "scored": len(scored),
            "zero_reference": sum(r[prefix + "state"] == "zero_reference" for r in rows),
            "nmse": error / energy if energy else None,
        }
    if "decoder" not in metrics:
        assert all(r["bit_errors"] is None and r["decode_completed"] is None for r in rows)
        return
    done = [r for r in rows if r["decode_completed"]]
    bits = sum(r["scored_bits"] for r in done)
    errors = sum(r["bit_errors"] for r in done)
    failed = sum(r["crc_failed"] for r in done)
    assert metrics["decoder"] == {
        "completed": len(done),
        "not_completed": len(rows) - len(done),
        "crc_failed": failed,
        "bit_errors": errors,
        "scored_bits": bits,
        "crc_pass_with_wrong_bits": sum(r["crc_pass_with_wrong_bits"] for r in done),
        "ber": errors / bits if bits else None,
        "bler": failed / len(done) if done else None,
    }


@pytest.mark.parametrize("name", ["srs-10", "srs-joint", "pusch-joint"])
def test_paired_cli_and_rebuild_for_every_member(scene, tmp_path, name):
    t, o = scene / "T", scene / name
    before = [checksum(t / "truth.h5"), checksum(o / "obs.h5")]
    expected = evaluate(t, o, tmp_path / "summary")
    assert [p.name for p in (tmp_path / "summary").iterdir()] == ["metrics.json"]
    out = tmp_path / "C"
    assert (
        main(
            [
                "evaluate",
                "--truth",
                str(t),
                "--obs",
                str(o),
                "--output-dir",
                str(out),
                "--block-frames",
                "1",
                "--details",
            ]
        )
        == 0
    )
    assert set(p.name for p in out.iterdir()) == {"index.html", "metrics.json", "details.parquet"}
    assert "details.parquet" in (out / "index.html").read_text()
    assert json.loads((out / "metrics.json").read_text()) == expected
    table = pq.ParquetFile(out / "details.parquet")
    assert table.num_row_groups == expected["received_frames"]
    rows = table.read().to_pylist()
    assert all(r["trial_id"] == 7 and r["scene_id"] == "room-paired" for r in rows)
    assert all(r["protocol"].endswith("_joint") == name.endswith("-joint") for r in rows)
    assert all((r["group_id"] == 0) == name.endswith("-joint") for r in rows)
    _rebuild(expected, rows)
    second = tmp_path / "second"
    assert evaluate(t, o, second, block_frames=3, details=True) == expected
    assert pq.read_table(second / "details.parquet").to_pylist() == rows
    assert before == [checksum(t / "truth.h5"), checksum(o / "obs.h5")]


def test_zero_reference_failure_and_missing_region_are_retained(scene, tmp_path):
    def zero(h):
        h["channel/cfr"][0, 0] = 0
        h["quality/nonzero"][0, 0] = False
        h["quality/mean_cfr_power_db"][0, 0] = -np.inf

    t = _mutate(scene / "T", tmp_path / "T", "truth.h5", zero)
    cfg = _recipe("srs-clean")
    cfg["interpolation"] = "none"
    obs = observe(parse_observation(cfg), t, tmp_path / "raw")

    def fault(h):
        mask = h["resources/measured"][:]
        first = h["estimates/cfr"][0]
        first[:, mask] = 1
        h["estimates/cfr"][0] = first
        h["status/estimation_success"][0] = True
        h["status/failure_reason"][0] = ""
        h["estimates/cfr"][1] = np.nan
        h["status/estimation_success"][1] = False
        h["status/failure_reason"][1] = "pilot_lost"

    o = _mutate(obs.directory, tmp_path / "O", "obs.h5", fault)
    metrics = evaluate(t, o, tmp_path / "C", details=True, block_frames=2)
    rows = pq.read_table(tmp_path / "C" / "details.parquet").to_pylist()
    _rebuild(metrics, rows)
    a, b = rows[:2]
    assert a["measured_state"] == "zero_reference"
    assert a["measured_error_energy"] > 0 and a["measured_reference_energy"] == 0
    assert a["measured_nmse"] is None
    assert b["measured_state"] == "estimation_failed" and b["failure_reason"] == "pilot_lost"
    assert b["measured_error_energy"] is None and b["measured_reference_energy"] is None
    assert all(r["interpolated_state"] == "no_resources" for r in rows)


def test_pusch_incomplete_crc_and_skipped_bits(scene, tmp_path):
    def change(h):
        h["status/receiver_code"][:] = [[0, 3], [1, 2]]
        h["status/decoding"][:] = [["crc_pass", "crc_fail"], ["not_run", "error"]]
        h["status/estimation_success"][:] = [[True, True], [False, True]]
        h["status/failure_reason"][:] = [["", ""], ["lost", ""]]
        h["status/decoder_n0"][:] = [0.1, np.nan]
        h["estimates/cfr"][:] = 1
        h["estimates/cfr"][1, :, 0] = np.nan
        h["estimates/decoded_bits"][0] = 0
        h["estimates/decoded_bits"][1] = 255

    o = _mutate(scene / "pusch-joint", tmp_path / "O", "obs.h5", change)
    metrics = evaluate(scene / "T", o, tmp_path / "C", details=True, block_frames=1)
    rows = pq.read_table(tmp_path / "C" / "details.parquet").to_pylist()
    _rebuild(metrics, rows)
    assert [r["decoding"] for r in rows] == ["crc_pass", "crc_fail", "not_run", "error"]
    assert [r["receiver_code"] for r in rows] == [0, 3, 1, 2]
    assert rows[0]["crc_pass_with_wrong_bits"] and rows[1]["crc_failed"]
    assert rows[2]["measured_state"] == "estimation_failed"
    assert rows[3]["measured_state"] == "scored"
    assert all(r["bit_errors"] is None and r["scored_bits"] == 0 for r in rows[2:])


def test_no_completed_blocks_preserve_null_denominators(scene, tmp_path):
    def change(h):
        h["status/receiver_code"][:] = 1
        h["status/decoding"][:] = "not_run"
        h["status/estimation_success"][:] = False
        h["status/failure_reason"][:] = "lost"
        h["status/decoder_n0"][:] = np.nan
        h["estimates/cfr"][:] = np.nan
        h["estimates/decoded_bits"][:] = 255

    o = _mutate(scene / "pusch-joint", tmp_path / "O", "obs.h5", change)
    metrics = evaluate(scene / "T", o, tmp_path / "C", details=True)
    rows = pq.read_table(tmp_path / "C" / "details.parquet").to_pylist()
    _rebuild(metrics, rows)
    assert metrics["total"] == metrics["failed"] == 4
    assert metrics["decoder"]["ber"] is None and metrics["decoder"]["bler"] is None
    assert all(item["nmse"] is None for item in metrics["metrics"].values())


def test_late_input_corruption_prevents_publication(scene, tmp_path, monkeypatch):
    o = tmp_path / "copy"
    shutil.copytree(scene / "srs-10", o)
    original = paired_report.finish

    def fault(*args):
        original(*args)
        with (o / "obs.h5").open("ab") as f:
            f.write(b"changed during evaluation")

    monkeypatch.setattr(paired_report, "finish", fault)
    out = tmp_path / "C"
    with pytest.raises(ValueError, match="checksum"):
        evaluate(scene / "T", o, out, details=True)
    assert not out.exists() and not list(tmp_path.glob(".C-*"))


def test_late_write_failure_discards_the_whole_evaluation(scene, tmp_path, monkeypatch):
    out = tmp_path / "failed"
    original = paired_report.DetailWriter.append

    def broken(self, rows):
        original(self, rows)
        if rows[0]["observation_id"] == 1:
            raise OSError("injected footer failure")

    monkeypatch.setattr(paired_report.DetailWriter, "append", broken)
    with pytest.raises(OSError, match="injected"):
        evaluate(scene / "T", scene / "srs-10", out, block_frames=1, details=True)
    assert not list(tmp_path.iterdir())

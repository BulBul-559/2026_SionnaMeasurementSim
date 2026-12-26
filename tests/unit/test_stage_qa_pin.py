"""Byte-pinned QA on two synthetic T publications without the propagation backend."""

import json
import sys

import pytest
from test_split_identity import _released

from sionna_measurement_sim.io.stage_store import checksum, digest
from sionna_measurement_sim.postprocess import stage_qa as qa


@pytest.fixture
def plan(tmp_path):
    return _released(tmp_path, different_mesh=True)


def test_cli_pin_and_legacy_semantic_digest(tmp_path, plan, monkeypatch, capsys):
    old = qa.build_truth_qa(plan, tmp_path / "legacy")
    semantic = digest(json.loads(plan.read_bytes()))
    assert old["plan_sha256"] == old["plan_semantic_sha256"] == semantic
    assert old["plan_file_sha256"] == checksum(plan) != semantic
    assert old["plan_pin_verified"] is False

    plan.write_text(json.dumps(json.loads(plan.read_bytes()), indent=2))
    pin = checksum(plan)
    out = tmp_path / "pinned"
    monkeypatch.setattr(
        sys,
        "argv",
        ["stage_qa", "--plan", str(plan), "--plan-sha256", pin, "--output-dir", str(out)],
    )
    qa.main()
    report = json.loads((out / "summary.json").read_bytes())
    assert report == json.loads(capsys.readouterr().out)
    assert report["plan_sha256"] == report["plan_semantic_sha256"] == semantic
    assert report["plan_file_sha256"] == pin != old["plan_file_sha256"]
    assert report["plan_pin_verified"] is True
    assert report["links"] == old["links"] == 4


@pytest.mark.parametrize("mutation", ["missing_scene", "whitespace", "semantic_pin", "empty_pin"])
def test_wrong_plan_fails_before_opening_truth(tmp_path, monkeypatch, plan, mutation):
    pin = checksum(plan)
    source = json.loads(plan.read_bytes())
    if mutation == "missing_scene":
        source["scenes"].pop()
        plan.write_text(json.dumps(source))
    elif mutation == "whitespace":
        plan.write_bytes(plan.read_bytes() + b" ")
    elif mutation == "semantic_pin":
        pin = digest(source)
    else:
        pin = ""
    monkeypatch.setattr(qa, "open_truth", lambda path: pytest.fail("unverified plan"))
    out = tmp_path / "qa"
    with pytest.raises(ValueError, match="plan file digest mismatch"):
        qa.build_truth_qa(plan, out, plan_sha256=pin)
    assert not out.exists()


@pytest.mark.parametrize("pinned", [False, True])
def test_late_plan_change_discards_staged_report(tmp_path, monkeypatch, plan, pinned):
    render = qa._page

    def mutate(*args):
        html = render(*args)
        plan.write_bytes(plan.read_bytes() + b"\n")
        return html

    monkeypatch.setattr(qa, "_page", mutate)
    out = tmp_path / "qa"
    with pytest.raises(ValueError, match="plan changed"):
        qa.build_truth_qa(plan, out, plan_sha256=checksum(plan) if pinned else None)
    assert not out.exists()
    assert not list(tmp_path.glob(".qa-*"))


@pytest.mark.parametrize("damage", ["replace", "in_place", "manifest", "symlink"])
def test_late_source_drift_in_a_previous_scene_fails_closed(tmp_path, plan, monkeypatch, damage):
    import os
    from shutil import copy2

    subjects = json.loads(plan.read_bytes())["scenes"]
    earlier = plan.parent / subjects[0]["truth_dir"]
    h5 = earlier / "truth.h5"
    original = qa._scan

    def scan(stream, item, writer, limit):
        if item.scene_id == subjects[1]["scene_id"]:
            if damage == "manifest":
                manifest = earlier / "manifest.json"
                manifest.write_bytes(manifest.read_bytes() + b" ")
            elif damage == "replace":
                # Same bytes, size and mtime, different inode.
                copy2(h5, tmp_path / "copy.h5").replace(h5)
            elif damage == "symlink":
                other = h5.rename(tmp_path / "relocated.h5")
                h5.symlink_to(other)
            else:
                before = h5.stat()
                with h5.open("r+b") as f:
                    f.seek(-1, os.SEEK_END)
                    f.write(b"!")
                os.utime(h5, ns=(before.st_atime_ns, before.st_mtime_ns))
        return original(stream, item, writer, limit)

    monkeypatch.setattr(qa, "_scan", scan)
    output = tmp_path / "qa"
    with pytest.raises(ValueError, match="publication changed|regular truth payload"):
        qa.build_truth_qa(plan, output, plan_sha256=checksum(plan))
    assert not output.exists()
    assert not list(tmp_path.glob(".qa-*"))


@pytest.mark.parametrize(
    "filename", ["index.html", "summary.json", "scenes.parquet", "anomalies.parquet"]
)
def test_late_report_damage_is_not_published(tmp_path, plan, monkeypatch, filename):
    from pathlib import Path

    write = Path.write_bytes

    def damaged(path, data):
        count = write(path, data)
        if path.name == "index.html":
            with (path.parent / filename).open("ab") as stream:
                stream.write(b"!")
        return count

    monkeypatch.setattr(Path, "write_bytes", damaged)
    output = tmp_path / "qa"
    with pytest.raises(ValueError, match="truth QA report changed"):
        qa.build_truth_qa(plan, output)
    assert not output.exists()


def test_table_row_count_verified_before_pinning(tmp_path, plan, monkeypatch):
    write = qa.pq.write_table

    def truncate(table, path):
        write(table.slice(0, 1), path)

    monkeypatch.setattr(qa.pq, "write_table", truncate)
    with pytest.raises(ValueError, match="invalid truth QA table"):
        qa.build_truth_qa(plan, tmp_path / "qa")
    assert not (tmp_path / "qa").exists()


def test_small_reports_pinned_without_rehashing_channels(tmp_path, plan, monkeypatch):
    from sionna_measurement_sim.io import stage_store

    checked = []

    def traced(path):
        if path.suffix == ".h5":
            checked.append(path)
        return checksum(path)

    monkeypatch.setattr(qa, "checksum", traced)
    monkeypatch.setattr(stage_store, "checksum", traced)
    output = tmp_path / "qa"
    summary = qa.build_truth_qa(plan, output, plan_sha256=checksum(plan))
    assert summary["files"] == {
        name: checksum(output / name)
        for name in ("index.html", "scenes.parquet", "anomalies.parquet")
    }
    assert checked == [
        plan.parent / item["truth_dir"] / "truth.h5"
        for item in json.loads(plan.read_bytes())["scenes"]
    ]

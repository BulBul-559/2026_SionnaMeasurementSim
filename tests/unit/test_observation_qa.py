"""Published observations can be audited with their parent truths offline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, parse_observation
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.postprocess.observation_qa import build_observation_qa

_RECIPES = Path("config/stages")


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    base = tmp_path_factory.mktemp("observations")
    spec = yaml.safe_load((_RECIPES / "truth.yaml").read_text())
    truth = simulate(TruthSpec.model_validate(spec), base / "T", device="cpu")

    def capture(name, recipe, **updates):
        source = yaml.safe_load((_RECIPES / f"{recipe}.yaml").read_text())
        source.update(updates)
        observe(parse_observation(source), truth.directory, base / name)

    capture("clean", "srs-clean")
    capture("second_storage", "srs-clean", save_rx=False)
    capture("noisy", "srs-10")
    capture("repeat", "srs-10", trial_id=1)
    capture("joint", "srs-joint")
    capture("iq", "pusch-joint", iq={"fft_size": 64, "cp_length": 0})
    truth.directory.rename(base / "offline")
    spec["input"]["scene_id"] = "other"
    truth = simulate(TruthSpec.model_validate(spec), base / "T2", device="cpu")
    capture("other", "srs-clean")
    truth.directory.rename(base / "offline2")
    return base


def _mutate(path, destination, edit):
    shutil.copytree(path, destination)
    with h5py.File(destination / "obs.h5", "r+") as h:
        edit(h)
    manifest = destination / "manifest.json"
    record = json.loads(manifest.read_text())
    record["file"]["sha256"] = checksum(destination / "obs.h5")
    manifest.write_text(json.dumps(record))
    return destination


def test_cli_grouping_without_t_or_phy(cohort, tmp_path):
    paths = [cohort / x for x in ("clean", "other", "noisy", "repeat", "joint")]
    before = [checksum(o / "obs.h5") for o in paths]
    out = tmp_path / "qa"
    source = """
import sys
from sionna_measurement_sim.postprocess.observation_qa import main
assert main(sys.argv[1:]) == 0
forbidden=("sionna.rt","sionna.phy","sionna_measurement_sim.phy")
assert not any(k.startswith(forbidden) for k in sys.modules)
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            source,
            "--obs",
            *map(str, paths),
            "--output-dir",
            str(out),
            "--block-frames",
            "1",
        ],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        timeout=90,
    )
    assert before == [checksum(o / "obs.h5") for o in paths]
    assert not (cohort / "T").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["parent_verified"] is False
    assert len(summary["groups"]) == 4
    assert summary["totals"]["frames"] == 18
    assert summary["totals"]["members"] == 20
    assert summary["totals"]["cp"] is None
    assert summary["totals"]["decoder"] is None
    assert summary["totals"]["estimation_success"] == 20
    assert all(len(x["manifest_sha256"]) == 64 for x in summary["inputs"])
    assert pq.read_table(out / "anomalies.parquet").num_rows == 0
    assert "未读取或验证父真值" in (out / "index.html").read_text()
    trials = [g for g in summary["groups"] if g["configuration"]["spec"]["impairments"]]
    assert [x["trial_id"] for x in trials] == [0, 1]
    assert len({x["config_id"] for x in trials}) == 1
    assert any(g["frames"] == 8 for g in summary["groups"])
    assert any(g["frames"] == 2 and g["members"] == 4 for g in summary["groups"])


def test_member_decoder_states_and_single_cp_event(cohort, tmp_path):
    def edit(h):
        h["status/receiver_code"][:] = [[0, 3], [1, 2]]
        h["status/decoding"][:] = [["crc_pass", "crc_fail"], ["not_run", "error"]]
        h["status/estimation_success"][:] = [[True, True], [False, True]]
        h["status/failure_reason"][:] = [["", ""], ["lost<&", ""]]
        h["status/decoder_n0"][:] = [0.1, np.nan]
        h["estimates/cfr"][1, :, 0] = np.nan
        h["estimates/decoded_bits"][0] = 0
        h["estimates/decoded_bits"][1] = 255
        h["sampling/cp_sufficient"][:] = True
        h["sampling/cp_sufficient"][0, :, 2] = False

    sample = _mutate(cohort / "iq", tmp_path / "modified", edit)
    summary = build_observation_qa([sample], tmp_path / "out", block_frames=1)
    stats = summary["totals"]
    assert (stats["frames"], stats["members"]) == (2, 4)
    assert stats["estimation_success"] == 3 and stats["frames_partial"] == 1
    assert stats["failure_reasons"] == {"lost<&": 1}
    assert stats["decoder"] == {
        "members": 4,
        "completed": 2,
        "crc_pass": 1,
        "crc_fail": 1,
        "error": 1,
        "not_run": 1,
        "crc_failure_rate": 0.5,
    }
    assert stats["cp"] == {
        "frames": 2,
        "insufficient_frames": 1,
        "antenna_symbols": 56,
        "insufficient_antenna_symbols": 2,
    }
    anomalies = pq.read_table(tmp_path / "out" / "anomalies.parquet").to_pylist()
    assert len(anomalies) == stats["anomaly_rows"] == 4
    assert {x["reason"] for x in anomalies} == {"cp_insufficient", "lost<&", "error", "crc_fail"}
    frame = next(x for x in anomalies if x["scope"] == "frame")
    assert frame["member"] is None and frame["link_id"] is None
    assert frame["first_symbol"] == 2 and frame["first_rx_ant"] == 0
    crc = next(x for x in anomalies if x["reason"] == "crc_fail")
    assert crc["member"] == 1 and crc["row"] == 0 and crc["link_id"] == 1 << 32
    assert crc["group_id"] == 0 and crc["estimation_success"]
    assert "lost&lt;&amp;" in (tmp_path / "out" / "index.html").read_text()
    second = build_observation_qa([sample], tmp_path / "other", block_frames=17)
    assert second == summary


def test_all_failed_does_not_hide_members(cohort, tmp_path):
    def edit(h):
        h["status/estimation_success"][:] = False
        h["status/failure_reason"][:] = "failed"
        h["estimates/cfr"][:] = np.nan

    sample = _mutate(cohort / "joint", tmp_path / "failed", edit)
    stats = build_observation_qa([sample], tmp_path / "report")["totals"]
    assert stats["frames_no_estimate"] == 2 and stats["frames_partial"] == 0
    assert stats["estimation_rate"] == 0 and stats["failure_reasons"] == {"failed": 4}
    assert stats["anomaly_rows"] == 4


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("duplicate", "duplicate observation"),
        ("second_storage", "duplicate observation"),
        ("tampered", "checksum"),
        ("trial", "trial ID"),
        ("frame", "frame ID"),
        ("grid", "grid misalignment"),
        ("clock", "axes differ"),
        ("link", "receiver"),
        ("group", "joint plan"),
    ],
)
def test_reject_invalid_or_repeated_publications_atomically(cohort, tmp_path, case, match):
    first = cohort / "clean"
    source = first
    if case == "duplicate":
        second = first
    elif case == "second_storage":
        second = cohort / case
    elif case == "tampered":
        second = tmp_path / "tampered"
        shutil.copytree(cohort / "noisy", second)
        with (second / "obs.h5").open("ab") as f:
            f.write(b"damaged")
    else:
        if case == "clock":
            first = cohort / "noisy"
        source = cohort / ("joint" if case == "group" else "repeat")
        key, value = {
            "trial": ("index/trial_id", 99),
            "frame": ("index/frame_id", 99),
            "clock": ("axes/time_s", [0.0, 0.2]),
            "group": ("index/group_id", 2),
            "grid": ("axes/frequencies_hz", 3.5e9 + (np.arange(48) - 24) * 30e3 + 1),
            "link": ("index/link_id", [1, 2, 1, 2]),
        }[case]
        second = _mutate(
            source, tmp_path / "fault", lambda h: h[key].__setitem__(slice(None), value)
        )
    out = tmp_path / "qa"
    with pytest.raises(ValueError, match=match):
        build_observation_qa([first, second], out)
    assert not out.exists() and not list(tmp_path.glob(".qa-*"))


def test_reject_empty_nested_and_existing_output(cohort, tmp_path):
    sample = cohort / "clean"
    with pytest.raises(ValueError):
        build_observation_qa([], tmp_path / "qa")
    with pytest.raises(ValueError):
        build_observation_qa([sample], tmp_path / "qa", block_frames=0)
    with pytest.raises(ValueError, match="outside"):
        build_observation_qa([sample], sample / "inside")
    with pytest.raises(FileExistsError):
        build_observation_qa([sample], tmp_path)

"""CPU-only physical QA of small synthetic A publications."""

import json
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_channel_witness import _analytic
from test_split_identity import _released

from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.io.stage_contract import PRODUCTS
from sionna_measurement_sim.io.stage_store import checksum, publish_truth, write_record
from sionna_measurement_sim.postprocess import physical_qa as qa


def _plan(tmp_path, data):
    data.recipe["spec"] = TruthSpec(
        input=dict(scene_id="room", coordinate_system="xyz"),
        direction="downlink",
        grid=dict(carrier_hz=1e8, count=3, spacing_hz=25e6),
        ue=dict(num_rows=2),
        snapshots=2,
        sampling_hz=8,
        products=data.products,
    ).model_dump(mode="json")
    data.fields["devices/rx_positions_m"] = np.array([[3, 4, 0], [0, 0, 6]], float)
    ref = publish_truth(tmp_path / "T", data)
    item = dict(
        scene_id="room",
        split="train",
        truth_dir="T",
        manifest_sha256=ref.manifest_sha256,
        expected_links=2,
    )
    plan = tmp_path / "plan.json"
    write_record(plan, dict(scenes=[item]))
    return plan


def _read(plan, out, block=1):
    report = qa.build_physical_qa(plan, out, plan_sha256=checksum(plan), block_links=block)
    assert report == json.loads((out / "summary.json").read_bytes())
    assert all(checksum(out / name) == pin for name, pin in report["files"].items())
    rows = pq.read_table(out / "links.parquet", use_threads=False).to_pylist()
    assert len(rows) == report["totals"]["links"]
    for key, hist in report["totals"]["histograms"].items():
        assert sum(hist["bins"]) == hist["count"] == sum(r[key] is not None for r in rows)
        assert hist["count"] + hist["missing"] == len(rows)
    return report, rows


def test_physics_and_scene_local_preview(tmp_path):
    data = _analytic()
    data.fields["scene/map_id"] = np.asarray("</script><unsafe>")
    plan = _plan(tmp_path, data)
    out = tmp_path / "result"
    report, (a, b) = _read(plan, out)
    assert report["totals"]["mean_cfr_power_linear"] == pytest.approx(0.5)
    assert report["totals"]["los_fraction"] == 1
    assert a["distance_m"] == 5 and a["bs_id"] == 0 and a["ue_id"] == 1
    assert a["delay_source"] == "cir" and a["first_delay_ns"] == pytest.approx(2.5)
    assert a["first_range_m"] == pytest.approx(0.749481145)
    assert a["excess_range_m"] == pytest.approx(0.749481145 - 5)
    assert a["rms_delay_ns"] == 0 and a["mean_cfr_gain_db"] == pytest.approx(0)
    assert b["distance_m"] == 6 and b["path_count"] == 2 and b["status"] == "zero_cfr"
    assert b["mean_cfr_gain_db"] is None and b["mean_cfr_power_linear"] == 0
    assert b["rms_delay_ns"] == 0 and b["path_group"] == "los" and b["nlos_exists"]
    scene = report["scenes"][0]
    assert scene["occupied_xy_cells"] == 2 and scene["ue_by_geometric_bs_count"] == {"1": 2}
    page = (out / "index.html").read_text()
    assert "__DATA__" not in page and "<unsafe>" not in page
    payload = json.loads(page.split('id="payload">')[1].split("</script>")[0])
    assert payload["report"]["scenes"] == report["scenes"]
    assert [p["link_id"] for p in payload["samples"][0]] == ["1", "2"]
    assert _read(plan, tmp_path / "wide", 32) == (report, [a, b])


@pytest.mark.parametrize("product", ["cir", "paths"])
def test_weighted_spread_without_cfr(tmp_path, product):
    data = _analytic()
    f = data.fields
    for k in set(data.products) - {product}:
        for field in PRODUCTS[k]:
            del f[field]
    if product == "cir":
        f["channel/cir/delays_s"][:, 1, ..., 1] = 6.5e-9
        f["channel/cir/coefficients"][:, 1, ..., 1] *= 2
    else:
        f["paths/tau_s"][1, ..., 1] = 6.5e-9
        f["paths/a"][1, ..., 1] *= 2
    f["quality/incoherent_path_power_db"][1] = 10 * np.log10(5)
    plan = _plan(tmp_path, replace(data, products=(product,)))
    report, (a, b) = _read(plan, tmp_path / "result")
    assert a["delay_source"] == product and a["rms_delay_ns"] == 0
    assert b["first_delay_ns"] == pytest.approx(2.5)
    assert b["rms_delay_ns"] == pytest.approx(1.6)
    assert b["mean_cfr_power_linear"] is None and b["nonzero_cfr_snapshots"] is None
    assert report["totals"]["zero_cfr_links"] is None
    assert report["totals"]["cfr_links"] == 0


def test_multiscene_uplink_cfr_only(tmp_path):
    report, rows = _read(_released(tmp_path, different_mesh=True), tmp_path / "result")
    assert [s["scene_id"] for s in report["scenes"]] == ["west", "east"]
    assert rows[1]["ue_id"] == 0 and rows[1]["bs_id"] == 1
    for s in report["scenes"]:
        assert s["ue_count"] == 1 and s["bs_count"] == 2
        assert s["ue_by_geometric_bs_count"] == {"2": 1}
        assert s["delay_source"] is None
    assert all(r["first_delay_ns"] is None and r["rms_delay_ns"] is None for r in rows)


def test_zero_snapshots_and_absent_path(tmp_path):
    data = _analytic()
    f = data.fields
    for k in PRODUCTS["paths"] | PRODUCTS["cir"]:
        del f[k]
    f["quality/los_exists"][:] = False
    f["quality/nlos_exists"][:] = [True, False]
    f["quality/path_count"][1] = 0
    f["quality/geometric_exists"][1] = False
    f["channel/cfr"][0, 0] = 0
    f["quality/mean_cfr_power_db"][0, 0] = -np.inf
    f["quality/nonzero"][0, 0] = False
    plan = _plan(tmp_path, replace(data, products=("cfr",)))
    report, (a, b) = _read(plan, tmp_path / "result")
    assert a["path_group"] == "nlos_only" and a["mean_cfr_power_linear"] == pytest.approx(0.5)
    assert a["nonzero_cfr_snapshots"] == 1
    assert b["status"] == "no_path" and b["incoherent_path_power_db"] is None
    assert report["scenes"][0]["ue_by_geometric_bs_count"] == {"0": 1, "1": 1}
    assert report["by_path_group"]["no_path"]["links"] == 1


def test_plan_and_cross_split_fail_closed(tmp_path):
    plan = _released(tmp_path)
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="plan file digest"):
        qa.build_physical_qa(plan, out, plan_sha256="0" * 64)
    with pytest.raises(ValueError, match="cross-split copy"):
        _read(plan, out)
    assert not out.exists()


@pytest.mark.parametrize("changed", ["plan.json", "index.html", "truth.h5"])
def test_change_during_publication(tmp_path, monkeypatch, changed):
    plan = _plan(tmp_path, _analytic())
    out = tmp_path / "bad"

    def write_then_mutate(path, record):
        write_record(path, record)
        target = {
            "plan.json": plan,
            "index.html": path.parent / "index.html",
            "truth.h5": tmp_path / "T/truth.h5",
        }[changed]
        with target.open("ab") as f:
            f.write(b" ")

    monkeypatch.setattr(qa, "write_record", write_then_mutate)
    with pytest.raises(ValueError, match="changed"):
        _read(plan, out)
    assert not out.exists()

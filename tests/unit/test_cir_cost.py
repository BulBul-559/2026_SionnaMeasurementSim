"""Synthetic MIMO publications with analytic CFR. No propagation solver or device."""

import json

import numpy as np
import pytest
from test_stage_contract import fixture

from sionna_measurement_sim.benchmark import cir_cost as cost
from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.compact_cir import CIRRows
from sionna_measurement_sim.io.stage_store import checksum, publish_truth, write_record


def test_per_link_errors_use_full_mimo_norm_and_absolute_weak_gate():
    a = np.zeros((4, 2, 2, 3), complex)
    a[1, 0, 0, 0] = cost.WEAK_PEAK
    a[2:, 0, 0, 0], a[2:, 1, 1, 2] = 3j, 4
    b = a.copy()
    b[:, 0, 1, 2] = [cost.ABS_LIMIT, 2 * cost.ABS_LIMIT, 4 * cost.REL_LIMIT, 6 * cost.REL_LIMIT]
    rows = cost.errors(a, b)
    assert [x["passed"] for x in rows] == [True, False, True, False]
    assert rows[0]["relative_l2"] is rows[1]["relative_l2"] is None
    assert rows[2]["relative_l2"] == pytest.approx(4 * cost.REL_LIMIT / 5)
    assert rows[3]["max_abs"] == pytest.approx(6 * cost.REL_LIMIT)
    for bad in (b[:1], b[0], np.full_like(a, np.nan)):
        with pytest.raises(ValueError):
            cost.errors(a, bad)


def _publish(folder, name):
    spec = TruthSpec(
        input={"scene_id": name},
        grid={"carrier_hz": 3.5e9, "count": 48, "spacing_hz": 30_000},
        bs={"num_cols": 2},
        ue={"num_cols": 2},
        products=("cfr", "cir"),
    )
    f = fixture().fields
    ids = np.array([7, 1, 8, 3, 2], np.int64)
    n = len(ids)
    f["links/scene_id"] = np.repeat(name, n)
    f["links/tx_id"] = ids
    f["links/rx_id"] = np.zeros(n, np.int64)
    f["links/link_id"] = ids << 32
    for role in ("tx", "rx"):
        f[f"devices/{role}_array_shape"] = [1, 2]
        for field in ("positions_m", "orientation_rad"):
            f[f"devices/{role}_{field}"] = np.zeros((n, 3))

    # One path per pair except the entirely empty first link. Leave a second
    # padded path on all pairs. Link one has a finite but very weak channel.
    gains = np.array([0, 1e-14, 1j, -2, 3 + 4j], np.complex64)
    active = gains != 0
    amplitude = gains[:, None, None] * np.array([[1, 2j], [-1j, 3]], np.complex64)
    delay = ids[:, None, None].astype(np.float64) * 1e-8
    valid = np.zeros((1, n, 2, 2, 2), bool)
    valid[0, ..., 0] = active[:, None, None]
    a = np.zeros(valid.shape, np.complex64)
    tau = np.zeros(valid.shape)
    a[0, ..., 0], tau[0, ..., 0] = amplitude, delay
    f["channel/cir/coefficients"], f["channel/cir/delays_s"], f["channel/cir/valid"] = a, tau, valid
    offsets = (np.arange(48) - 24) * 30000
    direct = amplitude[..., None] * np.exp(-2j * np.pi * delay[..., None] * offsets)
    cfr = f["channel/cfr"] = direct[None].astype("c8")
    f["quality/geometric_exists"] = f["quality/los_exists"] = active
    f["quality/nlos_exists"] = np.zeros(n, bool)
    f["quality/path_count"] = active.astype("i4")
    f["quality/finite"] = np.ones((1, n), bool)
    f["quality/nonzero"] = active[None]
    power = np.mean(np.abs(cfr.astype("c16")) ** 2, axis=(2, 3, 4))
    with np.errstate(divide="ignore"):
        f["quality/mean_cfr_power_db"] = 10 * np.log10(power)
    f["quality/incoherent_path_power_db"] = 10 * np.log10(np.maximum(power[0], 1e-30))
    recipe = dict(
        spec=spec.model_dump(mode="json"),
        coefficient_reference="baseband_including_carrier_phase",
        gain_normalization="none",
    )
    ref = publish_truth(folder / name, TruthData(f, recipe, spec.products))
    return dict(
        scene_id=name,
        truth_dir=name,
        split="train",
        expected_links=n,
        manifest_sha256=ref.manifest_sha256,
    )


def _plan(tmp_path):
    folder = tmp_path / "parent"
    entries = [_publish(folder, name) for name in ("z", "a")]
    plan = folder / "plan.json"
    write_record(plan, {"scenes": entries})
    return plan


def test_full_publish_reconstruction_order_and_aggregation(tmp_path):
    plan = _plan(tmp_path)
    output = tmp_path / "cost"
    result = cost.run(plan, checksum(plan), output)
    report = json.loads((output / "report.json").read_bytes())
    assert report["summary"] == result and report["plan_sha256"] == checksum(plan)
    assert result["failed"] == 0 and result["weak"] == 4 and result["links"] == 10
    assert result["relative_l2"]["max"] < cost.REL_LIMIT
    assert json.loads((output / "qa/summary.json").read_bytes())["zero_cfr"] == 2
    records = report["scenes"]
    assert [r["scene_id"] for r in records] == ["z", "a"]
    for j, r in enumerate(records):
        assert r["archive_manifest_sha256"] == checksum(output / f"compact-{j}/manifest.json")
        assert r["active_paths"] == 16 and r["empty_rows"] == 4
        assert r["padding_fraction"] == pytest.approx(0.6)
        assert [x["row"] for x in r["errors"]] == list(range(5))
        assert [x["link_id"] for x in r["errors"]] == [i << 32 for i in (7, 1, 8, 3, 2)]
        for rep in range(3):
            chunks = [t["links"] for t in r["timers"] if t["repeat"] == rep]
            assert list(map(len, chunks)) == [4, 1]
            assert (
                chunks[0] + chunks[1] == np.random.default_rng(4115 + rep).permutation(5).tolist()
            )
    for key in ("cfr", "dense", "compact"):
        assert result["payload_bytes"][key] == sum(r[key]["allocated"] for r in records)
    for key, mean in result["ms_per_pass"].items():
        assert mean == pytest.approx(sum(t[key] for r in records for t in r["timers"]) / 3)


def test_plan_and_parent_pins(tmp_path):
    plan = _plan(tmp_path)
    output = tmp_path / "cost"
    with pytest.raises(ValueError, match="digest"):
        cost.run(plan, "0" * 64, output)
    bad = json.loads(plan.read_bytes())
    bad["scenes"][0]["manifest_sha256"] = bad["scenes"][1]["manifest_sha256"]
    other = plan.with_name("wrong.json")
    write_record(other, bad)
    with pytest.raises(ValueError, match="digest|pin"):
        cost.run(other, checksum(other), output)
    assert not output.exists()


def test_order_dependent_reconstruction_not_published(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    original = CIRRows.cfr
    calls = 0

    def drift(self, freq):
        nonlocal calls
        calls += 1
        result = original(self, freq)
        if calls == 3:  # first batch of second permutation
            result[0, 0] += 1
        return result

    monkeypatch.setattr(CIRRows, "cfr", drift)
    with pytest.raises(ValueError, match="order"):
        cost.run(plan, checksum(plan), tmp_path / "cost")
    assert not (tmp_path / "cost").exists()


@pytest.mark.parametrize("products", [("cfr",), ("cir",), ("cfr", "cir")])
def test_preflight_and_all_empty_path_width(tmp_path, products):
    f = fixture().fields
    for key in ("geometric_exists", "los_exists", "nlos_exists", "path_count"):
        f["quality/" + key].fill(0)
    f["quality/incoherent_path_power_db"].fill(-300)
    if "cir" in products:
        for key, dtype in (("coefficients", "c8"), ("delays_s", "f8"), ("valid", "?")):
            f["channel/cir/" + key] = np.empty((1, 2, 1, 1, 0), dtype=dtype)
    if "cfr" in products:
        f["channel/cfr"].fill(0)
        f["quality/nonzero"].fill(False)
        f["quality/mean_cfr_power_db"].fill(-np.inf)
    else:
        for key in (
            "channel/cfr",
            "quality/nonzero",
            "quality/mean_cfr_power_db",
            "quality/finite",
        ):
            del f[key]
    spec = TruthSpec(
        input={"scene_id": "analytic"},
        products=products,
        grid={"carrier_hz": 3.5e9, "count": 48, "spacing_hz": 30_000},
    )
    recipe = dict(
        spec=spec.model_dump(mode="json"),
        coefficient_reference="baseband_including_carrier_phase",
        gain_normalization="none",
    )
    folder = tmp_path / "source"
    ref = publish_truth(folder / "T", TruthData(f, recipe, products))
    plan = folder / "plan.json"
    write_record(
        plan,
        {
            "scenes": [
                dict(
                    scene_id="analytic",
                    split="train",
                    truth_dir="T",
                    manifest_sha256=ref.manifest_sha256,
                )
            ]
        },
    )
    output = tmp_path / "cost"
    if len(products) == 1:
        with pytest.raises(ValueError, match="both CFR and CIR"):
            cost.run(plan, checksum(plan), output)
        assert not output.exists()
    else:
        summary = cost.run(plan, checksum(plan), output)
        assert summary["weak"] == 2 and summary["failed"] == 0 and summary["relative_l2"] is None
        scene = json.loads((output / "report.json").read_bytes())["scenes"][0]
        assert scene["padding_fraction"] is None and scene["active_paths"] == 0

"""Small Front3D facsimile. No external scenes, installed split or ray tracer."""

import json

import h5py
import numpy as np
import pytest
from test_stage_contract import fixture
from test_vision_cohort import _PICK, _TRAIN, _VAL, _columns, _room

from sionna_measurement_sim.benchmark import vision_cohort
from sionna_measurement_sim.benchmark import vision_native as native
from sionna_measurement_sim.io.stage_store import checksum, publish_truth, write_record
from sionna_measurement_sim.training.stage_view import TrainingView

_COUNTS = dict(total=32, both=27, old_only=2, fresh_only=2, neither=1)


def _truth(name):
    data = fixture(legacy=True)
    f = data.fields
    tx, rx = np.repeat(_PICK, 4), np.tile(np.arange(4), 8)
    for axis, ids, height, shape in (("tx", tx, 1, [1, 2]), ("rx", rx, 2, [4, 4])):
        f[f"links/{axis}_id"] = ids
        f[f"devices/{axis}_positions_m"] = np.column_stack([ids, ids + 1, np.full(32, height)])
        f[f"devices/{axis}_orientation_rad"] = np.zeros((32, 3))
        f[f"devices/{axis}_array_shape"] = shape
    f["links/link_id"] = (tx << 32) | rx
    f["links/scene_id"] = np.repeat(name, 32)
    f["scene/coordinate_system"] = "scene_local_xyz_m"
    f["axes/frequencies_hz"] = 3488495000 + np.arange(768) * 30000
    f["axes/bandwidth_hz"] = 23040000
    for key in list(f):
        if key.startswith("quality/"):
            f[key] = np.repeat(f[key][..., :1], 32, axis=-1)
    # Old archive excludes 0..2. New truth drops 0 and 4 on power and
    # 5 on a valid zero channel. Row 3 is exactly -117 dB in both.
    power = np.full(32, -90.0)
    power[[0, 4]] = -118
    power[3] = -117
    power[5] = -np.inf
    f["quality/nonzero"] = np.isfinite(power)[None]
    f["quality/mean_cfr_power_db"] = power[None]
    gains = (10 ** (power / 20)).astype("c8")
    f["channel/cfr"] = np.broadcast_to(gains[None, :, None, None, None], (1, 32, 16, 2, 768))
    return data


@pytest.fixture
def alignment(tmp_path):
    with h5py.File(tmp_path / "tiny.h5", "w", driver="core", backing_store=False) as h:
        for key, value in _truth(_TRAIN).fields.items():
            if key == "channel/cfr":
                h.create_dataset(key, shape=value.shape, dtype="c8")
            else:
                h[key] = value.astype("S") if key == "links/scene_id" else value
        # Old physical order is deliberately unrelated to TX-major order.
        side = {name: x[::-1].copy() for name, x in _columns().items()}
        side["link_id"] = np.arange(55)
        eligible = np.flatnonzero(side["valid_mask"] & (side["csi_power_db"] >= -117))
        source = dict(scene_id=_TRAIN, selected_ue_ids=_PICK.copy())
        yield h, side, eligible, source, dict(global_start=100, legacy_global_start=2020), 64


def test_threshold_intersection_and_distinct_identifiers(alignment):
    links, counts = native.align(*alignment)
    assert counts == _COUNTS
    assert [r["truth_row"] for r in links] == [3, *range(6, 32)]
    for link in links:
        k = link["truth_row"]
        ue, bs = _PICK[k // 4], k % 4
        local = 54 - (5 * ue + bs)
        assert link == dict(
            truth_row=k,
            ue_id=ue,
            bs_id=bs,
            local_link_index=local,
            global_link_id=100 + local,
            view_position=64 + k,
            target_xy=[ue, ue + 1],
            bs=[bs, bs + 1, 2],
        )


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate_old",
        "missing_old",
        "old_id",
        "duplicate_pick",
        "wrong_link",
        "wrong_order",
        "scene",
        "frequency",
        "coordinates",
        "direction",
        "time",
        "tx_pos",
        "rx_pos",
        "target_xy",
        "finite",
        "nan",
        "positive_inf",
        "wrong_zero",
        "wrong_nonzero",
        "empty",
    ],
)
def test_reject_wrong_identity_axes_or_power(alignment, problem):
    t, side, eligible, source, _, _ = alignment
    # Old row 51 is UE 0, BS 3, directly on the common threshold.
    if problem == "duplicate_old":
        side["bs_id"][51] = 2
    elif problem == "missing_old":
        side["ue_id"][51] = 100
    elif problem == "old_id":
        side["link_id"][51] = 0
    elif problem == "duplicate_pick":
        source["selected_ue_ids"][0] = 2
    elif problem == "wrong_link":
        t["links/link_id"][3] = 51
    elif problem == "wrong_order":
        t["links/rx_id"][3] = 2
    elif problem == "scene":
        source["scene_id"] = _VAL
    elif problem == "frequency":
        t["axes/frequencies_hz"][:] -= 15000
    elif problem == "coordinates":
        t["scene/coordinate_system"][()] = "other"
    elif problem == "direction":
        t["links/direction"][()] = "downlink"
    elif problem == "time":
        t["axes/time_s"][0] = 1
    elif problem in {"tx_pos", "rx_pos", "target_xy"}:
        side[problem][51, 0] += 1
    elif problem == "finite":
        t["quality/finite"][0, 1] = False
    elif problem == "empty":
        eligible[:] = 54
    else:
        i, v = {
            "nan": (3, np.nan),
            "positive_inf": (3, np.inf),
            "wrong_zero": (5, -120),
            "wrong_nonzero": (3, -np.inf),
        }[problem]
        t["quality/mean_cfr_power_db"][0, i] = v
    with pytest.raises(ValueError, match="endpoint|V3|nonfinite|no common"):
        native.align(*alignment)


def _setup(tmp_path, monkeypatch, problem=None):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "archive"
    selection = tmp_path / "selection"
    selection.mkdir()
    plan = tmp_path / "A/plan.json"
    jobs, sources, inventory, entries = [], [], {}, []
    rooms = [(_TRAIN, "train")]
    if not problem:
        rooms += [(_VAL, "val"), ("front3d_0003", "train")]
    for i, (name, split) in enumerate(rooms):
        row = _room(root, name, split)
        row.update(global_start=100 + 55 * i, legacy_global_start=2020 + 55 * i)
        inventory[name] = row
        job, source = vision_cohort._row(root, row)
        jobs.append(job)
        sources.append(source)
        data = _truth(name)
        data.recipe.update(
            spec=job["spec"],
            inputs=source["inputs"] if problem != "inputs" else {},
            links="tx_major_rx_minor",
            gain_normalization="none",
            coefficient_reference="baseband_including_carrier_phase",
        )
        ref = publish_truth(plan.parent / name, data)
        entries.append(
            dict(
                truth_dir=name,
                scene_id=name,
                split=split if problem != "split" else "val",
                expected_links=32,
                manifest_sha256=ref.manifest_sha256,
            )
        )
    write_record(plan, {"scenes": entries})
    frozen = {"scenes": jobs}
    expected = dict(reference_sha256="ref-pin", sources=sources)
    monkeypatch.setattr(native, "prepare", lambda *_: (frozen, expected, inventory))
    write_record(selection / "jobs.json", frozen)
    proof = dict(expected, jobs_sha256=checksum(selection / "jobs.json"))
    if problem == "proof":
        proof["reference_sha256"] = "other"
    write_record(selection / "proof.json", proof)
    return dict(
        root=root,
        reference=tmp_path / "ref",
        factory=tmp_path / "factory",
        pin="ref-pin",
        selection=selection,
        proof_pin=checksum(selection / "proof.json"),
        plan=plan,
        plan_pin=checksum(plan),
        output=tmp_path / "out",
    )


def test_published_index_can_read_split_offsets_and_repeated_positions(tmp_path, monkeypatch):
    args = _setup(tmp_path, monkeypatch)
    result = native.build(**args)
    out = args["output"]
    assert checksum(out / "cohort.json") == result["sha256"]
    meta = json.loads((out / "cohort.json").read_bytes())
    assert meta["split_sizes"] == {"train": 64, "val": 32}
    for i, scene in enumerate(meta["scenes"]):
        assert scene["counts"] == _COUNTS
        assert (
            scene["global_start"] == 100 + 55 * i and scene["legacy_global_start"] == 2020 + 55 * i
        )
        first = scene["links"][0]
        assert first["global_link_id"] == 103 + 55 * i
        assert first["view_position"] == [3, 3, 35][i]
        with TrainingView(out / "index", meta["index_sha256"], split=scene["split"]) as view:
            positions = [first["view_position"]] * 2
            assert [x["scene_id"] for x in view.identities(positions)] == [scene["scene_id"]] * 2
            np.testing.assert_allclose(view.read(positions).cfr, 10 ** (-117 / 20), rtol=1e-6)


@pytest.mark.parametrize("problem", ["proof", "split", "inputs", "plan_pin", "late_change"])
def test_invalid_or_changed_source_never_published(tmp_path, monkeypatch, problem):
    args = _setup(tmp_path, monkeypatch, problem)
    if problem == "plan_pin":
        args["plan_pin"] = "0" * 64
    elif problem == "late_change":
        original = native.build_index

        def changed(*a, **kw):
            pin = original(*a, **kw)
            path = args["selection"] / "jobs.json"
            path.write_bytes(path.read_bytes() + b"\n")
            return pin

        monkeypatch.setattr(native, "build_index", changed)
    with pytest.raises(ValueError, match="provenance|wrong T source|changed"):
        native.build(**args)
    assert not args["output"].exists()

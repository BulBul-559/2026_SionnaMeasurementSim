"""Generated EnvMIMO-like metadata only. No external references or CFR reads."""

import hashlib
import json
import os
from collections import Counter
from copy import deepcopy

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.benchmark import scene_plan as plans
from sionna_measurement_sim.io.envmimo_reference import _inventory, inspect_open_scene
from sionna_measurement_sim.io.stage_store import digest


def _scene(root, number, links, before, offset, split, *, few_bs=False):
    sid = f"synthetic_{99 - number:02d}"
    row = {"scene_id": sid, "split": split, "num_links": links,
           "global_start": before, "legacy_global_start": before + offset,
           "h5_path": f"scenes/{sid}.h5", "valid_link_count": links - 1}
    p = root / row["h5_path"]
    ids = np.arange(links, dtype="<i8")
    with h5py.File(p, "w") as h:
        h["scene_id"] = sid
        for key, value in (("tx_role", "ue"), ("rx_role", "bs"), ("phy_link_direction", "uplink")):
            h[f"link/{key}"] = value
        h["frequency/frequencies_hz"] = 3488495000.0 + np.arange(768) * 30000
        h.create_dataset("cfr", shape=(links, 16, 2, 768), dtype="complex64")
        h["link_id"] = ids
        h["ue_id"] = ids // 4 + 7
        h["bs_id"] = ids % (3 if few_bs else 4) + 11
        h["valid_mask"] = ids != links - 1
        h["csi_power_db"] = np.where(ids == links - 2, -118.0, -117.0).astype("f4")
        h["tx_pos"] = h["rx_pos"] = np.zeros((links, 3), dtype="<f4")
        h["target_xy"] = np.zeros((links, 2), dtype="<f4")
        row.update(inspect_open_scene(h, row)[2])
    row.update(output_bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
    return row


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "scenes").mkdir(parents=True)
    inventory, start = [], 0
    # 6 and 9 are adjacent train scenes across the gap, but have only three BSs.
    for i, n in enumerate([8, 12, 16, 20, 24, 36, 28, 16, 20, 32, 40, 12, 16, 20, 24, 8]):
        split = {7: "val", 8: "test"}.get(i, "train")
        row = _scene(root, i, n, start, 0 if i < 8 else 1920, split, few_bs=i in (6, 9))
        inventory.append(row)
        start += n
    get = h5py.Dataset.__getitem__

    def side_only(ds, *args, **kwargs):
        assert ds.name != "/cfr"
        assert ds.file.mode == "r"
        return get(ds, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", side_only)
    return root, inventory


def _freeze(data, **options):
    defaults = dict(scene_count=6, rows_per_scene=8, batch_size=8, seed=4115)
    return plans.freeze_plan(*data, **(defaults | options))


def test_read_only_stratified_no_leakage_and_exact_order(tiny):
    root, inventory = tiny
    forbidden = (0, 7, 8, 15)
    for i in forbidden:
        # A forbidden or obviously undersized source must never be opened.
        (root / inventory[i]["h5_path"]).unlink()
    before = {p: p.read_bytes() for p in (root / "scenes").iterdir()}
    plan = _freeze(tiny)
    assert plan["samples"] == 48 and plan["prefiltered"] == {"0": 1, "1920": 1}
    assert plan["scenes"][:2] == [inventory[i]["scene_id"] for i in (6, 9)]
    assert {r["size_tier"] for r in plan["scene_summary"]} == {"small", "medium", "large"}
    assert all(r["split"] == "train" for r in plan["scene_summary"])
    assert plan == _freeze((root, list(reversed(inventory))))
    assert plan == json.loads(json.dumps(plan, allow_nan=False))
    assert plan["order_sha256"] == digest(plan["batches"])
    assert plan["inventory_sha256"] == hashlib.sha256(
        _inventory(sorted(inventory, key=lambda r: r["scene_id"]))
    ).hexdigest()
    assert plan["order_sha256"] != _freeze(tiny, seed=27)["order_sha256"]
    plans.verify_plan(root, inventory, plan, expected_sha256=plan["plan_sha256"])
    assert all(p.read_bytes() == value for p, value in before.items())
    meta = {r["scene_id"]: r for r in inventory}
    ids, seen = set(), Counter()
    for b, batch in enumerate(plan["batches"]):
        for j, (s, i) in enumerate(batch):
            assert i < meta[s]["num_links"] - 2
            gid = plan["global_ids"][b][j]
            assert gid == meta[s]["global_start"] + i and gid not in ids
            assert meta[s]["legacy_global_start"] + i == plan["legacy_global_ids"][b][j]
            n_bs = 3 if s in {inventory[6]["scene_id"], inventory[9]["scene_id"]} else 4
            assert (plan["ue_ids"][b][j], plan["bs_ids"][b][j]) == (i // 4 + 7, i % n_bs + 11)
            ids.add(gid)
            seen[s] += 1
    assert seen == {s: 8 for s in plan["scenes"]}


def test_grouped_candidates_are_skipped_explicitly_and_never_split(tiny):
    root, inv = tiny
    plan = _freeze(tiny, grouped=True, batch_size=12, scene_count=7)
    assert plan["scenes"][:2] == [inv[j]["scene_id"] for j in (5, 10)]
    assert [r["scene_id"] for r in plan["skipped"]] == [inv[j]["scene_id"] for j in (6, 9)]
    assert all(r["eligible_ues"] == 0 for r in plan["skipped"])
    assert [len(b) for b in plan["batches"]] == [12, 12, 12, 12, 8]
    used = set()
    for i, batch in enumerate(plan["batches"]):
        for j in range(0, len(batch), 4):
            sl = slice(j, j + 4)
            s, ue = batch[j][0], plan["ue_ids"][i][j]
            assert (s, ue) not in used
            used.add((s, ue))
            assert all(key[0] == s for key in batch[sl])
            assert plan["ue_ids"][i][sl] == [ue] * 4
            assert len(set(plan["bs_ids"][i][sl])) == 4
    assert len(used) == 14
    plans.verify_plan(root, inv, plan)
    with pytest.raises(ValueError, match="insufficient"):
        _freeze(tiny, scene_count=11, grouped=True)


def test_grouped_exhaustion_recorded_within_stratum(tiny):
    root, rows = tiny
    # Leave no four-BS groups among unshifted small scenes.
    for j in (1, 2):
        rows[j] = _scene_with_three_bs(root, rows[j])
    plan = _freeze(tiny, scene_count=8, grouped=True)
    assert {"offset": 0, "size_tier": "small"} in plan["exhausted_strata"]
    rejected = {r["scene_id"] for r in plan["skipped"]}
    assert {rows[j]["scene_id"] for j in (1, 2)} <= rejected
    assert len(plan["scenes"]) == 8


def _scene_with_three_bs(root, row):
    path = root / row["h5_path"]
    with h5py.File(path, "r+") as f:
        f["bs_id"][:] = 0
    with h5py.File(path, "r") as f:
        evidence = inspect_open_scene(f, row)[2]
    return row | evidence | {"mtime_ns": path.stat().st_mtime_ns}


@pytest.mark.parametrize("options", [
    {"grouped": True, "batch_size": 10}, {"grouped": True, "rows_per_scene": 5},
    {"scene_count": 1}, {"scene_count": 100}, {"batch_size": 0}, {"rows_per_scene": 300},
    {"seed": -1}, {"seed": True}, {"grouped": 1},
])
def test_explicit_failure_never_shrinks_requests(tiny, options):
    with pytest.raises(ValueError):
        _freeze(tiny, **options)


@pytest.mark.parametrize("bad", ["shift", "gap", "duplicate", "symlink", "tamper"])
def test_refuse_bad_inventory_or_hidden_drift(tiny, bad):
    root, rows = tiny
    row = rows[6]
    path = root / row["h5_path"]
    if bad == "shift":
        row["legacy_global_start"] += 1
    elif bad == "gap":
        row["global_start"] += 1
    elif bad == "duplicate":
        rows.append(deepcopy(row))
    elif bad == "symlink":
        path.rename(root / "redirect")
        path.symlink_to(root / "redirect")
    else:
        with h5py.File(path, "r+") as f:
            f["ue_id"][0] = 777
        os.utime(path, ns=(row["mtime_ns"], row["mtime_ns"]))
    with pytest.raises(ValueError):
        _freeze(tiny, grouped=True)


def test_source_rebuild_rejects_resigned_wrong_order(tiny):
    plan = _freeze(tiny)
    pin = plan["plan_sha256"]
    plan["batches"][0].reverse()
    with pytest.raises(ValueError, match="changed"):
        list(plans.rank_batches(plan))
    plan["order_sha256"] = digest(plan["batches"])
    plan.pop("plan_sha256")
    plan["plan_sha256"] = digest(plan)
    with pytest.raises(ValueError, match="pin"):
        plans.verify_plan(*tiny, plan, expected_sha256=pin)
    with pytest.raises(ValueError, match="reproduce"):
        plans.verify_plan(*tiny, plan)


@pytest.mark.parametrize("world", [1, 2, 3, 8])
def test_rank_coverage_cursor_and_masked_padding(tiny, world):
    plan = _freeze(tiny, grouped=True, batch_size=12, scene_count=7)
    combined = []
    for rank in range(world):
        options = {"rank": rank, "world_size": world}
        batches = list(plans.rank_batches(plan, **options))
        combined.extend(batches)
        for i, current in enumerate(batches):
            cursor = json.loads(json.dumps(current["next_cursor"]))
            assert list(plans.rank_batches(plan, **options, cursor=cursor)) == batches[i + 1:]
    ordered = sorted(combined, key=lambda b: b["slot"])
    assert len(combined) % world == 0
    assert [b["slot"] for b in ordered] == list(range(len(combined)))
    assert all(len(b["batch"]) % 4 == 0 for b in combined)
    assert [b["batch"] for b in ordered if not b["padding"]] == plan["batches"]
    assert [b["global_ids"] for b in ordered if not b["padding"]] == plan["global_ids"]
    assert all(b["loss_mask"] == [not b["padding"]] * len(b["batch"]) for b in combined)
    assert sum(sum(b["loss_mask"]) for b in combined) == plan["samples"]


def test_cursor_is_bound_to_plan_rank_step_and_topology(tiny):
    plan = _freeze(tiny)
    cursor = next(plans.rank_batches(plan, rank=0, world_size=2))["next_cursor"]
    with pytest.raises(ValueError, match="cursor"):
        list(plans.rank_batches(plan, rank=1, world_size=2, cursor=cursor))
    with pytest.raises(ValueError, match="cursor"):
        list(plans.rank_batches(plan, cursor=cursor))
    with pytest.raises(ValueError, match="cursor"):
        list(plans.rank_batches(_freeze(tiny, seed=1), world_size=2, cursor=cursor))
    with pytest.raises(ValueError, match="cursor"):
        list(plans.rank_batches(plan, world_size=2, cursor=cursor | {"next_step": 2}))
    with pytest.raises(ValueError, match="rank"):
        list(plans.rank_batches(plan, rank=2, world_size=2))

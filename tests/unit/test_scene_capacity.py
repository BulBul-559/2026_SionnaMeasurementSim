"""Metadata-only release. No scene H5, registry, Parquet, or physical channel is needed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sionna_measurement_sim.benchmark import scene_capacity as cap
from sionna_measurement_sim.io import envmimo_reference as ref
from sionna_measurement_sim.io.stage_store import canonical, digest


def _inventory():
    stop = 0
    rows = []
    for i, (split, count) in enumerate(
        [("train", 2), ("test", 8), ("train", 6), ("train", 7), ("val", 9), ("train", 0)]
    ):
        n = count + 3
        sid = f"room_{i}"
        rows.append(
            dict(
                scene_id=sid,
                split=split,
                h5_path=f"scenes/{sid}.h5",
                num_links=n,
                cfr_shape=[n, 16, 2, 768],
                dtype="complex64",
                output_bytes=n * cap.ROW_BYTES + 512,
                valid_link_count=count + 1,
                m117_count=count,
                global_start=stop,
                legacy_global_start=stop + (1920 if i > 1 else 0),
                mtime_ns=4,
                side_sha256=digest(sid),
            )
        )
        stop += n
    return rows


@pytest.fixture
def release(tmp_path, monkeypatch):
    rows = _inventory()
    monkeypatch.setattr(
        ref, "EXPECTED", {"train": (4, 27, 19, 15), "val": (1, 12, 10, 9), "test": (1, 11, 9, 8)}
    )
    summary = ref._summary(
        dict(
            contract="envmimo3k_m117_reference_v1",
            split=ref.SPLIT,
            inputs=ref.PINS,
            cfr_payload_hashed=False,
            images_hashed=False,
        ),
        rows,
    )
    (tmp_path / "inventory.jsonl").write_bytes(ref._inventory(rows))
    raw = canonical(summary) + b"\n"
    (tmp_path / "reference.json").write_bytes(raw)
    return tmp_path, hashlib.sha256(raw).hexdigest()


def test_preflight_only_two_files_and_reproducible_quotas(release, monkeypatch):
    root, pin = release
    opened = []
    original = Path.read_bytes

    def read(path):
        opened.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    plan = cap.build_plan(root, pin, target_rows=8)
    assert opened == [root / "reference.json", root / "inventory.jsonl"]
    assert not plan["measured"] and not plan["h5_opened"]
    assert plan["planned_unique_rows"] == 8
    assert plan["planned_cfr_bytes"] == 8 * 196608
    assert [(r["scene_id"], r["count"]) for r in plan["allocation"]] == [
        ("room_0", 1),
        ("room_2", 3),
        ("room_3", 4),
    ]
    assert plan["capacity"]["train_m117_rows"] == 15
    assert plan["capacity"]["equal_ceiling"] == dict(
        scenes=2, rows_per_scene=6, rows=12, cfr_bytes=12 * 196608
    )
    cap.verify_plan(root, pin, json.loads(json.dumps(plan)), expected_sha256=plan["plan_sha256"])
    with pytest.raises(ValueError, match="plan pin"):
        cap.verify_plan(root, pin, plan, expected_sha256="0" * 64)
    plan["allocation"][0]["global_start"] += 1
    plan["allocation_sha256"] = digest(plan["allocation"])
    plan["plan_sha256"] = digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    with pytest.raises(ValueError, match="unreproducible"):
        cap.verify_plan(root, pin, plan)


@pytest.mark.parametrize(
    "damage", ["pin", "inventory", "duplicate", "overlap", "offset", "shape", "count", "input"]
)
def test_pins_and_semantic_rejections(release, damage):
    root, pin = release
    if damage == "pin":
        pin = "0" * 64
    elif damage == "inventory":
        (root / "inventory.jsonl").write_bytes(b"")
    else:
        rows = _inventory()
        summary = json.loads((root / "reference.json").read_bytes())
        if damage == "duplicate":
            rows[1].update(scene_id="room_0", h5_path="scenes/room_0.h5")
        elif damage == "overlap":
            rows[1]["global_start"] -= 1
        elif damage == "offset":
            rows[2]["legacy_global_start"] += 1
        elif damage == "shape":
            rows[2]["cfr_shape"][-1] = 767
        elif damage == "count":
            rows[0]["m117_count"] -= 1
        else:
            summary["inputs"]["manifest.json"] = "a" * 64
        data = ref._inventory(rows)
        summary["inventory_sha256"] = hashlib.sha256(data).hexdigest()
        raw = canonical(summary) + b"\n"
        (root / "inventory.jsonl").write_bytes(data)
        (root / "reference.json").write_bytes(raw)
        pin = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        cap.load_inventory(root, pin)


def test_all_budgets_and_non_contiguous_subset():
    rows = _inventory()
    for n in range(1, 16):
        entries = cap.allocate(rows, n)
        assert entries == cap.allocate(rows[::-1], n)
        assert sum(e["count"] for e in entries) == n
        current, legacy = set(), set()
        for entry in entries:
            m = entry["available"]
            assert entry["split"] == "train" and abs(15 * entry["count"] - m * n) < 15
            ids = np.arange(m) + 2
            draw = cap.draw_rows(entry, ids)
            assert np.array_equal(draw, cap.draw_rows(entry, ids))
            assert len(draw) == len(set(draw)) == entry["count"]
            assert set(draw) <= set(ids)
            current.update(entry["global_start"] + draw)
            legacy.update(entry["legacy_global_start"] + draw)
        assert len(current) == len(legacy) == n
    subset = rows[::2]
    assert sum(e["count"] for e in cap.allocate(subset, 8)) == 8
    assert cap.allocate(rows, 8, seed=1) != cap.allocate(rows, 8, seed=2)
    for k in [False, -1, 0, 16, 2.0]:
        with pytest.raises(ValueError):
            cap.allocate(rows, k)


def test_draw_rejects_changed_eligibility_and_bad_identity():
    entry = cap.allocate(_inventory(), 15)[0]
    for invalid in ([-1, 0], [0, 5], [1, 1], [0], [1, 0], [0.0, 1.0], [True, False]):
        with pytest.raises(ValueError):
            cap.draw_rows(entry, invalid)
    with pytest.raises(ValueError):
        cap.draw_rows(dict(entry, split="val"), [1, 2])

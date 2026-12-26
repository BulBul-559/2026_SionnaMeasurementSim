"""Executable three-scene EnvMIMO snapshot, including the historical ID gap."""

import json
import os

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sionna_measurement_sim.io import envmimo_reference as ref


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    fac = tmp_path / "factory"
    sd = root / "splits" / ref.SPLIT
    sd.mkdir(parents=True)
    (fac / "contracts").mkdir(parents=True)
    (root / "scenes").mkdir()
    raw = []
    selected = []
    scenes = []
    for i, part in enumerate(ref.PARTS):
        sid = f"scene_{2 - i}"
        name = f"scenes/{sid}.h5"
        path = root / name
        with h5py.File(path, "w") as h:
            h["scene_id"] = sid
            h["link/tx_role"] = "ue"
            h["link/rx_role"] = "bs"
            h["link/phy_link_direction"] = "uplink"
            h["frequency/frequencies_hz"] = 3488495000.0 + np.arange(768) * 30000
            h.create_dataset("cfr", shape=(3, 16, 2, 768), dtype="complex64")
            h["valid_mask"] = [True, False, True]
            h["csi_power_db"] = np.array([-118, -100, -117], dtype="f4")
            h["link_id"] = np.arange(3, dtype="i8")
            h["ue_id"] = np.arange(3, dtype="i8")
            h["bs_id"] = np.zeros(3, dtype="i8")
            h["target_xy"] = np.zeros((3, 2), "f4")
            h["tx_pos"] = h["rx_pos"] = np.zeros((3, 3), "f4")
            for j in range(3):
                row = dict(
                    scene_id=sid,
                    scene_h5_path=name,
                    global_link_id=3 * i + j,
                    local_link_index=j,
                    bs_id=0,
                    ue_id=j,
                    valid_mask=j != 1,
                    csi_power_db=float(h["csi_power_db"][j]),
                )
                row.update({f"{k}_{d}_m": 0.0 for k in ("tx", "rx", "target") for d in "xyz"})
                raw.append(row)
                if j == 2:
                    selected.append(
                        {
                            **row,
                            "global_link_id": 3 * i + j + (1920 if i else 0),
                            "split": part,
                            "profile": "m117",
                            "profile_link_index": i,
                            "split_link_index": 0,
                        }
                    )
        scenes.append(
            dict(
                scene_id=sid,
                h5_path=name,
                output_bytes=path.stat().st_size,
                split=part,
                status="completed",
                num_links=3,
                valid_link_count=2,
                cfr_shape=[3, 16, 2, 768],
                dtype="complex64",
            )
        )
        (sd / f"{part}_scenes.txt").write_text(sid + "\n")
    pq.write_table(pa.Table.from_pylist(raw), root / "link_index.parquet")
    pq.write_table(pa.Table.from_pylist(selected), sd / ref.M117)
    (root / "manifest.json").write_text(
        json.dumps(dict(scenes=scenes, scene_count=3, completed=3, failed=0, skipped=0))
    )
    (sd / "all_scenes.txt").write_text("scene_0\nscene_1\nscene_2\n")
    (sd / "scene_split.jsonl").write_text("\n".join(json.dumps(x) for x in reversed(scenes)))
    (sd / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset_manifest_sha256": "old",
                "scene_list_sha256": {"all_scenes.txt": "old", "train_scenes.txt": "old"},
            }
        )
    )
    for name in ("excluded_planned_scenes.jsonl", "split_stats.json", "README.md"):
        (sd / name).write_text("{}")
    files = [
        dict(source=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=ref.checksum(p))
        for p in sd.iterdir()
        if p.suffix != ".parquet"
    ]
    reg = fac / "contracts/registry.json"
    reg.write_text(
        json.dumps(
            dict(
                files=files,
                protocols={"formal_scene_split": ref.SPLIT},
                profile={"name": "m117", "valid_mask": True, "csi_power_min_db": -117},
            )
        )
    )
    checks = sd / "checksums.sha256"
    checks.write_text("".join(f"{ref.checksum(p)}  {p.name}\n" for p in sd.iterdir()))
    monkeypatch.setattr(
        ref, "PINS", {p.name: ref.checksum(p) for p in (reg, root / "manifest.json", checks)}
    )
    monkeypatch.setattr(ref, "EXPECTED", {p: (1, 3, 2, 1) for p in ref.PARTS})
    return tmp_path / "version", root, fac


def test_version_is_separate_and_proves_both_id_spaces(tiny, monkeypatch):
    directory, root, fac = tiny
    original = h5py.Dataset.__getitem__

    def no_cfr(ds, *args, **kwargs):
        assert ds.name != "/cfr"
        return original(ds, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_cfr)
    before = {p: ref.checksum(p) for p in root.rglob("*") if p.is_file()}
    pin = ref.build_reference(*tiny)
    summary, rows = ref.verify_reference(*tiny, pin, full=True)
    assert summary["order_mismatches"] == 2
    assert summary["legacy_minus_current"]["1920"] == {"scenes": 2, "m117_count": 2}
    assert [r["global_start"] for r in rows] == [6, 3, 0]
    assert [r["legacy_global_start"] for r in rows] == [1926, 1923, 0]
    for row in rows:
        ref.check_scene(root, row)
    assert before == {p: ref.checksum(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        ref.build_reference(*tiny)
    with pytest.raises(ValueError, match="output inside input"):
        ref.build_reference(root / "versions", root, fac)
    with pytest.raises(ValueError, match="external pin"):
        ref.verify_reference(*tiny, "0" * 64)
    with (directory / "inventory.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="inventory"):
        ref.verify_reference(*tiny, pin)


@pytest.mark.parametrize(
    "change", ["duplicate", "wrong_identity", "wrong_position", "name", "extra"]
)
def test_no_partial_version(tiny, change):
    directory, root, _ = tiny
    p = root / "link_index.parquet"
    rows = pq.read_table(p).to_pylist()
    if change == "duplicate":
        rows[1] = rows[0]
    elif change == "wrong_identity":
        rows[3]["global_link_id"] += 1
    elif change == "wrong_position":
        rows[0]["rx_x_m"] = 0.1
    elif change == "name":
        rows[7]["scene_id"] = "scene_2"
    else:
        rows.append(rows[-1])
    pq.write_table(pa.Table.from_pylist(rows), p)
    with pytest.raises(ValueError):
        ref.build_reference(*tiny)
    assert not directory.exists()


def test_same_size_side_array_change_and_metadata_drift(tiny):
    _, root, _ = tiny
    pin = ref.build_reference(*tiny)
    _, rows = ref.verify_reference(*tiny, pin)
    path = root / rows[0]["h5_path"]
    mtime = path.stat().st_mtime_ns
    with h5py.File(path, "r+") as f:
        f["csi_power_db"][1] = -99
    os.utime(path, ns=(mtime, mtime + 1000000000))
    with pytest.raises(ValueError, match="drift"):
        ref.verify_reference(*tiny, pin)
    os.utime(path, ns=(mtime, mtime))
    with pytest.raises(ValueError, match="evidence"):
        ref.check_scene(root, rows[0])
    with pytest.raises(ValueError, match="Parquet"):
        ref.verify_reference(*tiny, pin, full=True)
    (root / "splits" / ref.SPLIT / "train_scenes.txt").write_text("scene_0\n")
    with pytest.raises(ValueError, match="train_scenes"):
        ref.verify_reference(*tiny, pin)


def test_duplicate_scene_id_rejected():
    with pytest.raises(ValueError, match="duplicate scene"):
        ref._unique([{"scene_id": "shared"}] * 2)

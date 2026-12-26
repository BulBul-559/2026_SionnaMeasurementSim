"""Synthetic Front3D rooms and archive side columns. No RT or external release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from sionna_measurement_sim.benchmark import vision_cohort as cohort

_TRAIN = "front3d_0001"
_VAL = "front3d_0022"
_PICK = [0, 2, 3, 5, 6, 7, 8, 10]


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _pairs(n, m):
    return {"ue_id": np.repeat(np.arange(n), m), "bs_id": np.tile(np.arange(m), n)}


def _columns():
    pairs = _pairs(11, 5)
    ue, bs = pairs.values()
    tx = np.column_stack((ue, ue + 1, np.ones(len(ue)))).astype("<f4")
    rx = np.column_stack((bs, bs + 1, np.full(len(ue), 2))).astype("<f4")
    power = np.full(len(ue), -90, dtype="<f4")
    # Reject all UE 1 links via validity, UE 4 just below threshold, and
    # UE 9 only visible from BS 4. One qualifying BS is enough for UE 0.
    power[ue == 4] = np.nextafter(np.float32(-117), np.float32(-118))
    power[(ue == 9) & (bs < 4)] = -118
    power[ue == 0] = -118
    power[(ue == 0) & (bs == 3)] = -117
    return dict(
        link_id=np.arange(len(ue), dtype="<i8"),
        bs_id=bs.astype("<i8"),
        ue_id=ue.astype("<i8"),
        valid_mask=ue != 1,
        csi_power_db=power,
        tx_pos=tx,
        rx_pos=rx,
        target_xy=tx[:, :2],
    )


def _room(root, name=_TRAIN, split="train", kind="normal_room", defect=None):
    logical = Path("data/front3d_full") / kind / name
    actual = root.parent / "SceneGen" / (name + "_other" if defect == "room" else name)
    (actual / "label").mkdir(parents=True)
    logical.parent.mkdir(parents=True, exist_ok=True)
    logical.symlink_to(actual, target_is_directory=True)
    xml = logical / "scene.xml"
    mesh = logical / "wall.obj"
    label = logical / "label/label_panel_0p5.json"
    xml.write_text(
        f'<scene id="{name}"><shape><string name="filename" value="wall.obj"/></shape></scene>'
    )
    mesh.write_text("v 1 2 3")
    label.write_text(
        json.dumps(
            {
                "bs_points": [dict(label=f"B{i}", position=[i, i + 1, 2]) for i in range(5)],
                "ue_points": [dict(label=f"U{i}", x=i, y=i + 1, z=1) for i in range(11)],
            }
        )
    )
    if defect in ("scene_file", "label_file"):
        # The file bytes are identical. Only the individual symlink's target is wrong.
        path = xml if defect == "scene_file" else label
        other = root.parent / "SceneGen" / "other"
        other.mkdir()
        path.rename(other / path.name)
        path.symlink_to(other / path.name)
    assets = root / "assets" / name
    assets.mkdir(parents=True)
    Image.new("L", (3, 2), 17).save(assets / "floorplan_1p60.png")
    (assets / "meta.json").write_text('{"grid_shape":[2,3],"resolution_m_per_pixel":0.1}')
    (assets / label.name).write_bytes(label.read_bytes())
    cfg = dict(
        scene_id=name,
        scene_file=str(xml),
        label_file=str(label),
        link_config=dict(phy_link_direction="uplink"),
        num_time_steps=1,
        num_subcarriers=768,
        center_frequency_hz=3500000000,
        bandwidth_hz=23040000,
        seed=42,
        max_depth=4,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        diffraction=True,
        refraction=True,
        merge_shapes=False,
        synthetic_array=False,
        normalize_cfr=False,
        normalize_delays=False,
    )
    arrays = _columns()
    path = Path("scenes") / f"{name}.h5"
    (root / path).parent.mkdir(exist_ok=True)
    with h5py.File(root / path, "w") as h:
        h["scene_id"] = name
        h["scene/scene_class"] = kind
        h["scene/scene_file"] = str(xml)
        h["scene/label_file"] = str(label)
        h["scene/tx_count"] = 11
        h["scene/rx_count"] = 5
        h["link/tx_role"] = "ue"
        h["link/rx_role"] = "bs"
        h["link/phy_link_direction"] = "uplink"
        for role, device, rows, cols in (("tx", "ue", 1, 2), ("rx", "bs", 4, 4)):
            cfg[f"{device}_orientation_mode"] = "fixed"
            cfg[f"{device}_orientation_rad"] = [0, 0, 0]
            cfg[f"{device}_velocity_mps"] = [0, 0, 0]
            for field, value in dict(
                num_rows=rows,
                num_cols=cols,
                spacing_lambda=[0.5, 0.5],
                pattern="iso",
                polarization="V",
            ).items():
                h[f"antenna/{role}_{field}"] = value
                cfg[f"{device}_{field}"] = value
        for field, value in arrays.items():
            h[field] = value
        # Unallocated, non-finite fill. Endpoint selection reads no channel payload.
        h.create_dataset("cfr", shape=(55, 16, 2, 768), dtype="c8", fillvalue=np.complex64(np.nan))
        h["frequency/frequencies_hz"] = 3488495000 + np.arange(768) * 30000
        h["frequency/center_frequency_hz"] = 3500000000
        h["frequency/subcarrier_spacing_hz"] = 30000
        for filename, member in (
            ("meta.json", "floorplan/meta_json"),
            ("floorplan_1p60.png", "floorplan/image_png"),
            (label.name, "assets/label_json"),
        ):
            h[f"{member}/bytes"] = np.frombuffer((assets / filename).read_bytes(), np.uint8)
        h["source/config_snapshot_json"] = json.dumps(cfg)
    stat = (root / path).stat()
    return dict(
        scene_id=name,
        split=split,
        h5_path=str(path),
        num_links=55,
        valid_link_count=50,
        output_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        m117_count=37,
        side_sha256=_sha(b"".join(a.tobytes() for a in arrays.values())),
    )


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path / "archive"


@pytest.mark.parametrize("kind", ["normal_room", "small_room", "large_room"])
def test_own_room_symlink_and_archived_m117_selection(archive, kind):
    row = _room(archive, kind=kind)
    job, proof = cohort._row(archive, row)
    spec = job["spec"]
    assert job["scene_id"] == _TRAIN and job["split"] == "train"
    assert spec["ue_indices"] == proof["selected_ue_ids"] == _PICK
    assert spec["input"]["max_bs"] == 4 and spec["input"]["max_ue"] == 11
    assert spec["grid"]["layout"] == "legacy_symmetric" and spec["grid"]["count"] == 768
    assert spec["direction"] == "uplink" and spec["products"] == ["cfr"]
    assert spec["bs"]["num_rows"] == spec["bs"]["num_cols"] == 4
    assert spec["ue"]["num_rows"] == 1 and spec["ue"]["num_cols"] == 2
    assert spec["seed"] == 42 and not spec["rt"]["synthetic_array"]
    room = Path(spec["input"]["scene_file"]).parent
    assert room.is_symlink()
    files = [room / "scene.xml", room / "wall.obj", Path(spec["input"]["label_file"])]
    assert proof["inputs"] == {str(p.resolve()): _sha(p.read_bytes()) for p in files}
    assert proof["assets"] == {
        name: _sha((archive / "assets" / _TRAIN / name).read_bytes())
        for name in ("meta.json", "floorplan_1p60.png")
    }
    with h5py.File(archive / row["h5_path"]) as h:
        assert proof["config_sha256"] == _sha(h["source/config_snapshot_json"][()])
        assert h["cfr"].id.get_storage_size() == 0


@pytest.mark.parametrize("defect", ["room", "scene_file", "label_file"])
def test_wrong_room_or_escaped_file_even_with_matching_bytes(archive, defect):
    row = _room(archive, defect=defect)
    with pytest.raises(ValueError, match="wrong SceneGen room|wrong source scene file"):
        cohort._row(archive, row)


@pytest.mark.parametrize("key", ["scene_file", "label_file"])
def test_logical_path_required_even_when_physical_file_matches(archive, key):
    row = _room(archive)
    with h5py.File(archive / row["h5_path"], "r+") as h:
        cfg = json.loads(h["source/config_snapshot_json"][()])
        cfg[key] = str(Path(cfg[key]).resolve())
        h["scene/" + key][()] = cfg[key]
        with pytest.raises(ValueError, match="wrong source scene file"):
            cohort._config(h, cfg, _PICK, _TRAIN)


@pytest.mark.parametrize("change", ["png", "meta", "labels", "power", "columns"])
def test_changed_source_evidence(archive, change):
    row = _room(archive)
    if change in ("png", "meta"):
        filename = "floorplan_1p60.png" if change == "png" else "meta.json"
        (archive / "assets" / _TRAIN / filename).write_bytes(b"wrong")
    elif change == "labels":
        label = Path("data/front3d_full/normal_room") / _TRAIN / "label/label_panel_0p5.json"
        label.write_bytes(b"{}")
    elif change == "power":
        row["m117_count"] += 1
    else:
        row["side_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="floorplan mismatch|changed labels|evidence"):
        cohort._row(archive, row)


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("scene_id", "wrong"),
        ("bs_num_cols", 8),
        ("ue_spacing_lambda", [0.4, 0.5]),
        ("bs_polarization", "cross"),
        ("ue_pattern", "tr38901"),
        ("ue_orientation_mode", "look_at_first_peer"),
        ("bs_orientation_rad", [0, 0, 0.25]),
        ("ue_velocity_mps", [1, 0, 0]),
        ("link_config", {"phy_link_direction": "downlink"}),
        ("center_frequency_hz", 3500000001),
        ("bandwidth_hz", 20000000),
        ("num_time_steps", 2),
        ("num_subcarriers", 767),
        ("synthetic_array", True),
        ("normalize_cfr", True),
        ("normalize_delays", True),
        ("seed", 43),
        ("max_depth", 3),
        ("diffraction", False),
    ],
)
def test_refuse_incompatible_source_config(archive, field, wrong):
    row = _room(archive)
    with h5py.File(archive / row["h5_path"]) as h:
        cfg = json.loads(h["source/config_snapshot_json"][()])
        cfg[field] = wrong
        with pytest.raises(ValueError, match="unexpected|incompatible"):
            cohort._config(h, cfg, _PICK, _TRAIN)


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("antenna/tx_spacing_lambda", [0.25, 0.5]),
        ("antenna/rx_num_rows", 2),
        ("frequency/frequencies_hz", 3488480000 + np.arange(768) * 30000),
        ("frequency/center_frequency_hz", 3499000000),
        ("frequency/subcarrier_spacing_hz", 15000),
        ("scene/rx_count", 3),
        ("scene/scene_class", "unknown"),
        ("scene/label_file", "other.json"),
    ],
)
def test_h5_must_match_even_with_valid_configuration(archive, key, wrong):
    row = _room(archive)
    with h5py.File(archive / row["h5_path"], "r+") as h:
        cfg = json.loads(h["source/config_snapshot_json"][()])
        h[key][()] = wrong
        with pytest.raises(
            ValueError, match="unexpected source|missing BS|unknown room|wrong source"
        ):
            cohort._config(h, cfg, _PICK, _TRAIN)


def test_complete_pairs_in_noncanonical_order():
    permutation = np.random.default_rng(321).permutation(55)
    shuffled = {name: x[permutation] for name, x in _pairs(11, 5).items()}
    cohort.check_pairs(shuffled, 11, 5)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "bs_short",
        "negative_ue",
        "negative_bs",
        "large_ue",
        "large_bs",
        "zero",
    ],
)
def test_incomplete_or_invalid_pairs(change):
    pairs = _pairs(11, 5)
    if change == "missing":
        pairs = {k: v[:-1] for k, v in pairs.items()}
    elif change == "duplicate":
        # Same number of rows. (0,0) occurs twice and (0,1) disappears.
        pairs["bs_id"][1] = 0
    elif change == "bs_short":
        pairs["bs_id"] = pairs["bs_id"][:-1]
    elif change != "zero":
        bound, role = change.split("_")
        pairs[role + "_id"][0] = -1 if bound == "negative" else {"ue": 11, "bs": 5}[role]
    with pytest.raises(ValueError, match="endpoint pairs"):
        cohort.check_pairs(pairs, 0 if change == "zero" else 11, 5)


def test_pair_validation_applies_to_archive_before_filtering(archive):
    row = _room(archive)
    with h5py.File(archive / row["h5_path"], "r+") as h:
        h["scene/tx_count"][()] = 12
    stat = (archive / row["h5_path"]).stat()
    row.update(mtime_ns=stat.st_mtime_ns, output_bytes=stat.st_size)
    with pytest.raises(ValueError, match="endpoint pairs"):
        cohort._row(archive, row)


def test_frozen_scene_draw_independent_of_duplicate_hits_or_order():
    arrays = _pairs(32, 5)
    valid = np.arange(160)
    repeated = np.concatenate((valid[::-1], np.repeat(0, 40)))
    for scene, expected in [
        (_TRAIN, [3, 6, 16, 17, 20, 25, 28, 30]),
        ("front3d_0003", [3, 5, 13, 16, 18, 26, 28, 29]),
    ]:
        assert cohort.select_ues(arrays, valid, scene) == expected
        assert cohort.select_ues(arrays, repeated, scene) == expected


@pytest.mark.parametrize("name", ["ue_id", "bs_id"])
def test_negative_ids_never_selectable(name):
    arrays = _pairs(9, 5)
    arrays[name][0] = -1
    with pytest.raises(ValueError, match="negative"):
        cohort.select_ues(arrays, np.arange(45), _TRAIN)


def test_too_few_unique_eligible_ues():
    arrays = _pairs(8, 5)
    # UE 7 is visible only on an excluded BS, despite 36 qualifying records.
    with pytest.raises(ValueError, match="insufficient eligible UEs"):
        cohort.select_ues(arrays, np.r_[0:35, 39], _TRAIN)


@pytest.mark.parametrize("change", [None, "split", "path", "order"])
def test_frozen_split_order_and_source_membership(archive, monkeypatch, change):
    # Only the external 2,987-scene catalogue is stubbed. Both tiny H5
    # archives, all side-column checks, room paths and assets are real.
    rows = [_room(archive, _VAL, "val"), _room(archive)]
    monkeypatch.setattr(cohort, "TRAIN", (_TRAIN,))
    monkeypatch.setattr(cohort, "VAL", (_VAL,))

    def verify(reference, root, factory, pin):
        assert (reference, root, factory, pin) == (Path("ref"), archive, Path("factory"), "pin")
        return {}, rows

    monkeypatch.setattr(cohort, "verify_reference", verify)
    folder = archive / "splits" / cohort.SPLIT
    folder.mkdir(parents=True)
    (folder / "train_scenes.txt").write_text(_TRAIN + "\n")
    (folder / "val_scenes.txt").write_text((_TRAIN if change == "order" else _VAL) + "\n")
    if change == "split":
        rows[0]["split"] = "train"
    elif change == "path":
        rows[0]["h5_path"] = rows[1]["h5_path"]
    args = (archive, Path("ref"), Path("factory"), "pin")
    if change:
        with pytest.raises(ValueError, match="scene membership|split order"):
            cohort.prepare(*args)
    else:
        jobs, evidence, inventory = cohort.prepare(*args)
        assert evidence["reference_sha256"] == "pin"
        for entries in (jobs["scenes"], evidence["sources"]):
            assert [(e["scene_id"], e["split"]) for e in entries] == [
                (_TRAIN, "train"),
                (_VAL, "val"),
            ]
        assert set(inventory) == {_TRAIN, _VAL}

"""Build a genuine, small Front3D V3 training cohort without modifying the source dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.io.envmimo_reference import (
    SPLIT,
    check_scene,
    inspect_open_scene,
    verify_reference,
)
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.manifest import scene_input_digests
from sionna_measurement_sim.io.stage_store import checksum, publication, write_record

TRAIN = ("front3d_0001", "front3d_0003", "front3d_0007", "front3d_0008")
VAL = ("front3d_0022", "front3d_0064")
CARRIER = 3_500_000_000
STEP = 30_000
AXIS = CARRIER + (np.arange(768) - 383.5) * STEP
BS_COUNT = 4
UE_COUNT = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_pairs(arrays, tx_count, rx_count):
    ue, bs = arrays["ue_id"], arrays["bs_id"]
    require(
        tx_count > 0
        and rx_count > 0
        and len(ue) == len(bs) == tx_count * rx_count
        and np.all((ue >= 0) & (ue < tx_count))
        and np.all((bs >= 0) & (bs < rx_count))
        and len(np.unique(ue * rx_count + bs)) == len(ue),
        "incomplete, duplicate or invalid endpoint pairs",
    )


def select_ues(arrays, eligible, scene):
    """Sample endpoints before solving. No dependence on the resulting V3 channels."""
    require(np.all(arrays["bs_id"] >= 0) and np.all(arrays["ue_id"] >= 0), "negative endpoint")
    candidates = eligible[arrays["bs_id"][eligible] < BS_COUNT]
    ues = np.unique(arrays["ue_id"][candidates])
    require(len(ues) >= UE_COUNT, "insufficient eligible UEs")
    seed = int.from_bytes(hashlib.sha256(("front-v3/4115/" + scene).encode()).digest()[:8], "big")
    return sorted(map(int, np.random.default_rng(seed).choice(ues, UE_COUNT, replace=False)))


def _same(h, name, expected):
    require(np.array_equal(h[name][()], expected), "unexpected source " + name)


def _config(h, cfg, ues, scene):
    require(cfg["scene_id"] == scene, "unexpected configuration scene")
    for role, prefix, nr, nc in (("tx", "ue", 1, 2), ("rx", "bs", 4, 4)):
        for key, value in (
            ("num_rows", nr),
            ("num_cols", nc),
            ("polarization", "V"),
            ("pattern", "iso"),
            ("spacing_lambda", [0.5, 0.5]),
        ):
            require(cfg[prefix + "_" + key] == value, "unexpected source " + key)
            _same(h, f"antenna/{role}_{key}", value.encode() if isinstance(value, str) else value)
        require(
            cfg[prefix + "_orientation_mode"] == "fixed"
            and cfg[prefix + "_orientation_rad"] == cfg[prefix + "_velocity_mps"] == [0, 0, 0],
            "unexpected pose or motion",
        )
    _same(h, "frequency/frequencies_hz", AXIS)
    _same(h, "frequency/center_frequency_hz", CARRIER)
    _same(h, "frequency/subcarrier_spacing_hz", STEP)
    require(
        cfg["link_config"]["phy_link_direction"] == "uplink"
        and cfg["num_time_steps"] == 1
        and cfg["num_subcarriers"] == 768
        and cfg["center_frequency_hz"] == CARRIER
        and cfg["bandwidth_hz"] == 768 * STEP,
        "incompatible physical grid",
    )
    opts = {
        k: cfg[k]
        for k in (
            "max_depth",
            "los",
            "specular_reflection",
            "diffuse_reflection",
            "diffraction",
            "refraction",
            "merge_shapes",
            "synthetic_array",
            "normalize_cfr",
            "normalize_delays",
        )
    }
    require(
        opts
        == dict(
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
        and cfg["seed"] == 42,
        "unexpected propagation settings",
    )
    # The split directory contains symlinks to individual SceneGen rooms.
    # Verify each logical name and the resolved file relative to its own room.
    kind = h["scene/scene_class"].asstr()[()]
    require(kind in {"normal_room", "small_room", "large_room"}, "unknown room layout")
    room = Path("data/front3d_full") / kind / scene
    physical = room.resolve(strict=True)
    require(physical.name == scene, "wrong SceneGen room")
    for name, rel in (("label_file", "label/label_panel_0p5.json"), ("scene_file", "scene.xml")):
        path = Path(cfg[name])
        require(
            path == Path(h["scene/" + name].asstr()[()]) == room / rel
            and path.resolve(strict=True) == physical / rel,
            "wrong source scene file",
        )
    require(
        h["scene/rx_count"][()] >= BS_COUNT
        and Path(cfg["label_file"]).read_bytes() == h["assets/label_json/bytes"][:].tobytes(),
        "missing BS or changed labels",
    )
    return TruthSpec.model_validate(
        dict(
            input=dict(
                scene_file=cfg["scene_file"],
                label_file=cfg["label_file"],
                scene_id=scene,
                max_bs=BS_COUNT,
                max_ue=int(h["scene/tx_count"][()]),
                coordinate_system="scene_local_xyz_m",
            ),
            ue_indices=ues,
            direction="uplink",
            grid=dict(carrier_hz=CARRIER, spacing_hz=STEP, count=768, layout="legacy_symmetric"),
            bs=dict(num_cols=4, num_rows=4),
            ue=dict(num_cols=2),
            rt=opts,
            seed=42,
            products=["cfr"],
        )
    ).model_dump(mode="json")


def _row(root, row):
    scene = row["scene_id"]
    check_scene(root, row)
    with open_h5_read(root / row["h5_path"]) as h:
        arr, eligible, seen = inspect_open_scene(h, row)
        require(all(seen[k] == row[k] for k in seen), "source side columns changed")
        cfg = json.loads(h["source/config_snapshot_json"][()])
        check_pairs(arr, int(h["scene/tx_count"][()]), int(h["scene/rx_count"][()]))
        selected = select_ues(arr, eligible, scene)
        spec = _config(h, cfg, selected, scene)
        pins = {}
        for name, member in (("meta.json", "meta_json"), ("floorplan_1p60.png", "image_png")):
            pin = checksum(root / "assets" / scene / name)
            require(
                hashlib.sha256(h[f"floorplan/{member}/bytes"][:].tobytes()).hexdigest() == pin,
                "floorplan mismatch",
            )
            pins[name] = pin
        inputs = scene_input_digests(Path(cfg["scene_file"]), Path(cfg["label_file"]))
        evidence = dict(
            scene_id=scene,
            split=row["split"],
            assets=pins,
            inputs=inputs,
            selected_ue_ids=selected,
            config_sha256=hashlib.sha256(h["source/config_snapshot_json"][()]).hexdigest(),
        )
        return {"scene_id": scene, "split": row["split"], "spec": spec}, evidence


def prepare(root: Path, reference: Path, factory: Path, pin: str):
    _, all_rows = verify_reference(reference, root, factory, pin)
    inventory = {r["scene_id"]: r for r in all_rows}
    jobs = []
    evidence = []
    for split, names in (("train", TRAIN), ("val", VAL)):
        actual = (root / "splits" / SPLIT / (split + "_scenes.txt")).read_text().splitlines()
        require(tuple(actual[: len(names)]) == names, "changed frozen split order")
        for name in names:
            row = inventory[name]
            require(
                row["split"] == split and row["h5_path"] == f"scenes/{name}.h5",
                "wrong scene membership",
            )
            job, src = _row(root, row)
            jobs.append(job)
            evidence.append(src)
    return {"scenes": jobs}, {"reference_sha256": pin, "sources": evidence}, inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reference", "factory", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--pin", required=True)
    a = p.parse_args()
    require(
        not any(
            a.output.resolve().is_relative_to(s.resolve())
            for s in (a.root, a.reference, a.factory, Path("data"))
        ),
        "independent output required",
    )
    jobs, proof, _ = prepare(a.root, a.reference, a.factory, a.pin)
    with publication(a.output) as tmp:
        write_record(tmp / "jobs.json", jobs)
        write_record(tmp / "proof.json", {**proof, "jobs_sha256": checksum(tmp / "jobs.json")})
    print(
        json.dumps(
            {"proof": str(a.output / "proof.json"), "sha256": checksum(a.output / "proof.json")}
        )
    )


if __name__ == "__main__":
    main()

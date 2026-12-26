"""Build a pinned intersection of selected Front3D endpoints and newly simulated V3 truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.envmimo_reference import inspect_open_scene
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import checksum, open_truth, publication, write_record
from sionna_measurement_sim.postprocess.stage_qa import Plan
from sionna_measurement_sim.training.stage_index import build_index

from .vision_cohort import AXIS, BS_COUNT, UE_COUNT, prepare, require

SCHEMA = "front3d_native_comparison_v1"


def _pinned(path, pin):
    require(checksum(path) == pin, f"content changed: {path}")
    return json.loads(path.read_bytes())


def align(t, side, eligible, source, row, offset):
    """Map by typed endpoint IDs. Never interpret an old global ID as a V3 link ID."""
    n = BS_COUNT * UE_COUNT
    ue = np.repeat(source["selected_ue_ids"], BS_COUNT)
    bs = np.tile(np.arange(BS_COUNT), UE_COUNT)
    require(
        len(ue) == n
        and len(np.unique(ue)) == UE_COUNT
        and np.array_equal(t["links/tx_id"][:], ue)
        and np.array_equal(t["links/rx_id"][:], bs)
        and np.array_equal(t["links/link_id"][:], (ue << 32) | bs),
        "wrong V3 endpoint order",
    )
    require(
        np.array_equal(t["axes/frequencies_hz"][:], AXIS)
        and np.array_equal(t["axes/time_s"][:], [0])
        and t["channel/cfr"].shape == (1, n, 16, 2, 768)
        and t["scene/coordinate_system"].asstr()[()] == "scene_local_xyz_m"
        and t["links/direction"].asstr()[()] == "uplink"
        and np.all(t["links/scene_id"].asstr()[:] == source["scene_id"]),
        "wrong V3 axes or scene",
    )
    lookup = {
        tuple(pair): i for i, pair in enumerate(zip(side["ue_id"], side["bs_id"], strict=True))
    }
    require(len(lookup) == len(side["ue_id"]), "duplicate old endpoint")
    local = np.array([lookup.get(pair, -1) for pair in zip(ue, bs, strict=True)])
    require(
        np.all(local >= 0) and np.array_equal(side["link_id"][local], local), "missing old endpoint"
    )
    tx = t["devices/tx_positions_m"][:].astype(np.float32)
    rx = t["devices/rx_positions_m"][:].astype(np.float32)
    require(
        np.array_equal(tx, side["tx_pos"][local])
        and np.array_equal(tx[:, :2], side["target_xy"][local])
        and np.array_equal(rx, side["rx_pos"][local]),
        "endpoint positions changed",
    )
    old = np.isin(local, eligible)
    power = t["quality/mean_cfr_power_db"][0]
    nonzero = t["quality/nonzero"][0].astype(bool)
    require(
        t["quality/finite"][0].all()
        and np.all(np.where(nonzero, np.isfinite(power), np.isneginf(power))),
        "nonfinite truth",
    )
    fresh = nonzero & (power >= -117)
    counts = dict(
        total=n,
        both=int((old & fresh).sum()),
        old_only=int((old & ~fresh).sum()),
        fresh_only=int((~old & fresh).sum()),
        neither=int((~old & ~fresh).sum()),
    )
    require(counts["both"] > 0, "no common training rows")
    links = []
    for k in np.flatnonzero(old & fresh):
        i = int(local[k])
        links.append(
            dict(
                truth_row=int(k),
                ue_id=int(ue[k]),
                bs_id=int(bs[k]),
                view_position=offset + int(k),
                local_link_index=i,
                global_link_id=row["global_start"] + i,
                target_xy=tx[k, :2].tolist(),
                bs=rx[k].tolist(),
            )
        )
    return links, counts


def _scene(root, item, path, job, source, row, offset):
    name = source["scene_id"]
    ref = open_truth(path)
    manifest = _pinned(path / "manifest.json", item.manifest_sha256)
    recipe = manifest["recipe"]
    require(
        ref.manifest_sha256 == item.manifest_sha256
        and item.expected_links == UE_COUNT * BS_COUNT
        and item.scene_id == name
        and item.split == source["split"]
        and recipe["spec"] == job["spec"]
        and recipe["inputs"] == source["inputs"]
        and recipe["gain_normalization"] == "none"
        and recipe["coefficient_reference"] == "baseband_including_carrier_phase"
        and recipe["links"] == "tx_major_rx_minor",
        "wrong T source or physical specification",
    )
    with open_h5_read(root / row["h5_path"]) as old, open_h5_read(path / "truth.h5") as t:
        side, eligible, observed = inspect_open_scene(old, row)
        require(all(row[k] == v for k, v in observed.items()), "source metadata changed")
        links, counts = align(t, side, eligible, source, row, offset)
    return dict(
        scene_id=name,
        split=item.split,
        assets=source["assets"],
        truth_dir=str(ref.directory),
        manifest_sha256=ref.manifest_sha256,
        truth_id=ref.truth_id,
        global_start=row["global_start"],
        legacy_global_start=row["legacy_global_start"],
        links=links,
        counts=counts,
    )


def build(*, root, reference, factory, pin, selection, proof_pin, plan, plan_pin, output):
    require(
        not any(
            output.resolve().is_relative_to(s.resolve())
            for s in (root, reference, factory, selection, plan.parent, Path("data"))
        ),
        "use independent output",
    )
    proof = _pinned(selection / "proof.json", proof_pin)
    jobs, expected, inventory = prepare(root, reference, factory, pin)
    require(
        jobs == _pinned(selection / "jobs.json", proof["jobs_sha256"])
        and proof == dict(expected, jobs_sha256=proof["jobs_sha256"]),
        "selection provenance mismatch",
    )
    cohort = Plan.model_validate(_pinned(plan, plan_pin))
    offsets = {"train": 0, "val": 0}
    scenes = []
    for item, job, src in zip(cohort.scenes, jobs["scenes"], proof["sources"], strict=True):
        path = (plan.parent / item.truth_dir).resolve(strict=True)
        split = src["split"]
        row = inventory[src["scene_id"]]
        scene = _scene(root, item, path, job, src, row, offsets[split])
        offsets[split] += scene["counts"]["total"]
        scenes.append(scene)
    with publication(output) as tmp:
        # Relative file references must be computed at the final directory depth.
        # publication stages under <parent>/<private>/stage, one level deeper.
        index = tmp.parent / "index"
        require(index.parent.parent.resolve() == output.parent.resolve(), "wrong staging depth")
        index_pin = build_index(plan, [], index, mode="truth")
        index.rename(tmp / "index")
        require(
            checksum(plan) == plan_pin
            and checksum(selection / "proof.json") == proof_pin
            and checksum(selection / "jobs.json") == proof["jobs_sha256"],
            "source changed during build",
        )
        write_record(
            tmp / "cohort.json",
            dict(
                schema=SCHEMA,
                scenes=scenes,
                split_sizes=offsets,
                reference_sha256=pin,
                proof_sha256=proof_pin,
                plan_sha256=plan_pin,
                index_sha256=index_pin,
                source_root=str(root.resolve()),
            ),
        )
    return {
        "cohort": str(output / "cohort.json"),
        "sha256": checksum(output / "cohort.json"),
        "index_sha256": index_pin,
        "counts": {s["scene_id"]: s["counts"] for s in scenes},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "factory", "selection", "plan", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("pin", "proof-pin", "plan-pin"):
        p.add_argument("--" + key, required=True)
    print(json.dumps(build(**vars(p.parse_args()))))


if __name__ == "__main__":
    main()

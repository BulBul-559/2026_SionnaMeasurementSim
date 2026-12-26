"""Compare fixed UE solves with the same complete request, holding the backend constant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import checksum, open_truth, publication, write_record

from .vision_cohort import require
from .vision_drift import differences


def _recipes(first, second):
    b = second["recipe"].copy()
    layout = b.pop("sharding", {})
    spec = first["recipe"]["spec"]
    require(
        first["producer"] == second["producer"]
        and first["recipe"] == b
        and first["products"] == second["products"]
        and {"cfr", "cir"}.issubset(first["products"]),
        "different producer or propagation settings",
    )
    parts = [piece["ue_indices"] for piece in layout.get("parts", [])]
    require(
        spec["direction"] == "uplink"
        and "sharding" not in b
        and layout.get("policy") == "fixed_ue_solves_v1"
        and layout["seed_per_solve"] == spec["seed"]
        and len(parts) > 1
        and all(parts)
        and sum(parts, []) == spec["ue_indices"],
        "unexpected solve partitions",
    )
    return parts


def compare(a, b, parts):
    for key in (
        "axes/frequencies_hz",
        "axes/time_s",
        "links/link_id",
        "links/tx_id",
        "links/rx_id",
        "devices/tx_positions_m",
        "devices/rx_positions_m",
        "devices/tx_orientation_rad",
        "devices/rx_orientation_rad",
    ):
        require(np.array_equal(a[key][:], b[key][:]), "misaligned " + key)
    tx, rx = a["links/tx_id"][:], a["links/rx_id"][:]
    require(
        np.array_equal(np.unique(tx), sum(parts, [])) and len(a["axes/time_s"]) == 1,
        "wrong transmitters or snapshots",
    )
    slot = {ue: j for group in parts for j, ue in enumerate(group)}
    order = {ue: j for j, ue in enumerate(sum(parts, []))}
    result = []
    for i, (ue, bs) in enumerate(zip(tx.tolist(), rx.tolist(), strict=True)):
        x, y = [t["channel/cfr"][0, i : i + 1] for t in (a, b)]
        diff = differences(x, y)[0]
        result.append(
            dict(
                ue_id=ue,
                bs_id=bs,
                first_slot=order[ue],
                second_slot=slot[ue],
                los=[bool(t["quality/los_exists"][i]) for t in (a, b)],
                geometric=[bool(t["quality/geometric_exists"][i]) for t in (a, b)],
                valid_path_slots=[int(t["channel/cir/valid"][0, i].sum()) for t in (a, b)],
                **diff,
            )
        )
    return result


def run(whole, whole_pin, sharded, sharded_pin, output):
    refs = [open_truth(p) for p in (whole, sharded)]
    require([r.manifest_sha256 for r in refs] == [whole_pin, sharded_pin], "wrong truth pin")
    require(
        not any(output.resolve().is_relative_to(r.directory) for r in refs),
        "output overlaps source",
    )
    parts = _recipes(*(json.loads((r.directory / "manifest.json").read_bytes()) for r in refs))
    with open_h5_read(whole / "truth.h5") as a, open_h5_read(sharded / "truth.h5") as b:
        links = compare(a, b, parts)
    with publication(output) as tmp:
        require([open_truth(p) for p in (whole, sharded)] == refs, "source changed")
        write_record(
            tmp / "report.json",
            dict(
                parts=parts,
                whole_manifest_sha256=whole_pin,
                sharded_manifest_sha256=sharded_pin,
                links=links,
            ),
        )
    return checksum(output / "report.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("whole", "sharded", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("whole-pin", "sharded-pin"):
        p.add_argument("--" + key, required=True)
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()

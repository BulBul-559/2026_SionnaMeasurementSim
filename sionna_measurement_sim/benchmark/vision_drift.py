"""Attribute changes cautiously. An old GPU scene and a new CPU subset are different solves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.envmimo_reference import (
    check_scene,
    inspect_open_scene,
    verify_reference,
)
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import checksum, open_truth, publication, write_record

from .vision_cohort import require
from .vision_native import SCHEMA, _pinned


def differences(left, right):
    """Return null for undefined zero-reference relative errors and zero-gain dB."""
    require(left.ndim == 4 and left.shape == right.shape and len(left) > 0, "mismatched CFR")
    a, b = [x.reshape(len(x), -1).astype(np.complex128) for x in (left, right)]
    require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite CFR")
    norms = np.linalg.norm(a, axis=1)
    error = np.linalg.norm(a - b, axis=1)

    def db(row):
        power = np.mean(np.abs(row) ** 2)
        return float(10 * np.log10(power)) if power > 0 else None

    return [
        dict(
            first_db=db(a[i]),
            second_db=db(b[i]),
            max_abs=float(np.max(np.abs(a[i] - b[i]))),
            relative_l2=float(error[i] / norms[i]) if norms[i] > 0 else None,
        )
        for i in range(len(a))
    ]


def _identity(t):
    return list(zip(t["links/tx_id"][:].tolist(), t["links/rx_id"][:].tolist(), strict=True))


def _scene(root, row, scene):
    ref = open_truth(Path(scene["truth_dir"]))
    require(
        ref.manifest_sha256 == scene["manifest_sha256"] and ref.truth_id == scene["truth_id"],
        "wrong parent",
    )
    check_scene(root, row)
    with open_h5_read(root / row["h5_path"]) as old, open_h5_read(ref.directory / "truth.h5") as t:
        side, eligible, actual = inspect_open_scene(old, row)
        require(all(row[k] == v for k, v in actual.items()), "source metadata changed")
        pairs = _identity(t)
        require(
            len(pairs) == scene["counts"]["total"] == 32
            and np.array_equal(t["axes/frequencies_hz"][:], old["frequency/frequencies_hz"][:]),
            "wrong axes",
        )
        lookup = {p: i for i, p in enumerate(zip(side["ue_id"], side["bs_id"], strict=True))}
        local = np.array([lookup[key] for key in pairs])
        unique, inv = np.unique(local, return_inverse=True)
        require(len(unique) == len(local), "duplicate keys")
        old_cfr = old["cfr"][unique][inv]
        values = differences(old_cfr, t["channel/cfr"][0])
        results = json.loads(old["source/manifest_json"][()])["results"]
        origins = {i["shard_id"]: i for i in results}
        require(len(origins) == len(results), "ambiguous original shards")
        sid = old["source_shard_id"].asstr()[:]
        ordinals = old["source_local_tx_index"][:]
        fresh = t["quality/nonzero"][0] & (t["quality/mean_cfr_power_db"][0] >= -117)
        historical = np.isin(local, eligible)
        overlap = {k["truth_row"]: k["local_link_index"] for k in scene["links"]}
        require(
            overlap == {int(i): int(local[i]) for i in np.flatnonzero(historical & fresh)},
            "inconsistent overlap",
        )
        los = t["quality/los_exists"][:]
        for k, link in enumerate(values):
            i = int(local[k])
            ue, bs = pairs[k]
            entry = origins[sid[i]]
            ordinal = int(ordinals[i])
            require(
                0 <= ordinal < len(entry["global_tx_indices"])
                and entry["global_tx_indices"][ordinal] == ue
                and bs in entry["global_rx_indices"],
                "old shard membership changed",
            )
            link.update(
                ue_id=ue,
                bs_id=bs,
                old_local=i,
                truth_row=k,
                old_tx_slot=ordinal,
                old_tx_count=len(entry["global_tx_indices"]),
                old_rx_count=len(entry["global_rx_indices"]),
                first_pass=bool(historical[k]),
                second_pass=bool(fresh[k]),
                new_los=bool(los[k]),
                old_record_db=float(side["csi_power_db"][i]),
            )
        return dict(
            scene_id=row["scene_id"],
            split=row["split"],
            old_device=json.loads(old["source/config_snapshot_json"][()])["device"],
            new_backend=json.loads((ref.directory / "manifest.json").read_bytes())["recipe"][
                "solver_backend"
            ],
            links=values,
        )


def summarize(links):
    both = [k for k in links if k["first_pass"] and k["second_pass"]]
    valid = [v for v in links if v["first_db"] is not None]
    drift = [
        abs(v["second_db"] - v["first_db"])
        for v in both
        if v["first_db"] is not None and v["second_db"] is not None
    ]
    return dict(
        total=len(links),
        common=len(both),
        only_old=sum(k["first_pass"] and not k["second_pass"] for k in links),
        only_new=sum(k["second_pass"] and not k["first_pass"] for k in links),
        zero_to_nonzero=sum(k["first_db"] is None and k["second_db"] is not None for k in links),
        nonzero_to_zero=sum(k["first_db"] is not None and k["second_db"] is None for k in links),
        power_recheck_max_db=max(
            (abs(v["first_db"] - v["old_record_db"]) for v in valid), default=None
        ),
        common_median_abs_db=float(np.median(drift)) if drift else None,
        common_over_3db=sum(x > 3 for x in drift),
    )


def run(root, reference, factory, pin, cohort, cohort_pin, output):
    require(
        not any(
            output.resolve().is_relative_to(p.resolve()) for p in (root, reference, factory, cohort)
        ),
        "independent output required",
    )
    data = _pinned(cohort / "cohort.json", cohort_pin)
    require(
        data["schema"] == SCHEMA
        and data["source_root"] == str(root.resolve())
        and data["reference_sha256"] == pin,
        "unexpected source",
    )
    _, inventory = verify_reference(reference, root, factory, pin)
    lookup = {row["scene_id"]: row for row in inventory}
    scenes = [_scene(root, lookup[s["scene_id"]], s) for s in data["scenes"]]
    summary = summarize([v for s in scenes for v in s["links"]])
    with publication(output) as tmp:
        require(checksum(cohort / "cohort.json") == cohort_pin, "cohort changed")
        for s in data["scenes"]:
            check_scene(root, lookup[s["scene_id"]])
        write_record(
            tmp / "report.json", dict(cohort_sha256=cohort_pin, summary=summary, scenes=scenes)
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "factory", "cohort", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("pin", "cohort-pin"):
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    print(json.dumps(dict(summary=run(**vars(a)), sha256=checksum(a.output / "report.json"))))


if __name__ == "__main__":
    main()

"""Pin the installed EnvMIMO-3k m117 release without changing historical files.

This is a reference to metadata, link identities and side arrays. It is not a
content hash of CFR tensors or image assets. Version changes require a new pin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import canonical, checksum, publication, write_record

SPLIT = "m117_seed2026_scene_level"
PARTS = ("train", "val", "test")
PINS = {
    "manifest.json": "57d05774aef96f0bc2494992b9c9394be9410ebb22eeb8cea0e039fa5d266999",
    "registry.json": "301237173d4cf336a960e231b11afdc7cb1f28c9d1fab167c2c6266ae3da3bc9",
    "checksums.sha256": "19c3148bfd69914173acfb073fa02ef0c40bb783f3eae650615d519ff49826fc",
}
EXPECTED = {
    "train": (2326, 6199580, 5494518, 5269349),
    "val": (322, 804352, 710506, 682163),
    "test": (339, 934128, 817938, 783687),
}
M117 = "link_split_m117.parquet"
KEYS = (
    "scene_id",
    "h5_path",
    "num_links",
    "valid_link_count",
    "output_bytes",
    "cfr_shape",
    "dtype",
)


def _require(ok, what):
    if not ok:
        raise ValueError(f"EnvMIMO reference mismatch: {what}")


def _unique(rows):
    result = {}
    for row in rows:
        key = row["scene_id"]
        _require(key not in result, f"duplicate scene {key}")
        result[key] = row
    return result


def _source(root, factory):
    sd = root / "splits" / SPLIT
    reg = factory / "contracts/registry.json"
    for path in (root / "manifest.json", reg, sd / "checksums.sha256"):
        _require(checksum(path) == PINS[path.name], path)
    registry = json.loads(reg.read_bytes())
    _require(
        registry["protocols"]["formal_scene_split"] == SPLIT
        and registry["profile"] == {"name": "m117", "valid_mask": True, "csi_power_min_db": -117.0},
        "protocol",
    )
    installed = {}
    for item in registry["files"]:
        p = Path(item["source"])
        if p.parent == Path("splits") / SPLIT:
            actual = sd / p.name
            _require(
                p.name not in installed
                and actual.stat().st_size == item["bytes"]
                and checksum(actual) == item["sha256"],
                actual,
            )
            installed[p.name] = item["sha256"]
    _require(len(installed) == 9, "registered split files")
    checks = {
        name: sha
        for sha, name in (s.split() for s in (sd / "checksums.sha256").read_text().splitlines())
    }
    for name, sha in installed.items():
        _require(checks[name] == sha, name)
    _require(checksum(sd / M117) == checks[M117], M117)
    parent = json.loads((root / "manifest.json").read_bytes())
    scenes = _unique(parent["scenes"])
    assignment = _unique(
        json.loads(s) for s in (sd / "scene_split.jsonl").read_bytes().splitlines()
    )
    _require(
        parent["completed"] == parent["scene_count"] == len(scenes)
        and parent["failed"] == parent["skipped"] == 0
        and scenes.keys() == assignment.keys(),
        "manifest coverage",
    )
    _require({p.stem for p in (root / "scenes").glob("*.h5")} == scenes.keys(), "H5 set")
    for name in ("all", *PARTS):
        ids = (sd / f"{name}_scenes.txt").read_text().splitlines()
        wanted = {k for k, v in assignment.items() if name == "all" or v["split"] == name}
        _require(len(ids) == len(wanted) and set(ids) == wanted, f"{name} membership")
        if name == "all":
            positional = sum(a != b for a, b in zip(scenes, ids, strict=True))
    for key, row in scenes.items():
        other = assignment[key]
        _require(
            row["h5_path"] == f"scenes/{key}.h5"
            and row["status"] == "completed"
            and other["split"] in PARTS
            and all(row[k] == other[k] for k in KEYS),
            key,
        )
    old = json.loads((sd / "split_manifest.json").read_bytes())
    changes = {}
    for name, sha in {
        **old["scene_list_sha256"],
        "manifest.json": old["dataset_manifest_sha256"],
    }.items():
        now = PINS[name] if name in PINS else installed[name]
        if now != sha:
            changes[name] = {"historical": sha, "installed": now}
    _require(
        set(changes) == {"manifest.json", "all_scenes.txt", "train_scenes.txt"},
        "unexpected historical differences",
    )
    return {
        "contract": "envmimo3k_m117_reference_v1",
        "split": SPLIT,
        "inputs": dict(PINS),
        "registered_files": installed,
        "legacy_differences": changes,
        "indices": {
            M117: checks[M117],
            "link_index.parquet": checksum(root / "link_index.parquet"),
        },
        "order_mismatches": positional,
        "cfr_payload_hashed": False,
        "images_hashed": False,
    }, [assignment[key] for key in scenes]


def _stamp(path):
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)


def inspect_open_scene(f, row: dict) -> tuple[dict, np.ndarray, dict]:
    """Return verified side arrays, selected m117 rows and observed evidence.

    The caller owns the handle and checks the file stamp and external evidence.
    No CFR payload or Parquet reader is required.
    """
    key = row["scene_id"]
    n = row["num_links"]
    h = hashlib.sha256()
    for name, value in (
        ("scene_id", key),
        ("link/tx_role", "ue"),
        ("link/rx_role", "bs"),
        ("link/phy_link_direction", "uplink"),
    ):
        _require(f[name].asstr()[()] == value, f"{key} {name}")
    _require(f["cfr"].shape == (n, 16, 2, 768) and f["cfr"].dtype == "complex64", f"{key} CFR")
    hz = f["frequency/frequencies_hz"][:]
    _require(np.array_equal(hz, 3488495000.0 + np.arange(768) * 30000), f"{key} frequency")
    arrays = {}
    for k, typ, tail in (
        ("link_id", "<i8", ()),
        ("bs_id", "<i8", ()),
        ("ue_id", "<i8", ()),
        ("valid_mask", "?", ()),
        ("csi_power_db", "<f4", ()),
        ("tx_pos", "<f4", (3,)),
        ("rx_pos", "<f4", (3,)),
        ("target_xy", "<f4", (2,)),
    ):
        ds = f[k]
        _require(ds.shape == (n, *tail) and ds.dtype == np.dtype(typ), f"{key} {k}")
        a = arrays[k] = ds[:]
        _require(np.isfinite(a).all(), f"{key} nonfinite {k}")
        h.update(a.tobytes())
    _require(
        np.array_equal(arrays["link_id"], np.arange(n))
        and np.array_equal(arrays["target_xy"], arrays["tx_pos"][:, :2])
        and arrays["valid_mask"].sum() == row["valid_link_count"],
        f"{key} identity",
    )
    selected = np.flatnonzero(arrays["valid_mask"] & (arrays["csi_power_db"] >= -117))
    return arrays, selected, {"side_sha256": h.hexdigest(), "m117_count": len(selected)}


def _inspect(root, row):
    key = row["scene_id"]
    path = root / row["h5_path"]
    before = _stamp(path)
    _require(
        path.resolve() == root.resolve() / "scenes" / f"{key}.h5"
        and before[0] == row["output_bytes"],
        f"{key} H5 path/size",
    )
    with open_h5_read(path) as f:
        arrays, selected, evidence = inspect_open_scene(f, row)
    _require(before == _stamp(path), f"{key} changed during read")
    return {**evidence, "mtime_ns": before[1]}, arrays, selected


def check_scene(root: Path, row: dict) -> None:
    evidence, _, _ = _inspect(root, row)
    _require(all(row[k] == v for k, v in evidence.items()), f"{row['scene_id']} evidence")


class _Rows:
    """Sequential bounded join with row groups independent of scene boundaries."""

    def __init__(self, path, filtered):
        import pyarrow.parquet as pq

        fields = [
            "scene_id",
            "scene_h5_path",
            "global_link_id",
            "local_link_index",
            "bs_id",
            "ue_id",
            "valid_mask",
            "csi_power_db",
        ] + [
            f"{k}_{d}_m" for k in ("tx", "rx", "target") for d in ("xy" if k == "target" else "xyz")
        ]
        if filtered:
            fields.extend(["profile", "split", "profile_link_index", "split_link_index"])
        self.stream = pq.ParquetFile(path).iter_batches(32768, columns=fields, use_threads=False)
        self.batch = {}
        self.remaining = 0

    def take(self, n):
        parts = []
        while n:
            if self.remaining == 0:
                block = next(self.stream, None)
                _require(block is not None, "short Parquet")
                self.batch = {
                    k: col.to_numpy(zero_copy_only=False)
                    for k, col in zip(block.schema.names, block.columns, strict=True)
                }
                self.remaining = len(block)
            size = min(n, self.remaining)
            parts.append({k: v[:size] for k, v in self.batch.items()})
            self.batch = {k: v[size:] for k, v in self.batch.items()}
            self.remaining -= size
            n -= size
        if len(parts) == 1:
            return parts[0]
        return {k: np.concatenate([part[k] for part in parts]) for k in self.batch}

    def finish(self):
        _require(not self.remaining and next(self.stream, None) is None, "extra Parquet rows")


def _compare(table, row, arrays, ids):
    key = row["scene_id"]
    _require(
        len(ids) > 0
        and np.all(table["scene_id"] == key)
        and np.all(table["scene_h5_path"] == row["h5_path"])
        and np.array_equal(table["local_link_index"], ids),
        f"{key} Parquet row identity",
    )
    for k in ("bs_id", "ue_id", "valid_mask", "csi_power_db"):
        _require(np.array_equal(table[k], arrays[k][ids]), f"{key} Parquet {k}")
    for name, k in (("rx_pos", "rx"), ("tx_pos", "tx"), ("target_xy", "target")):
        for i in range(arrays[name].shape[1]):
            col = f"{k}_{'xyz'[i]}_m"
            _require(np.array_equal(table[col], arrays[name][ids, i]), f"{key} Parquet {col}")
    start = int(table["global_link_id"][0] - ids[0])
    _require(np.array_equal(table["global_link_id"], start + ids), f"{key} global ID")
    return start


def _scan(root, plan):
    raw = _Rows(root / "link_index.parquet", False)
    legacy = _Rows(root / "splits" / SPLIT / M117, True)
    count = {k: 0 for k in PARTS}
    current = profile = lower = 0
    result = []
    for scene in plan:
        row = {k: scene[k] for k in (*KEYS, "split")}
        split = row["split"]
        n = row["num_links"]
        evidence, arrays, ids = _inspect(root, row)
        row.update(evidence)
        row["global_start"] = _compare(raw.take(n), row, arrays, np.arange(n))
        m = len(ids)
        _require(m > 0, row["scene_id"] + " empty m117")
        t = legacy.take(m)
        old = row["legacy_global_start"] = _compare(t, row, arrays, ids)
        _require(
            row["global_start"] == current
            and old >= lower
            and np.all(t["profile"] == "m117")
            and np.all(t["split"] == split)
            and np.array_equal(t["profile_link_index"], profile + np.arange(m))
            and np.array_equal(t["split_link_index"], count[split] + np.arange(m)),
            row["scene_id"] + " index continuity/split",
        )
        count[split] += m
        current += n
        lower = old + n
        profile += m
        result.append(row)
    raw.finish()
    legacy.finish()
    return sorted(result, key=lambda r: r["scene_id"])


def _summary(source, rows):
    counts = {}
    for part in PARTS:
        subset = [r for r in rows if r["split"] == part]
        values = {
            "scenes": len(subset),
            **{
                k: sum(r[k] for r in subset)
                for k in ("num_links", "valid_link_count", "m117_count")
            },
        }
        _require(tuple(values.values()) == EXPECTED[part], part + " totals")
        counts[part] = values
    offsets = {}
    for row in rows:
        key = str(row["legacy_global_start"] - row["global_start"])
        stats = offsets.setdefault(key, {"scenes": 0, "m117_count": 0})
        stats["scenes"] += 1
        stats["m117_count"] += row["m117_count"]
    return {
        **source,
        "counts": counts,
        "legacy_minus_current": offsets,
        "total_h5_bytes": sum(r["output_bytes"] for r in rows),
        "inventory_sha256": hashlib.sha256(_inventory(rows)).hexdigest(),
    }


def _inventory(rows):
    return b"".join(canonical(row) + b"\n" for row in rows)


def _unchanged(root, rows):
    for row in rows:
        p = root / row["h5_path"]
        _require(
            p.resolve() == root.resolve() / row["h5_path"]
            and _stamp(p)[:2] == (row["output_bytes"], row["mtime_ns"]),
            f"{p} drift",
        )


def build_reference(directory: Path, root: Path, factory: Path) -> str:
    for p in (root, factory):
        _require(not directory.resolve().is_relative_to(p.resolve()), "output inside input")
    with publication(directory) as stage:
        source, plan = _source(root, factory)
        rows = _scan(root, plan)
        summary = _summary(source, rows)
        _require(_source(root, factory)[0] == source, "input drift while building")
        _unchanged(root, rows)
        (stage / "inventory.jsonl").write_bytes(_inventory(rows))
        write_record(stage / "reference.json", summary)
        pin = checksum(stage / "reference.json")
    return pin


def verify_reference(
    directory: Path, root: Path, factory: Path, pin: str, *, full: bool = False
) -> tuple[dict, list[dict]]:
    raw = (directory / "reference.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, "external pin")
    summary = json.loads(raw)
    content = (directory / "inventory.jsonl").read_bytes()
    _require(hashlib.sha256(content).hexdigest() == summary["inventory_sha256"], "inventory")
    rows = [json.loads(line) for line in content.splitlines()]
    source, plan = _source(root, factory)
    index = _unique(plan)
    _require(_unique(rows).keys() == index.keys() and _summary(source, rows) == summary, "summary")
    for r in rows:
        _require(all(r[k] == index[r["scene_id"]][k] for k in (*KEYS, "split")), "scene metadata")
    if full:
        _require(_scan(root, plan) == rows, "full audit")
    _unchanged(root, rows)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--factory", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true")
    action.add_argument("--verify", metavar="SHA256")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    params = args.reference, args.root, args.factory
    if args.build:
        print(build_reference(*params))
    else:
        summary, _ = verify_reference(*params, args.verify, full=args.full)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

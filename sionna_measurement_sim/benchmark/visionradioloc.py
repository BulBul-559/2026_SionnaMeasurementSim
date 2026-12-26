"""Compare one frozen EnvMIMO pilot with the real VisionRadioLoc CPU data loader."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import PIL
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .training_io import _FIELDS, _SPLIT, Batch, freeze_batches, read_batch

_SEED = 4115
_ROWS = 32
_BATCH = 16
_SCENES = ("front3d_0001", "front3d_0003", "front3d_0007", "front3d_0008")
_PLAN = "edaa266dbaec0d02f3d0e043b94696e5674020a4fbb7816652f3160afc4879c1"
_PAYLOAD = "f513e9a5fe0715c2fa69b1c058d9dc89547e049cbcb07726cb87814dfc3340e4"
_EPS = 1.0e-12
# (absolute, relative). Other fields, including the padded images, must match exactly.
_TOLERANCES = {"csi_input": (1e-6, 1e-5), "csi_power_db": (3e-5, 0.0)}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value) -> str:
    return _sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def _source(vrl: Path) -> dict:
    """Fingerprint imported worktree bytes, not just HEAD or the staged versions."""
    files = {}
    for name, module in tuple(sys.modules.items()):
        if name == "vision_radio_loc" or name.startswith("vision_radio_loc."):
            path = Path(module.__file__).resolve(strict=True)
            if not path.is_relative_to(vrl / "src/vision_radio_loc") or path.suffix != ".py":
                raise ValueError(f"unexpected VRL import: {path}")
            files[str(path.relative_to(vrl))] = _sha(path.read_bytes())
    if not files:
        raise ValueError("no VisionRadioLoc source loaded")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(vrl), *args], text=True
        ).rstrip()

    return {
        "head": git("rev-parse", "HEAD"),
        "loaded_source_sha256": _digest(files),
        "loaded_files": files,
        "loaded_dirty": git("status", "--porcelain", "-uall", "--", *sorted(files)).splitlines(),
    }


def _consumer(vrl: Path):
    sys.path.insert(0, str(vrl / "src"))
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        from vision_radio_loc.data import link_dataset
        from vision_radio_loc.encoders import csi
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous
    return link_dataset, csi


def _boundary_names(inventory):
    ordered = sorted(inventory, key=lambda row: row["global_start"])
    before, after = [], []
    cursor, shifted = 0, False
    for row in ordered:
        delta = row["legacy_global_start"] - row["global_start"]
        if (row["global_start"] != cursor or row["num_links"] <= 0
                or delta not in (0, 1920) or (shifted and delta == 0)):
            raise ValueError("expected contiguous inventory with one 0 to 1920 boundary")
        cursor += row["num_links"]
        shifted = delta == 1920
        if row["split"] == "train":
            (after if shifted else before).append(row["scene_id"])
    if min(len(before), len(after)) < 2:
        raise ValueError("need two train scenes on each side of the ID boundary")
    return before[-2:] + after[:2]


def _select(root, inventory, *, boundary=False):
    folder = root / "splits" / _SPLIT
    train = (folder / "train_scenes.txt").read_text().splitlines()
    names = _boundary_names(inventory) if boundary else train[:len(_SCENES)]
    if not boundary and tuple(names) != _SCENES:
        raise ValueError("training pilot scenes changed")
    index = {row["scene_id"]: row for row in inventory}
    if len(index) != len(inventory):
        raise ValueError("duplicate inventory scene")
    selected = {s: index[s] for s in names}
    for s, row in selected.items():
        if (s not in train or not s or Path(s).name != s
                or row["split"] != "train" or row["h5_path"] != f"scenes/{s}.h5"):
            raise ValueError(f"unexpected training scene path or split: {s}")
    return selected


def _view(root: Path, selected: dict, work: Path) -> tuple[Path, str]:
    """Expose only the selected original split records, images and H5 paths to VRL."""
    split = Path("splits") / _SPLIT / "scene_split.jsonl"
    records = {}
    with (root / split).open("rb") as f:
        for line in f:
            row = json.loads(line)
            s = row["scene_id"]
            if s not in selected:
                continue
            if (s in records or row["split"] != "train"
                    or row["h5_path"] != selected[s]["h5_path"]):
                raise ValueError(f"unexpected split record: {s}")
            records[s] = line
    if records.keys() != selected.keys():
        raise ValueError("missing boundary split record")
    view = work / "scene_view"
    (view / split).parent.mkdir(parents=True)
    content = b"".join(records.values())
    (view / split).write_bytes(content)
    (view / "assets").mkdir()
    (view / "scenes").mkdir()
    for s, row in selected.items():
        for relative in (Path("assets") / s, Path(row["h5_path"])):
            source = root / relative
            target = view / relative
            target.symlink_to(source, target_is_directory=source.is_dir())
            if not target.samefile(source):
                raise ValueError(f"incorrect boundary view target: {relative}")
    return view, _sha(content)


def _assets(root: Path, selected: dict):
    images, metadata = {}, {}
    for scene in selected:
        folder = root / "assets" / scene
        png = (folder / "floorplan_1p60.png").read_bytes()
        raw = (folder / "meta.json").read_bytes()
        meta = json.loads(raw)
        mpp = float(meta["resolution_m_per_pixel"])
        with Image.open(BytesIO(png)) as image:
            if (list(reversed(image.size)) != meta["grid_shape"]
                    or not np.isfinite(mpp) or mpp <= 0):
                raise ValueError(f"invalid image size or resolution: {scene}")
            images[scene] = np.asarray(image.convert("L"), dtype=np.float32) / 255
        metadata[scene] = {
            "png_sha256": _sha(png), "meta_sha256": _sha(raw),
            "meter_per_pixel": mpp, "grid_shape": meta["grid_shape"],
        }
    return images, metadata


def _records(records, root: Path, selected: dict) -> dict:
    slots = {r.scene_key: i for i, r in enumerate(records)}
    if slots.keys() != selected.keys() or len(records) != len(selected):
        raise ValueError("VRL records skipped, duplicated or substituted a pilot scene")
    for record in records:
        s = record.scene_key
        if (record.split != "train" or record.h5_layout != "scene_h5_link"
                or record.result_files != (root / selected[s]["h5_path"],)
                or record.image_file != root / "assets" / s / "floorplan_1p60.png"):
            raise ValueError(f"VRL record identity mismatch: {s}")
    return slots


def _open(stack, root, selected, check_scene, *, boundary):
    scenes, sources = {}, {}
    for scene, row in selected.items():
        # The pinned per-scene check validates identity, direction, axes, counts,
        # dtypes, all side columns and file metadata, without scanning all CFR.
        check_scene(root, row)
        h = stack.enter_context(h5py.File(root / row["h5_path"], "r"))
        sources[scene] = {k: h[k] for k in (*_FIELDS, "csi_power_db")} | {"bs": h["rx_pos"]}
        scenes[scene] = h
    batches = freeze_batches(scenes, rows_per_scene=_ROWS, batch_size=_BATCH, seed=_SEED)
    if not boundary and _digest(batches) != _PLAN:
        raise ValueError("pilot request order or batch boundaries changed")
    return sources, batches


def _plan(batches, selected, sources, slots):
    keys = [key for batch in batches for key in batch]
    gids = [selected[s]["global_start"] + i for s, i in keys]
    count = _ROWS * len(selected)
    if (len(keys) != count or len(set(keys)) != count or len(set(gids)) != count
            or any(len(b) != _BATCH for b in batches)):
        raise ValueError("duplicate or missing sample identity")
    return {
        "metadata": {"kind": "scene_dataset_link_index_plan", "version": 1,
                     "split": "train", "selected_link_count": count},
        "record_index": [slots[s] for s, _ in keys],
        "local_link_index": [i for _, i in keys],
        "global_link_id": gids,
        **{k: [int(sources[s][k][i]) for s, i in keys] for k in ("ue_id", "bs_id")},
    }


def _check(name, tensor, expected, errors):
    a = tensor.numpy()
    b = np.asarray(expected)
    if a.dtype != b.dtype or a.shape != b.shape or not np.isfinite(a).all():
        raise ValueError(f"bad dtype, shape or nonfinite value: {name}")
    error = 0.0
    if not np.array_equal(a, b):
        if name not in _TOLERANCES:
            raise ValueError(f"value mismatch: {name}")
        atol, rtol = _TOLERANCES[name]
        error = float(np.max(np.abs(a - b)))
        if not np.allclose(a, b, atol=atol, rtol=rtol):
            raise ValueError(f"{name} max absolute error {error}")
    errors[name] = max(error, errors.get(name, 0.0))


def _compare(batch: Batch, raw, actual, *, selected, slots, assets, csi, errors, root):
    names = [s for s, _ in batch]
    paths = [str(root / selected[s]["h5_path"]) for s in names]
    if actual["scene_key"] != names or actual["h5_path"] != paths:
        raise ValueError("scene or path order mismatch")
    if (not np.array_equal(raw["link_id"], [i for _, i in batch])
            or not np.isfinite(raw["cfr"]).all() or not np.isfinite(raw["csi_power_db"]).all()):
        raise ValueError("invalid SionnaSim reference batch")
    images, meta = assets
    sizes = np.array([images[s].shape for s in names], dtype=np.int64)
    mpp = np.array([meta[s]["meter_per_pixel"] for s in names], dtype=np.float32)
    bs = raw["bs"][:, :2].astype(np.float32)
    pixels = bs / mpp[:, None]
    pixels[:, 1] = sizes[:, 0].astype(np.float32) - pixels[:, 1]
    expected = {
        "record_index": np.array([slots[s] for s in names], dtype=np.int64),
        "local_link_index": raw["link_id"].astype(np.int64),
        "global_link_id": np.array([selected[s]["global_start"] + i for s, i in batch],
                                   dtype=np.int64),
        "global_tx_index": raw["ue_id"].astype(np.int64),
        "global_rx_index": raw["bs_id"].astype(np.int64),
        "target_xy_m": raw["target_xy"].astype(np.float32),
        "bs_xy_m": bs, "bs_xy_px": pixels, "orig_size": sizes, "meter_per_pixel": mpp,
        "csi_input": csi.cfr_batch_to_energy_norm_complex(raw["cfr"], eps=_EPS),
        "csi_power_db": csi.cfr_batch_power_db(raw["cfr"], eps=_EPS),
    }
    expected["local_tx_index"] = expected["global_tx_index"]
    expected["local_rx_index"] = expected["global_rx_index"]
    for name, reference in expected.items():
        _check(name, actual[name], reference, errors)
    height, width = ((sizes.max(0) + 31) // 32) * 32
    for name in ("image", "valid_pixel_mask"):
        if tuple(actual[name].shape) != (len(batch), 1, height, width):
            raise ValueError(f"invalid padded shape: {name}")
    for j, scene in enumerate(names):
        h, w = sizes[j]
        mask = np.zeros((height, width), dtype=bool)
        mask[:h, :w] = True
        padded = np.zeros_like(mask, dtype=np.float32)
        padded[:h, :w] = images[scene]
        _check("image", actual["image"][j, 0], padded, errors)
        _check("valid_pixel_mask", actual["valid_pixel_mask"][j, 0], mask, errors)
    return float(np.max(np.abs(actual["csi_power_db"].numpy() - raw["csi_power_db"])))


def _boundary_ids(order, returned, selected):
    """Compare current Parquet, legacy m117 and actual post-collate IDs in sampler order."""
    keys = [key for batch in order for key in batch]
    old = [selected[s]["legacy_global_start"] + i for s, i in keys]
    current = [selected[s]["global_start"] + i for s, i in keys]
    if returned != current or len(set(old)) != len(keys):
        raise ValueError("wrong returned global ID or non-unique legacy ID")
    pairs = []
    for (s, i), gid, legacy, got in zip(keys, current, old, returned, strict=True):
        pairs.append({"scene_id": s, "local_link_index": i, "global_link_id": gid,
                      "legacy_global_link_id": legacy, "returned_global_link_id": got,
                      "legacy_minus_current": legacy - gid})
    before = [r for r in pairs if r["legacy_minus_current"] == 0]
    after = [r for r in pairs if r["legacy_minus_current"] == 1920]
    if len(before) != 2 * _ROWS or len(after) != 2 * _ROWS:
        raise ValueError("boundary sample coverage mismatch")
    return {
        "legacy_global_link_id_sha256": _digest(old),
        "returned_global_link_id_sha256": _digest(returned),
        "id_comparison_sha256": _digest(pairs),
        "legacy_minus_current_counts": {"0": len(before), "1920": len(after)},
        "last_unshifted_sample": max(before, key=lambda r: r["global_link_id"]),
        "first_shifted_sample": min(after, key=lambda r: r["global_link_id"]),
    }


def _measure(ds, collate, batches, sources, *, timing, boundary, **inputs):
    loader = DataLoader(ds, batch_size=_BATCH, shuffle=False, num_workers=0, collate_fn=collate)
    it = iter(loader)
    errors = {}
    digest = hashlib.sha256()
    order, elapsed, reference, returned_ids = [], [], [], []
    max_delta = 0.0
    for batch in batches:
        start = time.perf_counter()
        actual = next(it)
        elapsed.append(time.perf_counter() - start)
        start = time.perf_counter()
        raw, _, count = read_batch(sources, batch, merged=True)
        reference.append(time.perf_counter() - start)
        if count != len(batch):
            raise ValueError("unexpected H5 gather count")
        for field in _FIELDS:
            digest.update(memoryview(raw[field]).cast("B"))
        delta = _compare(batch, raw, actual, errors=errors, **inputs)
        max_delta = max(delta, max_delta)
        order.append(list(zip(actual["scene_key"], actual["local_link_index"].tolist(),
                              strict=True)))
        returned_ids.extend(actual["global_link_id"].tolist())
        del actual, raw
    if (next(it, None) is not None or _digest(order) != _digest(batches)
            or (not boundary and digest.hexdigest() != _PAYLOAD)):
        raise ValueError("consumer order, batch count or frozen source payload changed")
    result = {
        "returned_plan_sha256": _digest(order), "source_payload_sha256": digest.hexdigest(),
        "max_abs_error": errors, "max_abs_consumer_vs_stored_power_db": max_delta,
        "tolerance_atol_rtol": _TOLERANCES,
    }
    if boundary:
        result.update(_boundary_ids(order, returned_ids, inputs["selected"]))
    if timing:
        result["timing"] = {
            "next_ms": [t * 1e3 for t in elapsed],
            "merged_gather_ms": [t * 1e3 for t in reference],
            "scope": "One pass, loader next() includes images, features and collate. "
                     "Merged gather runs second, H5 fields only. No speedup inference.",
        }
    return result


def _outside(output, inputs):
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    destination = output.resolve()
    for path in inputs:
        if destination.is_relative_to(path.resolve(strict=True)):
            raise ValueError(f"output must be outside input: {path}")
    return destination


def run(*, reference: Path, root: Path, factory: Path, pin: str, vrl: Path,
        output: Path, timing: bool = False, boundary: bool = False) -> dict:
    """Publish one new JSON only after a fully verified, read-only comparison."""
    from ..io.envmimo_reference import check_scene, verify_reference

    root, reference, factory, vrl = (
        p.resolve(strict=True) for p in (root, reference, factory, vrl)
    )
    output = _outside(output, [root, reference, factory, vrl, Path(__file__).parents[2]])
    _, inventory = verify_reference(reference, root, factory, pin, full=False)
    selected = _select(root, inventory, boundary=boundary)
    output = _outside(output, [root / "assets" / s for s in selected])
    links, csi = _consumer(vrl)
    code = _source(vrl)
    assets = _assets(root, selected)
    with ExitStack() as stack:
        sources, batches = _open(stack, root, selected, check_scene, boundary=boundary)
        output.parent.mkdir(parents=True, exist_ok=True)
        work = Path(stack.enter_context(TemporaryDirectory(dir=output.parent)))
        dataset, view_sha = _view(root, selected, work) if boundary else (root, None)
        records = links.build_scene_dataset_records(dataset, split="train", limit=len(selected))
        slots = _records(records, dataset, selected)
        plan = _plan(batches, selected, sources, slots)
        path = work / "plan.json"
        path.write_text(json.dumps(plan, sort_keys=True))
        ds = links.CfrLinkDataset(
            scene_dataset_root=dataset, split="train", scene_limit=len(selected),
            link_index_path=path, cache_root=None, seed=_SEED,
            candidate_strategy="vision_token", include_image=True, include_csi_input=True,
            include_csi_power=True, csi_feature_mode="energy_norm_complex",
            csi_energy_norm_eps=_EPS,
        )
        with closing(ds):
            if (_records(ds.records, dataset, selected) != slots
                    or not isinstance(ds.index, links.TensorLinkIndex)
                    or len(ds) != len(plan["global_link_id"])):
                raise ValueError("consumer index mismatch")
            result = _measure(
                ds, links.cfr_link_collate_fn, batches, sources, timing=timing,
                selected=selected, slots=slots, assets=assets, csi=csi, root=dataset,
                boundary=boundary,
            )
        if _source(vrl) != code or _assets(root, selected)[1] != assets[1]:
            raise ValueError("VRL source or image inputs changed during comparison")
        if boundary:
            result["scene_split_view_sha256"] = view_sha
        scope = ("Two nearest train scenes per side of the 0 to 1920 legacy ID shift. "
                 "Four-record temporary view. Boundary hashes are observed in this run."
                 if boundary else "First four train scenes, frozen request and payload hashes.")
        result.update({
            "mode": "boundary" if boundary else "first_four",
            "schema": "sionnasim_vrl_pilot_v1", "reference_sha256": pin,
            "reference": str(reference), "root": str(root), "factory": str(factory),
            "vrl": str(vrl), "consumer": code,
            "versions": {"numpy": np.__version__, "torch": torch.__version__,
                         "h5py": h5py.__version__, "pillow": PIL.__version__},
            "split_id": _SPLIT, "split": "train", "seed": _SEED, "scenes": list(selected),
            "assets": assets[1], "record_index": slots, "rows_per_scene": _ROWS,
            "batch_size": _BATCH, "batches": len(batches), "unique": len(ds),
            "plan_sha256": _digest(batches), "tensor_plan_sha256": _digest(plan),
            "global_link_id_sha256": _digest(plan["global_link_id"]),
            "global_start": {s: row["global_start"] for s, row in selected.items()},
            "legacy_global_start": {s: row["legacy_global_start"] for s, row in selected.items()},
            "scope": f"{scope} Verified H5 only. CPU, zero workers, "
                     "scene H5, vision_token, no model, training, cache files, noise or GPU. "
                     "Asset hashes are observed here, not certified by the H5 reference.",
            "identity": "root/link_index.parquet global_start + local_link_index. "
                        "VRL relays IDs from the supplied tensor plan.",
            "filter": "Stored valid_mask and stored csi_power_db >= -117 only, before sampling.",
            "features": "Per-row VRL energy_norm_complex, power and collate vs "
                        "SionnaSim merged raw H5 + VRL batch transforms. "
                        "Power computed with epsilon is not a selection criterion.",
            "eps": _EPS, "torch_threads": torch.get_num_threads(),
        })
        report = work / "result.json"
        report.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.link(report, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "root", "factory", "vrl", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--boundary", action="store_true",
                        help="Check two train scenes per side of the 1920 legacy ID shift.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(**vars(args))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

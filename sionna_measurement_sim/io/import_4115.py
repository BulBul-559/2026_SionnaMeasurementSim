"""Import a single static 4115sim archive as independent, immutable V3 truth.

Only historical direct CFR is eligible. Even a CFR-only publication requires the
original CIR to establish incoherent power, geometry and the three omitted tones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from sionna_measurement_sim.config.schema import RTConfig
from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.domain.stages import TruthData, TruthRef
from sionna_measurement_sim.io.stage_contract import _contents
from sionna_measurement_sim.io.stage_store import checksum, publish_truth
from sionna_measurement_sim.postprocess import replay_4115 as replay
from sionna_measurement_sim.ranging import frequency

IMPORT_VERSION = "1.0.0"


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _spec(cfg: dict, raw: h5py.File, packed: h5py.File, include_cir: bool) -> TruthSpec:
    meta = raw["meta"]
    _require(
        meta["contract_name"].asstr()[()] == "sionna_measurement_sim_hdf5"
        and meta["schema_version"].asstr()[()] == "2.3.0"
        and meta["output_profile"].asstr()[()] == "full"
        and meta["truth_branch_enabled"][()]
        and not meta["observation_branch_enabled"][()]
        and set(meta["output_products"].asstr()[:]) == {"cfr_truth", "cir_truth"}
        and meta["unit_convention"].asstr()[()] == "si_mks",
        "expected a 4115sim truth-only 2.3.0 archive",
    )
    snap = json.loads(meta["config_snapshot"].asstr()[()])
    inp = cfg["input"]
    _require(
        inp["coordinate_system"] == "scene_local_xyz_m"
        and meta["coordinate_system"].asstr()[()] == "right_handed_xyz"
        and inp["scene_id"] in {"room02", "room03"},
        "unrecognized 4115sim scene or coordinates",
    )
    for field, source in (
        ("scene_id", "scene/scene_id"),
        ("map_id", "scene/map_id"),
        ("label_file", "input/label_file"),
        ("scene_file", "input/scene_file"),
    ):
        _require(raw[source].asstr()[()] == snap[field] == inp[field], f"wrong {field}")
    plan = json.loads(packed.attrs["plan"])
    historical = Path(packed.attrs["source"])
    _require(
        historical.parts[-2:] == ("raw", "results.h5")
        and historical.parent.parent.name == Path(plan["destination"]).name
        and Path(plan["config"]).stem == Path(plan["destination"]).name
        and replay._CHANNELS.get(Path(plan["config"]).stem.split("_")[-1]) == plan["center_hz"],
        "packed source identity mismatch",
    )
    carrier = cfg["carrier"]
    center = carrier["center_frequency_hz"]
    spacing = replay._check_axes(raw, packed, center)
    _require(
        plan["room"] == inp["scene_id"]
        and plan["center_hz"] == center
        and plan["tone_spacing_hz"] == spacing
        and plan["exclude_bins"] == [-1, 0, 1]
        and plan["working_tones"] == 245
        and plan["cfr_tones"] == 242
        and plan["link"] == "UE_TX_to_BS_RX"
        and plan["fft_size"] == 256,
        "packed plan mismatch",
    )
    for field, value in (
        ("center_frequency_hz", center),
        ("bandwidth_hz", 245 * spacing),
        ("num_subcarriers", 245),
    ):
        _require(
            snap[field] == carrier[field] == raw[f"frequency/{field}"][()] == value,
            f"frequency metadata mismatch: {field}",
        )
    _require(
        carrier["subcarrier_spacing_hz"] == spacing
        and snap["num_time_steps"] == cfg["motion"]["num_time_steps"] == 1
        and snap["sampling_frequency_hz"] == cfg["motion"]["sampling_frequency_hz"] == 0
        and not cfg["motion"]["enabled"]
        and not cfg["phy"]["enabled"]
        and snap["max_bs"] == inp["max_bs"] == 1
        and snap["max_ue"] == inp["max_ue"] == 36
        and snap["seed"] == cfg["runtime"]["seed"] == meta["random_seed"][()]
        and cfg["link"]["phy_link_direction"]
        == snap["link_config"]["phy_link_direction"]
        == "uplink",
        "expected a static, uplink, single-snapshot 4115sim recipe",
    )
    _require(
        cfg["rt"].keys() == RTConfig.model_fields.keys(),
        "incomplete RT settings",
    )
    for key, value in cfg["rt"].items():
        if key != "engine":
            _require(snap[key] == value, f"RT metadata mismatch: {key}")
    _require(
        snap["normalize_delays"] is False and snap["normalize_cfr"] is False,
        "normalized channels unsupported",
    )
    arrays = {}
    for role in ("ue", "bs"):
        item = dict(cfg["antenna"][role + "_array"])
        _require(item.pop("type") == "planar", "array type")
        for k in (
            "num_rows",
            "num_cols",
            "pattern",
            "polarization",
            "orientation_mode",
            "orientation_rad",
        ):
            _require(item[k] == snap[f"{role}_{k}"], f"array metadata mismatch: {k}")
        _require(
            snap[role + "_spacing_lambda"]
            == [item["vertical_spacing_lambda"], item["horizontal_spacing_lambda"]],
            "array spacing mismatch",
        )
        velocity = role + "_velocity_mps"
        _require(snap[velocity] == cfg["motion"][velocity] == [0, 0, 0], "non-static velocity")
        arrays[role] = item
        arrays[velocity] = snap[velocity]
    return TruthSpec(
        input=inp,
        grid={"carrier_hz": center, "spacing_hz": spacing, "count": 245, "layout": "centered_fft"},
        direction="uplink",
        seed=snap["seed"],
        snapshots=snap["num_time_steps"],
        sampling_hz=snap["sampling_frequency_hz"],
        rt=cfg["rt"],
        products=("cfr", "cir") if include_cir else ("cfr",),
        **arrays,
    )


def _devices(raw: h5py.File, packed: h5py.File, spec: TruthSpec) -> dict:
    fields = {}
    for axis, role, n in (("tx", "ue", 36), ("rx", "bs", 1)):
        ids = packed[role + "_id"][:]
        _require(ids.dtype.kind in "iu", "non-integer endpoint ID")
        fields["links/" + axis + "_id"] = ids.astype(np.int64)
        arr = getattr(spec, role)
        antenna = "antenna/" + axis + "_"
        dev = "devices/" + axis + "_"
        positions = raw["topology/" + axis + "_positions_m"][:]
        orientation = raw[dev + "orientation_rad"][:]
        velocity = raw[dev + "velocity_mps"][:]
        _require(
            positions.shape == (n, 3)
            and orientation.shape == velocity.shape == (1, n, 3)
            and raw[antenna + "orientation_mode"].asstr()[()] == arr.orientation_mode == "fixed"
            and np.allclose(orientation, arr.orientation_rad, rtol=0, atol=1e-7)
            and not np.any(velocity),
            f"unexpected {role} pose",
        )
        fields[dev + "positions_m"] = positions[ids]
        fields[dev + "orientation_rad"] = orientation[0, ids]
        fields[dev + "velocity_mps"] = velocity[0, 0]
        shape = [int(raw[antenna + key][()]) for key in ("num_rows", "num_cols")]
        spacing = raw[antenna + "spacing_lambda"][:]
        _require(
            shape == [arr.num_rows, arr.num_cols] == [1, 1]
            and raw[antenna + "num_ant"][()] == 1
            and np.array_equal(
                spacing, [arr.vertical_spacing_lambda, arr.horizontal_spacing_lambda]
            ),
            f"unexpected {role} array",
        )
        fields[dev + "array_shape"] = np.asarray(shape)
        fields[dev + "spacing_lambda"] = spacing
        for k in ("polarization", "pattern"):
            value = raw[antenna + k].asstr()[()]
            _require(value == getattr(arr, k), f"{role} {k} mismatch")
            fields[dev + k] = np.asarray(value)
    fields["links/link_id"] = (fields["links/tx_id"] << 32) | fields["links/rx_id"]
    return fields


def _channel(raw: h5py.File, packed: h5py.File, spec: TruthSpec) -> dict:
    direct = replay._check_links(raw, packed)
    rows = replay._replay(raw, packed, direct, spec.grid.spacing_hz)
    t = raw["channel/truth"]
    _require(all("unavailable" not in r for r in rows), "CIR required for path power")
    # Guard omitted tones independently. Relative cancellation is ill-conditioned on
    # almost-null bins, so use a peak error bound scaled to each link's strongest tone.
    for row, ref in zip(rows, direct, strict=True):
        _require(
            row["peak_absolute"] <= np.max(abs(ref)) * 1e-4,
            f"CIR and original CFR disagree on link {row['link']}",
        )
    _require(
        t["cfr"].attrs["index_order"] == "tx,rx,rx_ant,tx_ant,subcarrier"
        and t["cfr"].attrs["unit"] == t["cir_coefficients"].attrs["unit"] == "linear_complex"
        and t["cir_delays_s"].attrs["unit"] == "s",
        "wrong channel axis or units",
    )
    fields = {}
    for key, old in (
        ("geometric_exists", "has_geometric_signal"),
        ("path_count", "geometric_path_count"),
        ("los_exists", "los_exists"),
        ("nlos_exists", "nlos_exists"),
    ):
        _require(t[old].shape == (36, 1), f"wrong link axes: {old}")
        fields["quality/" + key] = t[old][:, 0]
    # Historical path_power_db is CFR power, not the incoherent sum. Recompute both.
    cfr = t["cfr"][:, 0][None]
    fields["channel/cfr"] = cfr
    fields["quality/finite"] = np.isfinite(cfr).all(axis=(2, 3, 4))
    fields["quality/nonzero"] = np.any(cfr != 0, axis=(2, 3, 4))
    mean = np.mean(abs(direct) ** 2, axis=1)
    with np.errstate(divide="ignore"):
        fields["quality/mean_cfr_power_db"] = 10 * np.log10(mean[None])
    _require(
        t["path_power_db"].attrs["unit"] == "dB"
        and t["path_power_db"].shape == (36, 1)
        and np.allclose(
            t["path_power_db"][:, 0], 10 * np.log10(np.maximum(mean, 1e-30)), rtol=0, atol=3e-5
        ),
        "historical power disagrees with direct CFR",
    )
    a = packed["cir/coefficients"]
    boundaries = packed["cir/offsets"][:]
    sums = [
        np.sum(abs(a[i:j].astype(np.complex128)) ** 2)
        for i, j in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    fields["quality/incoherent_path_power_db"] = 10 * np.log10(np.maximum(sums, 1e-30))
    if "cir" in spec.products:
        for k in ("coefficients", "delays_s", "valid"):
            fields["channel/cir/" + k] = t["cir_" + k][:, :, 0]
    return fields


def _project(
    raw: h5py.File,
    packed: h5py.File,
    cfg: dict,
    hashes: dict,
    include_cir: bool,
) -> TruthData:
    _contents(raw)
    _contents(packed)
    spec = _spec(cfg, raw, packed, include_cir)
    fields = _channel(raw, packed, spec)
    fields.update(_devices(raw, packed, spec))
    fields.update(
        {
            "links/scene_id": np.repeat(spec.input.scene_id, 36),
            "links/direction": np.asarray(spec.direction),
            "scene/coordinate_system": np.asarray(spec.input.coordinate_system),
            "scene/map_id": np.asarray(spec.input.map_id),
            "axes/frequencies_hz": raw["frequency/frequencies_hz"][:],
            "axes/time_s": np.asarray([0.0]),
            "axes/carrier_hz": raw["frequency/center_frequency_hz"][()],
            "axes/bandwidth_hz": raw["frequency/bandwidth_hz"][()],
            "axes/delay_reference": np.asarray("absolute"),
        }
    )
    labels = {}
    for role, n in (("tx", 36), ("rx", 1)):
        values = raw[f"topology/{role}_labels"].asstr()[:].tolist()
        _require(len(values) == len(set(values)) == n and all(values), f"invalid {role} labels")
        labels[role] = values
    recipe = {
        # Do not backfill new solver defaults into a historical source record.
        "spec": spec.model_dump(
            mode="json", exclude={"rt": set(type(spec.rt).model_fields) - set(cfg["rt"])}
        ),
        "inputs": hashes,
        "versions": json.loads(raw["meta/software_versions"].asstr()[()]),
        "source": {
            k: raw["meta/" + k].asstr()[()]
            for k in (
                "contract_name",
                "schema_version",
                "producer",
                "run_id",
                "created_at",
                "coordinate_system",
                "git_commit",
            )
        }
        | {
            "scene_id": spec.input.scene_id,
            "labels": labels,
            "legacy_link_ids": packed["link_id"][:].tolist(),
            "archive": cfg["output"]["root_dir"],
            "packed_source": str(packed.attrs["source"]),
        },
        "importer": {
            "version": IMPORT_VERSION,
            "sha256": checksum(Path(__file__)),
            "replay_sha256": checksum(Path(replay.__file__)),
            "axis_sha256": checksum(Path(frequency.__file__)),
        },
        "coefficient_reference": "baseband_including_carrier_phase",
        "gain_normalization": "none",
        "links": "tx_major_rx_minor",
        "time_model": "static",
    }
    return TruthData(fields, recipe, spec.products)


def import_4115_truth(
    config_path: Path,
    destination: Path,
    *,
    include_cir: bool = False,
) -> TruthRef:
    """Read a single original archive pair. Never add files under the source root."""
    config_path, destination = Path(config_path), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    config_hash = checksum(config_path)
    cfg = yaml.safe_load(config_path.read_text())
    root = Path(cfg["output"]["root_dir"])
    raw_path, packed_path = root / "raw/results.h5", root / "channel.h5"
    _require(not destination.resolve().is_relative_to(root.resolve()), "destination inside source")
    paths = {"raw_sha256": raw_path, "packed_sha256": packed_path, "config_sha256": config_path}
    hashes = {k: checksum(p) for k, p in paths.items()}
    _require(hashes["config_sha256"] == config_hash, "configuration changed during import")
    try:
        with h5py.File(raw_path, "r") as raw, h5py.File(packed_path, "r") as packed:
            recorded = Path(json.loads(packed.attrs["plan"])["config"])
            _require(recorded.name == config_path.name, "wrong recipe name")
            data = _project(raw, packed, cfg, hashes, include_cir)
    except KeyError as exc:
        raise ValueError(f"incomplete 4115sim archive: {exc}") from exc
    _require(
        all(checksum(p) == hashes[k] for k, p in paths.items()), "source changed during import"
    )
    return publish_truth(destination, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-cir", action="store_true")
    args = parser.parse_args()
    ref = import_4115_truth(args.config, args.output, include_cir=args.include_cir)
    print(
        json.dumps(
            {
                "truth_id": ref.truth_id,
                "manifest_sha256": ref.manifest_sha256,
                "truth_dir": str(ref.directory),
            }
        )
    )


if __name__ == "__main__":
    main()

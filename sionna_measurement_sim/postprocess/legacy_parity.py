"""Read-only parity check for small, complete 2.3.0 and V3 CPU propagation runs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sionna_measurement_sim.domain.channel_ops import sample_grid
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.legacy_view import _dataset, open_legacy_truth
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.postprocess.device_witness import DeviceLimits, _compare, _read

_LIMITS = DeviceLimits(relative_l2=2e-5)


def _same(field, actual, expected):
    if not np.array_equal(actual, expected):
        raise ValueError(f"missing or incompatible {field}")


def _value(h, field):
    ds = _dataset(h, field)
    if ds is None:
        raise ValueError(f"missing legacy field {field}")
    return ds.asstr()[()] if ds.dtype.kind in "SO" and not ds.ndim else ds[()]


def _check_rt_options(options, config, version):
    # Historical runs used the installed PathSolver defaults. Do not assume
    # missing fields agree for other releases or custom V3 sampling budgets.
    budget = {"samples_per_src", "max_num_paths_per_src"}
    inferred = []
    for name, value in options.items():
        if name == "engine":
            continue
        if name in budget and name not in config:
            if version != "2.0.1" or type(value) is not int or value != 1_000_000:
                raise ValueError(f"unverified legacy RT default: {name}")
            inferred.append(name)
        elif name not in config:
            raise ValueError(f"missing legacy RT setting: {name}")
        else:
            _same(name, config[name], value)
    return sorted(inferred)


def _check_recipe(h, recipe, truth):
    """Gate comparison on declared physics and the arrays actually exported."""
    request = recipe["spec"]
    config = json.loads(_value(h, "meta/config_snapshot"))
    _same("device", config["device"], "cpu")
    _same("RT engine", request["rt"]["engine"], "sionna_rt")
    needed = {"cfr_truth", "cir_truth", "derived", "path_full"}
    static = request["snapshots"] == 1 and request["sampling_hz"] == 0 and "motion" not in h
    if not static:
        needed.add("motion")
    _same(
        "legacy products",
        _value(h, "meta/output_products"),
        [k.encode() for k in config["output_products"]],
    )
    if not needed.issubset(config["output_products"]):
        raise ValueError("incomplete legacy output selection")
    _same("software_versions", json.loads(_value(h, "meta/software_versions")), recipe["versions"])
    _same("gain_normalization", recipe["gain_normalization"], "none")
    _same(
        "coefficient_reference", recipe["coefficient_reference"], "baseband_including_carrier_phase"
    )
    _same("time_model", recipe["time_model"], "frozen_geometry_doppler")
    _same("link order", recipe["links"], "tx_major_rx_minor")
    _same("delay reference", truth["axes/delay_reference"], b"absolute")
    for name in ("normalize_cfr", "normalize_delays"):
        if config.get(name) is not False or request["rt"].get(name) is not False:
            raise ValueError(f"unknown or unsupported {name}")
    inferred = _check_rt_options(request["rt"], config, recipe["versions"].get("sionna_rt"))
    for name in ("scene_file", "label_file", "scene_id", "map_id", "max_bs", "max_ue"):
        _same(name, config[name], request["input"][name])
    for name in ("scene_file", "label_file"):
        _same(name, _value(h, "input/" + name), config[name])
    _same("seed", config["seed"], request["seed"])
    _same("random_seed", _value(h, "meta/random_seed"), request["seed"])
    _same(
        "coordinate_system",
        _value(h, "meta/coordinate_system"),
        request["input"]["coordinate_system"],
    )
    _same(
        "coordinate_system",
        truth["scene/coordinate_system"],
        request["input"]["coordinate_system"].encode(),
    )
    _same("map_id", _value(h, "scene/map_id"), config["map_id"])
    _same("map_id", truth["scene/map_id"], config["map_id"].encode())
    _same("scene_id", _value(h, "scene/scene_id"), request["input"]["scene_id"])
    _same("scene", np.all(truth["links/scene_id"] == config["scene_id"].encode()), True)
    direction = request["direction"]
    _same("direction", config["link_config"]["phy_link_direction"], direction)
    _same("direction", _value(h, "link/phy_link_direction"), direction)
    _same("direction", truth["links/direction"], direction.encode())

    grid = request["grid"]
    _same("center_frequency_hz", config["center_frequency_hz"], grid["carrier_hz"])
    _same("num_subcarriers", config["num_subcarriers"], grid["count"])
    _same("bandwidth_hz", config["bandwidth_hz"], grid["count"] * grid["spacing_hz"])
    _same("num_time_steps", config["num_time_steps"], request["snapshots"])
    _same("sampling_frequency_hz", config["sampling_frequency_hz"], request["sampling_hz"])
    for old, new in (
        ("frequency/center_frequency_hz", "axes/carrier_hz"),
        ("frequency/bandwidth_hz", "axes/bandwidth_hz"),
        ("frequency/frequencies_hz", "axes/frequencies_hz"),
    ):
        _same(new, _value(h, old), truth[new])
    requested = grid.get("frequencies_hz")
    if requested is None:
        requested = sample_grid(
            grid["carrier_hz"], grid["count"], grid["spacing_hz"], grid["layout"]
        ).frequencies_hz
    _same("requested grid", truth["axes/frequencies_hz"], requested)
    _same(
        "legacy grid",
        truth["axes/frequencies_hz"],
        sample_grid(
            grid["carrier_hz"], grid["count"], grid["spacing_hz"], "legacy_symmetric"
        ).frequencies_hz,
    )
    if static:
        _same("single snapshot", truth["axes/time_s"], [0.0])
    else:
        _same("axes/time_s", _value(h, "motion/timestamp_s"), truth["axes/time_s"])
        _same("sampling_hz", _value(h, "motion/sampling_frequency_hz"), request["sampling_hz"])
        _same("motion count", _value(h, "motion/num_time_steps"), request["snapshots"])
        _same("mobility_mode", _value(h, "motion/mobility_mode"), "doppler_synthetic")
        _same("snapshot_id", _value(h, "motion/snapshot_id"), np.arange(request["snapshots"]))
    _same("synthetic_array", _value(h, "antenna/synthetic_array"), request["rt"]["synthetic_array"])
    roles = ("ue", "bs") if direction == "uplink" else ("bs", "ue")
    for side, role in zip(("tx", "rx"), roles, strict=True):
        _same(side + "_role", _value(h, "link/" + side + "_role"), role)
        array = request[role]
        prefix = f"antenna/{side}_"
        size = [array["num_rows"], array["num_cols"]]
        ports = size[0] * size[1]
        _same("array_type", _value(h, prefix + "array_type"), "planar" if ports > 1 else "single")
        _same("num_ant", _value(h, prefix + "num_ant"), ports)
        _same("array_shape", truth[f"devices/{side}_array_shape"], size)
        for key in ("num_rows", "num_cols", "polarization", "pattern", "orientation_mode"):
            _same(prefix + key, _value(h, prefix + key), array[key])
            _same(role + "_" + key, config[role + "_" + key], array[key])
        for key in ("polarization", "pattern"):
            _same(key, truth[f"devices/{side}_{key}"], array[key].encode())
        spacing = [array["vertical_spacing_lambda"], array["horizontal_spacing_lambda"]]
        _same("spacing", config[role + "_spacing_lambda"], spacing)
        _same("spacing", truth[f"devices/{side}_spacing_lambda"], spacing)
        _same("spacing", _value(h, prefix + "spacing_lambda"), np.float32(spacing))
        _same("orientation", config[role + "_orientation_rad"], array["orientation_rad"])
        velocity = request[role + "_velocity_mps"]
        _same("velocity", config[role + "_velocity_mps"], velocity)
        _same("velocity", truth[f"devices/{side}_velocity_mps"], velocity)

    return inferred


def _endpoints(h, truth):
    ids = []
    for side in ("tx", "rx"):
        values = _value(h, f"shard/global_{side}_indices")
        if values.ndim != 1 or values.dtype.kind not in "iu" or not len(values):
            raise ValueError("invalid global endpoint indices")
        ids.append(values)
    tx, rx = ids
    shape = len(tx), len(rx)
    _same("endpoint count", len(tx) * len(rx), len(truth["links/link_id"]))
    slots = np.indices(shape).reshape(2, -1)
    for side, indices, rows in zip(("tx", "rx"), ids, slots, strict=True):
        _same(f"{side}_id", indices[rows], truth[f"links/{side}_id"])
        positions = _value(h, f"topology/{side}_positions_m")
        _same("position axes", positions.shape, (len(indices), 3))
        _same("positions", positions[rows], truth[f"devices/{side}_positions_m"])
        for key in ("orientation_rad", "velocity_mps"):
            field = f"devices/{side}_{key}"
            legacy = _value(h, field)
            _same(field, legacy.shape, (len(truth["axes/time_s"]), len(indices), 3))
            # Legacy stores a float32 vector per snapshot and endpoint.
            values = np.float32(truth[field])
            _same(field, legacy[:, rows], np.broadcast_to(values, legacy[:, rows].shape))
    return shape


def _legacy(legacy, truth, recipe):
    view = open_legacy_truth(legacy)
    _same("legacy profile", view.profile, "full")
    cfr = view.read("channel/cfr")  # Also verifies snapshot 0 against the static copy.
    fields = {"channel/cfr": cfr}
    for key in ("coefficients", "valid", "delays_s"):
        name = "channel/cir/" + key
        fields[name] = view.read(name)
    with open_h5_read(legacy) as h:
        inferred = _check_recipe(h, recipe, truth)
        shape = _endpoints(h, truth)
        n = shape[0] * shape[1]
        for name in ("cfr", "cir_coefficients", "cir_delays_s", "cir_valid"):
            ds = _dataset(h, "channel/truth/" + name)
            _same(name + " endpoint axes", ds.shape[:2] if name == "cfr" else ds.shape[1:3], shape)
        for key in truth:
            if key.startswith(("paths/", "labels/")):
                old = key.replace("paths/", "paths/full/").replace("labels/", "derived/")
                data = _value(h, old)
                if key == "labels/path_selection_policy":
                    fields[key] = np.full(n, data.encode(), dtype=object)
                else:
                    _same(old, data.shape[:2], shape)
                    fields[key] = data.reshape(n, *data.shape[2:])
        for key in ("los_exists", "nlos_exists", "path_count"):
            old = "geometric_path_count" if key == "path_count" else key
            value = _value(h, "channel/truth/" + old)
            _same(key, value.shape, shape)
            fields["quality/" + key] = value.reshape(n)
    # Historical /channel/truth labels refer to first-snapshot CFR. Legacy
    # /derived uses incoherent ray power and geometric existence on this producer.
    fields["quality/geometric_exists"] = fields["labels/link_valid_mask"]
    fields["quality/incoherent_path_power_db"] = fields["labels/path_power_db"]
    axes = (2, 3, 4)
    fields["quality/finite"] = np.isfinite(cfr).all(axis=axes)
    fields["quality/nonzero"] = (cfr != 0).any(axis=axes)
    _same(
        "first-frame response mask",
        view.read("quality/legacy_nonzero"),
        fields["quality/nonzero"][0].reshape(shape),
    )
    power = np.mean(np.abs(cfr.astype(np.complex128)) ** 2, axis=axes)
    with np.errstate(divide="ignore"):
        fields["quality/mean_cfr_power_db"] = 10 * np.log10(power)
    expected = 10 * np.log10(np.maximum(power[0], 1e-30))
    old_power = view.read("quality/legacy_path_power_db")
    _same("legacy power axes", old_power.shape, shape)
    if not np.allclose(
        old_power,
        expected.reshape(shape),
        atol=_LIMITS.power_db,
        rtol=0,
    ):
        raise ValueError("unknown legacy CFR power convention")
    return fields, inferred


def legacy_parity(legacy: Path, truth_dir: Path) -> dict:
    """Compare complete small outputs without writing, invoking RT or trusting paths in H5."""
    legacy = Path(legacy)
    pin = checksum(legacy)
    truth, evidence = _read(truth_dir, "cpu")
    manifest = Path(truth_dir) / "manifest.json"
    recipe = json.loads(manifest.read_bytes())["recipe"]
    fields, inferred = _legacy(legacy, truth, recipe)
    report = _compare({k: truth[k] for k in fields}, fields, _LIMITS)
    failures = [key for key, metric in report["numeric"].items() if metric["exceeded"]]
    if (
        checksum(legacy) != pin
        or checksum(manifest) != evidence["manifest_sha256"]
        or checksum(Path(truth_dir) / "truth.h5") != evidence["file_sha256"]
    ):
        raise ValueError("inputs changed during parity check")
    return {
        "status": "failed" if failures or report["discrete"] else "passed",
        "legacy_sha256": pin,
        "legacy_assets_at_solve_verified": False,
        "legacy_rt_inferred_defaults": inferred,
        "reference": evidence,
        "link_ids": truth["links/link_id"].tolist(),
        "limits": asdict(_LIMITS),
        "numerical_failures": failures,
        **report,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("truth", type=Path)
    args = parser.parse_args(argv)
    try:
        result = legacy_parity(args.legacy, args.truth)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        print(json.dumps({"status": "invalid", "reason": str(exc)}))
        return 2
    print(json.dumps(result, allow_nan=False))
    return int(result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())

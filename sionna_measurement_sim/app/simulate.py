"""A. Solve propagation and publish truth. No receiver or protocol imports."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np

from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.domain.antenna import AntennaSpec
from sionna_measurement_sim.domain.channel_ops import sample_grid
from sionna_measurement_sim.domain.derived import build_derived_labels
from sionna_measurement_sim.domain.frequency import FrequencyGrid
from sionna_measurement_sim.domain.stages import TruthData, TruthRef
from sionna_measurement_sim.domain.topology import (
    resolve_link_roles,
    resolve_role_pair,
    resolve_role_topology,
    resolved_global_indices,
)
from sionna_measurement_sim.io.label_parser import load_role_topology_from_label
from sionna_measurement_sim.io.manifest import scene_input_digests
from sionna_measurement_sim.io.stage_store import publish_truth


def _inputs(spec: TruthSpec) -> dict[str, str]:
    """Fingerprint referenced geometry as well as XML and endpoint selection."""
    return scene_input_digests(Path(spec.input.scene_file), Path(spec.input.label_file))


def _array(tx, rx, synthetic: bool) -> AntennaSpec:
    kwargs = {}
    for role, array in (("tx", tx), ("rx", rx)):
        for name in (
            "num_rows",
            "num_cols",
            "pattern",
            "polarization",
            "orientation_rad",
            "orientation_mode",
        ):
            kwargs[f"{role}_{name}"] = getattr(array, name)
        kwargs[f"{role}_spacing_lambda"] = (
            array.vertical_spacing_lambda,
            array.horizontal_spacing_lambda,
        )
        kwargs[f"{role}_array_type"] = (
            "single" if array.num_rows * array.num_cols == 1 else "planar"
        )
    return AntennaSpec(**kwargs, synthetic_array=synthetic)


def _simulate(spec: TruthSpec, output: Path, backend: str) -> TruthRef:
    from sionna_measurement_sim.adapters.sionna_rt.rt_solver import (
        SionnaRTConfig,
        run_sionna_rt_truth,
    )

    sources = _inputs(spec)
    role = load_role_topology_from_label(
        spec.input.label_file,
        max_bs=spec.input.max_bs,
        max_ue=spec.input.max_ue,
        ue_indices=spec.ue_indices,
    )
    mapping = resolve_link_roles(spec.direction)
    topology = resolve_role_topology(role, mapping)
    tx, rx = resolve_role_pair(bs_value=spec.bs, ue_value=spec.ue, mapping=mapping)
    vt, vr = resolve_role_pair(
        bs_value=spec.bs_velocity_mps, ue_value=spec.ue_velocity_mps, mapping=mapping
    )
    antenna = _array(tx, rx, spec.rt.synthetic_array)
    grid = spec.grid
    frequency = (
        sample_grid(grid.carrier_hz, grid.count, grid.spacing_hz, grid.layout)
        if grid.frequencies_hz is None
        else FrequencyGrid(
            grid.carrier_hz, grid.count * grid.spacing_hz, np.asarray(grid.frequencies_hz)
        )
    )
    config = SionnaRTConfig(
        scene_file=Path(spec.input.scene_file),
        seed=spec.seed,
        **spec.rt.model_dump(exclude={"engine"}),
        num_time_steps=spec.snapshots,
        sampling_frequency_hz=spec.sampling_hz,
        tx_velocity=vt,
        rx_velocity=vr,
        compute_cfr="cfr" in spec.products,
        compute_cir="cir" in spec.products,
        compute_path_samples=False,
        extract_path_table=bool({"paths", "labels"}.intersection(spec.products)),
    )
    result = run_sionna_rt_truth(topology, antenna, frequency, config)
    if sources != _inputs(spec):
        raise ValueError("input assets changed during propagation")
    txids, rxids = resolved_global_indices(role, mapping)
    txi, rxi = np.indices((topology.num_tx, topology.num_rx)).reshape(2, -1)
    src, dst = np.asarray(txids, np.int64)[txi], np.asarray(rxids, np.int64)[rxi]
    if np.any(src >= 2**31) or np.any(dst >= 2**32):
        raise ValueError("endpoint IDs exceed link key range")
    n, nt = len(src), spec.snapshots
    summary = result.link_summary
    values = {
        "links/link_id": (src << 32) | dst,
        "links/tx_id": src,
        "links/rx_id": dst,
        "links/scene_id": np.repeat(spec.input.scene_id, n),
        "links/direction": np.asarray(spec.direction),
        "scene/coordinate_system": np.asarray(spec.input.coordinate_system),
        "scene/map_id": np.asarray(spec.input.map_id),
        "devices/tx_positions_m": topology.tx_positions_m[txi],
        "devices/rx_positions_m": topology.rx_positions_m[rxi],
        "devices/tx_orientation_rad": result.tx_orientation_rad.reshape(topology.num_tx, 3)[txi],
        "devices/rx_orientation_rad": result.rx_orientation_rad.reshape(topology.num_rx, 3)[rxi],
        "axes/frequencies_hz": frequency.frequencies_hz,
        "axes/time_s": np.arange(nt) / (spec.sampling_hz or 1),
        "axes/carrier_hz": np.asarray(grid.carrier_hz),
        "axes/bandwidth_hz": np.asarray(frequency.bandwidth_hz),
        "axes/delay_reference": np.asarray("absolute"),
        "quality/geometric_exists": summary.has_geometric_signal.reshape(n),
        "quality/los_exists": summary.los_exists.reshape(n),
        "quality/nlos_exists": summary.nlos_exists.reshape(n),
        "quality/path_count": summary.geometric_path_count.reshape(n),
        "quality/incoherent_path_power_db": summary.path_power_db.reshape(n),
    }
    for role_key, array, velocity in (("tx", tx, vt), ("rx", rx, vr)):
        values.update(
            {
                f"devices/{role_key}_array_shape": np.array([array.num_rows, array.num_cols]),
                f"devices/{role_key}_spacing_lambda": np.array(
                    [array.vertical_spacing_lambda, array.horizontal_spacing_lambda]
                ),
                f"devices/{role_key}_polarization": np.asarray(array.polarization),
                f"devices/{role_key}_pattern": np.asarray(array.pattern),
                f"devices/{role_key}_velocity_mps": np.asarray(velocity),
            }
        )
    if result.truth is not None:
        cfr = result.truth.cfr_snapshots if nt > 1 else result.truth.cfr[None]
        cfr = cfr.reshape((nt, n, *cfr.shape[3:]))
        values["channel/cfr"] = cfr
        values["quality/finite"] = np.isfinite(cfr).all(axis=(2, 3, 4))
        values["quality/nonzero"] = (cfr != 0).any(axis=(2, 3, 4))
        power = np.mean(abs(cfr.astype(np.complex128)) ** 2, axis=(2, 3, 4))
        with np.errstate(divide="ignore"):
            values["quality/mean_cfr_power_db"] = 10 * np.log10(power)
    if result.cir_truth is not None:
        for name in ("coefficients", "delays_s", "valid"):
            data = getattr(result.cir_truth, name)
            values["channel/cir/" + name] = data.reshape((nt, n, *data.shape[3:]))
    for product in ("labels", "paths"):
        if product in spec.products:
            obj = (
                result.path_table
                if product == "paths"
                else build_derived_labels(topology, summary, result.path_table, result.cir_truth)
            )
            for field in fields(obj):
                data = np.asarray(getattr(obj, field.name))
                values[product + "/" + field.name] = (
                    np.repeat(data, n) if not data.ndim else data.reshape((n, *data.shape[2:]))
                )
    recipe = {
        "solver_backend": backend,
        "spec": spec.model_dump(mode="json"),
        "inputs": sources,
        "versions": result.runtime_versions,
        "coefficient_reference": "baseband_including_carrier_phase",
        "gain_normalization": "none",
        "links": "tx_major_rx_minor",
        "time_model": "frozen_geometry_doppler",
    }
    return publish_truth(output, TruthData(values, recipe, spec.products))


def simulate(
    spec: TruthSpec, output: Path, *, device: str = "cpu", gpu_ids: tuple[int, ...] = ()
) -> TruthRef:
    from sionna_measurement_sim.runtime.devices import resolve_device_plan, run_on_device

    if Path(output).exists():
        raise FileExistsError(output)
    plan = resolve_device_plan(device, gpu_ids=gpu_ids)
    return run_on_device(plan, _simulate, spec, Path(output), "cuda" if plan.devices else "cpu")

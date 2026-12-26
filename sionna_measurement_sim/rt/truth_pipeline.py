"""Phases 2-6 RT truth pipeline."""

from __future__ import annotations

import gc
import json
import re
import stat
import time
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from sionna_measurement_sim.adapters.sionna_rt.rt_solver import (
    SionnaRTConfig,
    run_sionna_rt_truth,
)
from sionna_measurement_sim.config.schema import relative_output_path, validate_output_pattern
from sionna_measurement_sim.domain.antenna import AntennaSpec
from sionna_measurement_sim.domain.array import ArraySpectrumConfig
from sionna_measurement_sim.domain.derived import build_derived_labels
from sionna_measurement_sim.domain.frequency import FrequencyGrid
from sionna_measurement_sim.domain.link import LinkConfig
from sionna_measurement_sim.domain.motion import MotionSpec
from sionna_measurement_sim.domain.observation import (
    CalibrationResult,
    DiagnosticsReport,
)
from sionna_measurement_sim.domain.output_plan import RTOutputPlan, build_rt_output_plan
from sionna_measurement_sim.domain.path import build_nlos_path_truth
from sionna_measurement_sim.domain.results import (
    DeviceState,
    InputSpec,
    IQLinkLibraryResult,
    MeasurementSimulationResult,
    Metadata,
    RTCompactLinkLabels,
    RTLabelsOnlyResult,
    RuntimeInfo,
    SceneSpec,
    ShardMetadata,
    ShardSpec,
)
from sionna_measurement_sim.domain.topology import (
    LinkRoleMapping,
    RoleTopology,
    Topology,
    resolve_link_roles,
    resolve_role_pair,
    resolve_role_topology,
    resolved_global_indices,
)
from sionna_measurement_sim.io.hdf5_bundle_writer import (
    BundleAppendSummary,
    BundleResult,
    HDF5ResultBundleWriter,
)
from sionna_measurement_sim.io.hdf5_writer import (
    write_iq_link_library_result,
    write_measurement_result,
    write_rt_labels_result,
)
from sionna_measurement_sim.io.label_parser import (
    STANDARD_LABEL_SCHEMA_VERSION,
    count_topology_points,
    load_role_topology_from_label,
)
from sionna_measurement_sim.io.manifest import write_manifest
from sionna_measurement_sim.io.schema_validator import validate_hdf5_contract
from sionna_measurement_sim.perf import PerfTracer
from sionna_measurement_sim.phy.impairments import ImpairmentConfig
from sionna_measurement_sim.phy.iq_observation import build_iq_observation
from sionna_measurement_sim.phy.modules import PHYContext, get_phy_module
from sionna_measurement_sim.preflight.system import collect_basic_environment
from sionna_measurement_sim.ranging.config import RangingConfig
from sionna_measurement_sim.ranging.runner import run_ranging_observation
from sionna_measurement_sim.runtime.devices import (
    DevicePlan,
    DevicePool,
    GPUAdmission,
    current_device_report,
    require_worker_device,
    resolve_device_plan,
    run_on_device,
)
from sionna_measurement_sim.runtime.devices import (
    query_gpu_free_memory_ratios as _query_gpu_free_memory_ratios,
)
from sionna_measurement_sim.visualization.config import VisualizationRunConfig
from sionna_measurement_sim.visualization.radio_map import (
    RadioMapRenderConfig,
    generate_radio_map_heatmaps,
)
from sionna_measurement_sim.visualization.report import generate_visualization_report


@dataclass(frozen=True)
class RTTruthRunConfig:
    """User-facing config for a minimal RT truth run."""

    label_file: Path
    scene_file: Path
    output_dir: Path
    scene_id: str = ""
    map_id: str = ""
    center_frequency_hz: float = 3.5e9
    bandwidth_hz: float = 20e6
    num_subcarriers: int = 8
    seed: int = 1
    device: str = "cpu"
    max_bs: int = 1
    max_ue: int = 1
    max_depth: int = 1
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = False
    refraction: bool = False
    diffraction: bool = False
    synthetic_array: bool = False
    normalize_cfr: bool = False
    normalize_delays: bool = False
    observation_snr_db: float | None = None
    observation_seed: int = 11
    impairment_config: ImpairmentConfig | None = None
    num_time_steps: int = 1
    sampling_frequency_hz: float = 0.0
    bs_velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ue_velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Role-view antenna config
    bs_num_rows: int = 1
    bs_num_cols: int = 1
    ue_num_rows: int = 1
    ue_num_cols: int = 1
    bs_polarization: str = "V"
    ue_polarization: str = "V"
    bs_orientation_mode: str = "fixed"
    bs_orientation_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ue_orientation_mode: str = "fixed"
    ue_orientation_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bs_spacing_lambda: tuple[float, float] = (0.5, 0.5)
    ue_spacing_lambda: tuple[float, float] = (0.5, 0.5)
    bs_pattern: str = "iso"
    ue_pattern: str = "iso"
    merge_shapes: bool = False
    hdf5_filename: str = "results.h5"
    hdf5_compression: str = "gzip"
    hdf5_gzip_level: int = 4
    output_profile: str = "full"
    output_products: tuple[str, ...] | None = None
    output_plan: RTOutputPlan | None = None
    save_full_paths: bool = False
    calibration_enabled: bool = True
    link_config: LinkConfig = LinkConfig()
    spectrum_config: ArraySpectrumConfig = field(default_factory=ArraySpectrumConfig)
    debug_config: Any | None = None
    output_sharding_config: Any | None = None
    shard_spec: ShardSpec | None = None
    phy_standard: str = "custom_ofdm"  # "custom_ofdm" | "nr_pusch" | "nr_srs"
    # NR-family fields (used by nr_pusch and nr_srs where applicable)
    subcarrier_spacing_khz: int = 30
    num_prb: int = 16
    num_layers: int = 1
    num_antenna_ports: int = 4
    mcs_index: int = 14
    mcs_table: int = 1
    perfect_csi: bool = False
    ebno_db: float | None = None
    pusch_dmrs_config_type: int = 1
    pusch_dmrs_length: int = 1
    pusch_dmrs_additional_position: int = 1
    pusch_num_cdm_groups_without_data: int = 2
    tx_power_dbm: float = 0.0
    num_ofdm_symbols: int = 14
    cp_length: int = 0
    # MIMO / receiver configuration
    mimo_mode: str = "su_mimo"
    channel_backend: str = "apply_ofdm"
    mimo_detector: str = "lmmse"
    channel_estimator: str = "pusch_ls"
    receiver_failure_policy: str = "fail_fast"
    su_mimo_link_batch_size: int = 1
    power_config: Any | None = None
    iq_config: Any | None = None
    srs_config: Any | None = None
    noncooperative_config: Any | None = None
    ranging_config: RangingConfig = field(default_factory=RangingConfig)
    visualization_config: VisualizationRunConfig = field(default_factory=VisualizationRunConfig)
    require_gpu: bool = False
    torch_deterministic: bool = False


@dataclass(frozen=True)
class PreparedShardOutput:
    """Computed shard result before HDF5 materialization."""

    result: BundleResult
    output_plan: RTOutputPlan
    scene_id: str
    phase: int
    elapsed_seconds: float
    raw_cfr_shape: tuple[int, ...] | None
    internal_cfr_shape: tuple[int, ...] | None
    path_count: int
    observation_snr_db: float | None
    software_versions: dict[str, object]
    shard_metadata: ShardMetadata | None
    diagnostics: DiagnosticsReport | None = None
    ranging: Any | None = None
    batching_stats: dict[str, object] = field(default_factory=dict)
    device_report: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PendingShardWrite:
    """A shard whose GPU compute is done and whose HDF5 materialization is pending."""

    shard_id: str
    config: RTTruthRunConfig
    prepared: PreparedShardOutput
    attempt: dict[str, object]


def run_rt_truth_pipeline(config: RTTruthRunConfig) -> Path:
    """Run RT truth pipeline, optionally as UE HDF5 shards."""

    config = _normalize_output_profile_config(config)
    if config.ranging_config.enabled and config.observation_snr_db is None:
        msg = "ranging.enabled=true requires PHY observation with /observation/cfr_est"
        raise ValueError(msg)
    if _should_run_sharded(config):
        return run_sharded_rt_truth_pipeline(config)
    return _run_single_on_device(config)


def _device_plan(config: RTTruthRunConfig) -> DevicePlan:
    sharding = config.output_sharding_config
    return resolve_device_plan(
        config.device,
        gpu_ids=getattr(sharding, "gpu_ids", ()) if getattr(sharding, "enabled", False) else (),
        require_gpu=config.require_gpu,
        torch_deterministic=config.torch_deterministic,
        min_gpus=getattr(getattr(sharding, "gpu_scheduler", None), "min_gpus", 1),
    )


def _run_single_on_device(config: RTTruthRunConfig) -> Path:
    _check_output_target(
        config.output_dir, relative_output_path(config.hdf5_filename, "output.hdf5_filename")
    )
    plan = _device_plan(config)
    return run_on_device(
        plan, _run_rt_truth_pipeline_single,
        replace(config, device="cuda:0" if plan.devices else "cpu"),
    )


def _worker_config(config: RTTruthRunConfig, gpu_id: int | None) -> RTTruthRunConfig:
    return replace(config, device=require_worker_device(config.device, gpu_id))


def _rt_device_report(config: RTTruthRunConfig) -> dict[str, object]:
    import mitsuba as mi

    report = current_device_report()
    require_worker_device(config.device, report["physical_gpu_id"])
    target = "llvm" if config.device == "cpu" else "cuda"
    if mi.variant() is None:
        mi.set_variant(f"{target}_ad_mono_polarized")
    backend = mi.variant()
    if not backend.startswith(target + "_"):
        raise RuntimeError(f"RT backend {backend} conflicts with {config.device}")
    return {**report, "rt_backend": backend}


def _rt_output_plan(config: RTTruthRunConfig) -> RTOutputPlan:
    plan = config.output_plan or build_rt_output_plan(
        config.output_profile,
        products=config.output_products,
        array_sources=config.spectrum_config.sources,
    )
    # The legacy PUSCH implementation resamples CIR on its PHY grid. The
    # intermediate need not be persisted when the caller only wants observations.
    if config.phy_standard == "nr_pusch" and plan.requires_phy_observation and not plan.compute_cir:
        return replace(plan, compute_cir=True)
    return plan


def _normalize_output_profile_config(config: RTTruthRunConfig) -> RTTruthRunConfig:
    plan = _rt_output_plan(config)
    updates: dict[str, object] = {
        "output_profile": plan.profile,
        "output_plan": plan,
    }
    if plan.profile == "rt_labels_only":
        updates.update(
            {
                "observation_snr_db": None,
                "calibration_enabled": False,
                "spectrum_config": replace(config.spectrum_config, enabled=False),
                "ranging_config": replace(config.ranging_config, enabled=False),
                "iq_config": None,
                "noncooperative_config": None,
                "visualization_config": replace(config.visualization_config, enabled=False),
                "save_full_paths": False,
            }
        )
    if plan.is_product_aware_full:
        if not plan.requires_phy_observation:
            updates.update(
                {
                    "observation_snr_db": None,
                    "iq_config": None,
                    "noncooperative_config": None,
                }
            )
        elif config.observation_snr_db is None:
            msg = "Selected output.products require PHY observation; enable phy.enabled"
            raise ValueError(msg)
        if plan.write_iq:
            if config.phy_standard == "custom_ofdm":
                msg = (
                    "output.products includes 'iq', which requires a PHY module that "
                    "exports waveform grids; use phy.standard='nr_srs' or 'nr_pusch'"
                )
                raise ValueError(msg)
            updates["iq_config"] = _link_iq_product_config(
                config.iq_config,
                cp_length=config.cp_length,
            )
        if not plan.write_array_outputs:
            updates["spectrum_config"] = replace(config.spectrum_config, enabled=False)
        else:
            updates["spectrum_config"] = replace(config.spectrum_config, enabled=True)
        if not plan.write_ranging:
            updates["ranging_config"] = replace(config.ranging_config, enabled=False)
        else:
            updates["ranging_config"] = replace(config.ranging_config, enabled=True)
        if not plan.write_iq:
            updates["iq_config"] = None
            updates["noncooperative_config"] = None
        if plan.write_multiuser:
            if config.phy_standard != "nr_srs":
                msg = (
                    "output.products includes 'multiuser', which currently requires "
                    "phy.standard='nr_srs'"
                )
                raise ValueError(msg)
            updates["srs_config"] = _srs_multiuser_product_config(config.srs_config)
        if not plan.write_calibration:
            updates["calibration_enabled"] = False
        if plan.write_visualization:
            updates["visualization_config"] = replace(
                config.visualization_config,
                enabled=True,
            )
        else:
            updates["visualization_config"] = replace(
                config.visualization_config,
                enabled=False,
            )
        if plan.write_path_full:
            updates["save_full_paths"] = True
        else:
            updates["save_full_paths"] = False
    if plan.profile == "iq_link_library":
        if config.phy_standard != "nr_srs":
            msg = "output.profile='iq_link_library' currently requires phy.standard='nr_srs'"
            raise ValueError(msg)
        updates.update(
            {
                "calibration_enabled": False,
                "spectrum_config": replace(config.spectrum_config, enabled=False),
                "ranging_config": replace(config.ranging_config, enabled=False),
                "iq_config": _clean_iq_link_library_config(
                    config.iq_config,
                    cp_length=config.cp_length,
                ),
                "noncooperative_config": None,
                "visualization_config": replace(config.visualization_config, enabled=False),
                "save_full_paths": False,
            }
        )
    return replace(config, **updates)


def _config_values(config: Any | None) -> dict[str, Any]:
    if config is None:
        return {}
    if hasattr(config, "model_dump"):
        return dict(config.model_dump())
    if hasattr(config, "__dict__"):
        return {
            name: value
            for name, value in vars(config).items()
            if not name.startswith("_")
        }
    return {
        name: getattr(config, name)
        for name in dir(config)
        if not name.startswith("_") and not callable(getattr(config, name))
    }


def _copy_config_with_updates(
    config: Any | None,
    updates: dict[str, Any],
    *,
    drop_fields: tuple[str, ...] = (),
) -> Any:
    if config is None:
        return SimpleNamespace(**updates)
    if hasattr(config, "model_copy"):
        return config.model_copy(update=updates)
    values = _config_values(config)
    for field_name in drop_fields:
        values.pop(field_name, None)
    values.update(updates)
    return SimpleNamespace(**values)


def _link_iq_product_config(iq_config: Any | None, *, cp_length: int) -> Any:
    clean_output = getattr(iq_config, "clean_output", None)
    save_frequency_observed = bool(
        getattr(iq_config, "save_frequency_observed", False)
    )
    save_time_observed = bool(getattr(iq_config, "save_time_observed", False))
    if clean_output is None and not (save_frequency_observed or save_time_observed):
        clean_output = "time"
    if clean_output is not None and clean_output not in ("time", "frequency", "both"):
        raise ValueError("phy.iq.clean_output must be time/frequency/both")
    resolved_cp_length = getattr(iq_config, "cp_length", None)
    if resolved_cp_length is None:
        resolved_cp_length = cp_length
    return _copy_config_with_updates(
        iq_config,
        {
            "enabled": True,
            "clean_output": clean_output,
            "save_frequency_observed": save_frequency_observed,
            "save_time_observed": save_time_observed,
            "cp_length": resolved_cp_length,
        },
        drop_fields=("save_frequency_clean", "save_time_clean"),
    )


def _clean_iq_link_library_config(iq_config: Any | None, *, cp_length: int) -> Any:
    clean_output = getattr(iq_config, "clean_output", None)
    if clean_output is None:
        clean_output = "time"
    if clean_output not in ("time", "frequency", "both"):
        raise ValueError("phy.iq.clean_output must be time/frequency/both")
    resolved_cp_length = getattr(iq_config, "cp_length", None)
    if resolved_cp_length is None:
        resolved_cp_length = cp_length
    updates = {
        "enabled": True,
        "clean_output": clean_output,
        "save_frequency_observed": False,
        "save_time_observed": False,
        "cp_length": resolved_cp_length,
    }
    return _copy_config_with_updates(
        iq_config,
        updates,
        drop_fields=("save_frequency_clean", "save_time_clean"),
    )


def _srs_multiuser_product_config(srs_config: Any | None) -> Any:
    multi_cfg = getattr(srs_config, "multiuser", None)
    multi_values = {
        "active_ue_count": int(getattr(multi_cfg, "active_ue_count", 2)),
        "resource_strategy": str(getattr(multi_cfg, "resource_strategy", "comb_offset")),
        "frame_policy": str(getattr(multi_cfg, "frame_policy", "sequential")),
        "enabled": True,
    }
    multi_cfg = _copy_config_with_updates(multi_cfg, multi_values)
    updates: dict[str, Any] = {"multiuser": multi_cfg}
    defaults = {
        "slot_length_symbols": 14,
        "start_symbol": 12,
        "num_srs_symbols": 2,
        "comb_size": 2,
        "comb_offset": 0,
        "bwp_start_prb": 0,
        "bwp_num_prb": None,
        "trigger_mode": "aperiodic",
        "periodicity_slots": 1,
        "slot_offset": 0,
        "slot_number": 0,
        "sequence_type": "zc_like",
        "sequence_id": 0,
        "group_hopping": "disabled",
        "sequence_hopping": "disabled",
        "cyclic_shift_multiplexing": "cyclic_shift",
        "cyclic_shift_indices": None,
    }
    values = _config_values(srs_config)
    for name, value in defaults.items():
        if name not in values:
            updates[name] = value
    return _copy_config_with_updates(srs_config, updates)


def run_sharded_rt_truth_pipeline(config: RTTruthRunConfig) -> Path:
    """Run a UE-sharded `run-full` and write an aggregate manifest."""

    sharding = config.output_sharding_config
    if sharding is None or not getattr(sharding, "enabled", False):
        return _run_single_on_device(config)
    if bool(getattr(getattr(sharding, "bundle", None), "enabled", False)):
        return run_bundled_sharded_rt_truth_pipeline(config)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = _shard_manifest_dir(config)
    results_dir = _shard_results_dir(config)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    shard_specs = _build_shard_specs(config)
    shard_count = len(shard_specs)

    parallel_workers = min(
        max(int(getattr(sharding, "parallel_workers", 1)), 1),
        shard_count,
    )
    plan = _device_plan(config)
    if plan.devices:
        parallel_workers = min(parallel_workers, len(plan.devices))
    gpu_ids = list(plan.gpu_ids[:parallel_workers])
    shard_results: list[dict[str, object]] = []
    shard_attempts: list[dict[str, object]] = []
    pending_writes: list[PendingShardWrite] = []
    active_writes: dict[object, PendingShardWrite] = {}
    scheduler_runtime = plan.summary()
    max_pending_writes = _max_pending_shard_writes(config)

    if _dynamic_gpu_scheduler_enabled(config, sharding):
        outcome = _run_shard_specs_with_dynamic_gpu_scheduler(
            config,
            shard_specs,
            parallel_workers=parallel_workers,
            plan=plan,
        )
        shard_results.extend(outcome["results"])
        shard_attempts.extend(outcome["attempts"])
        scheduler_runtime = dict(outcome.get("scheduler", {}))
    else:
        local = parallel_workers <= 1 and plan.local_cpu
        with (
            nullcontext() if local else _new_shard_process_pool(
                parallel_workers, config, plan
            ) as executor,
            ThreadPoolExecutor(max_workers=max_pending_writes) as writer_executor,
        ):
            for outcome in _fixed_shard_outcomes(
                config, shard_specs, executor, parallel_workers, gpu_ids
            ):
                _merge_shard_outcome(outcome, shard_results, shard_attempts, pending_writes)
                del outcome
                # Wait for writer capacity before accepting another computed
                # shard. A fallback result can contain several child writes.
                while True:
                    _submit_pending_shard_writes(
                        pending_writes,
                        active_writes,
                        writer_executor,
                        max_active_writes=max_pending_writes,
                    )
                    _collect_completed_shard_write_futures(
                        active_writes, shard_results, shard_attempts
                    )
                    if len(active_writes) < max_pending_writes:
                        if pending_writes:
                            continue
                        break
                    done, _ = wait(active_writes, return_when=FIRST_COMPLETED)
                    _collect_completed_shard_write_futures(
                        active_writes, shard_results, shard_attempts, done
                    )
            _drain_shard_writes(
                pending_writes,
                active_writes,
                writer_executor,
                shard_results,
                shard_attempts,
                max_active_writes=max_pending_writes,
                poll_interval_s=1.0,
            )

    return finalize_sharded_rt_truth_run(
        config,
        shard_specs,
        shard_results,
        shard_attempts,
        start_time=start,
        scheduler_runtime=scheduler_runtime,
    )


def _fixed_shard_outcomes(config, shard_specs, executor, parallel_workers, gpu_ids):
    """Bound retained compute results to one per worker, preserving GPU assignment."""
    if executor is None:
        for spec in shard_specs:
            yield _run_shard_spec_with_fallback(config, spec, None)
        return

    active = {}

    def submit(index):
        if index < len(shard_specs):
            gpu_id = gpu_ids[index % len(gpu_ids)] if gpu_ids else None
            future = executor.submit(
                _run_shard_spec_with_fallback, config, shard_specs[index], gpu_id
            )
            active[future] = index

    for index in range(parallel_workers):
        submit(index)
    while active:
        future = next(as_completed(active))
        index = active.pop(future)
        yield future.result()
        del future
        submit(index + parallel_workers)


def run_bundled_sharded_rt_truth_pipeline(config: RTTruthRunConfig) -> Path:
    """Run UE shards and append computed fragments into per-worker bundle HDF5 files."""

    sharding = config.output_sharding_config
    bundle_cfg = getattr(sharding, "bundle", None)
    if sharding is None or bundle_cfg is None:
        return _run_single_on_device(config)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = _shard_manifest_dir(config)
    bundles_dir = _bundle_dir(config)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    shard_specs = _build_shard_specs(config)
    shard_count = len(shard_specs)
    parallel_workers = min(
        max(int(getattr(sharding, "parallel_workers", 1)), 1),
        shard_count,
    )
    plan = _device_plan(config)
    if plan.devices:
        parallel_workers = min(parallel_workers, len(plan.devices))
    gpu_ids = list(plan.gpu_ids[:parallel_workers])
    worker_specs = _assign_specs_to_bundle_workers(shard_specs, parallel_workers)
    # Integer fields can be individually lossless but ambiguous in combination.
    # Check the actual worker layout before any writer opens an HDF5 in "w" mode.
    max_planned = int(getattr(bundle_cfg, "max_planned_shards_per_bundle", 10))
    paths = set()
    for worker_index, specs in enumerate(worker_specs):
        for bundle_index, chunk in enumerate(
            _chunk_specs_for_bundles(specs, max_planned)
        ):
            path = _bundle_file_path(
                config, worker_index=worker_index, bundle_index=bundle_index, specs=chunk
            )
            if path in paths:
                raise ValueError(f"Duplicate bundle output path: {path}")
            paths.add(path)
    worker_results: list[dict[str, object]] = []

    if parallel_workers <= 1 and plan.local_cpu:
        gpu_id = gpu_ids[0] if gpu_ids else None
        worker_results.append(_run_bundle_worker(config, 0, worker_specs[0], gpu_id))
    else:
        with _new_shard_process_pool(parallel_workers, config, plan) as executor:
            futures = {}
            for worker_index, specs in enumerate(worker_specs):
                if not specs:
                    continue
                gpu_id = gpu_ids[worker_index % len(gpu_ids)] if gpu_ids else None
                future = executor.submit(
                    _run_bundle_worker,
                    config,
                    worker_index,
                    specs,
                    gpu_id,
                )
                futures[future] = worker_index
            for future in as_completed(futures):
                worker_results.append(future.result())

    shard_results: list[dict[str, object]] = []
    shard_attempts: list[dict[str, object]] = []
    bundles: list[dict[str, object]] = []
    perf_summaries: list[dict[str, object]] = []
    for item in worker_results:
        shard_results.extend(list(item.get("results", [])))
        shard_attempts.extend(list(item.get("attempts", [])))
        bundles.extend(list(item.get("bundles", [])))
        summary = item.get("perf_summary")
        if isinstance(summary, dict) and summary:
            perf_summaries.append(summary)

    shard_results.sort(
        key=lambda item: (
            min([int(i) for i in item.get("global_ue_indices", [])] or [0]),
            str(item.get("shard_id", "")),
        )
    )
    shard_attempts.sort(key=lambda item: str(item.get("shard_id", "")))
    bundles.sort(key=lambda item: str(item.get("bundle_h5", "")))
    from sionna_measurement_sim.io.manifest import validate_shard_coverage

    available_bs, _ = count_topology_points(config.label_file)
    validate_shard_coverage(
        shard_specs, shard_results, bs_count=min(config.max_bs, available_bs),
        tx_role=config.link_config.tx_role, bundles=bundles,
    )
    elapsed_seconds = time.perf_counter() - start
    config_snapshot_path = write_manifest(
        manifest_dir / "config_snapshot.json",
        _config_snapshot(config),
    )
    attempts_path = _write_shard_attempts(manifest_dir, shard_attempts)
    aggregate_manifest = {
        "phase": "bundled_sharded_run_full",
        "results_h5": "",
        "results": shard_results,
        "bundles": bundles,
        "bundles_dir": bundles_dir.as_posix(),
        "manifest_dir": manifest_dir.as_posix(),
        "config_snapshot_path": config_snapshot_path.as_posix(),
        "shard_attempts_path": attempts_path.as_posix() if attempts_path else "",
        "label_file": config.label_file.as_posix(),
        "scene_file": config.scene_file.as_posix(),
        "scene_id": config.scene_id or config.scene_file.stem,
        "map_id": config.map_id,
        "elapsed_seconds": elapsed_seconds,
        "sharding": {
            "enabled": True,
            "axis": _normalize_shard_axis(getattr(sharding, "axis", "ue")),
            "requested_axis": str(getattr(sharding, "axis", "ue")),
            "shard_size": int(getattr(sharding, "shard_size", config.max_ue)),
            "planned_shard_count": shard_count,
            "result_file_count": len(bundles),
            "parallel_workers": parallel_workers,
            "recycle_workers": bool(getattr(sharding, "recycle_workers", False)),
            "gpu_ids": gpu_ids,
            "filename_pattern": getattr(
                sharding, "filename_pattern", "result_{shard_index:03d}.h5"
            ),
            "results_dir": getattr(sharding, "results_dir", "results"),
            "manifest_dir": getattr(sharding, "manifest_dir", "manifest"),
            "visualization_mode": getattr(sharding, "visualization_mode", "first_shard"),
            "fallback": _sharding_fallback_summary(sharding, shard_attempts),
            "postprocess": _sharding_postprocess_summary(sharding),
            "gpu_scheduler": _gpu_scheduler_manifest_summary(
                sharding, list(getattr(sharding, "gpu_ids", [])), plan.summary()
            ),
            "bundle": {
                "enabled": True,
                "max_planned_shards_per_bundle": int(
                    getattr(bundle_cfg, "max_planned_shards_per_bundle", 10)
                ),
                "bundles_dir": str(getattr(bundle_cfg, "bundles_dir", "bundles")),
                "filename_pattern": str(
                    getattr(
                        bundle_cfg,
                        "filename_pattern",
                        "bundle_worker{worker_index:03d}_{bundle_index:03d}.h5",
                    )
                ),
                "validate_schema": bool(getattr(bundle_cfg, "validate_schema", True)),
            },
        },
        "config_snapshot": _config_snapshot(config),
        "performance": _aggregate_bundle_worker_performance(perf_summaries),
    }
    write_manifest(manifest_dir / "manifest.json", aggregate_manifest)
    return output_dir


def finalize_sharded_rt_truth_run(
    config: RTTruthRunConfig,
    shard_specs: list[ShardSpec],
    shard_results: list[dict[str, object]],
    shard_attempts: list[dict[str, object]],
    *,
    start_time: float,
    scheduler_runtime: dict[str, object] | None = None,
    phase: str = "sharded_run_full",
) -> Path:
    """Write the aggregate manifest for a default multi-HDF5 sharded run."""

    sharding = config.output_sharding_config
    if sharding is None:
        raise ValueError("finalize_sharded_rt_truth_run requires output sharding config")
    from sionna_measurement_sim.io.manifest import validate_shard_coverage

    available_bs, _ = count_topology_points(config.label_file)
    validate_shard_coverage(
        shard_specs, shard_results, bs_count=min(config.max_bs, available_bs),
        tx_role=config.link_config.tx_role,
    )
    output_dir = config.output_dir
    manifest_dir = _shard_manifest_dir(config)
    results_dir = _shard_results_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    shard_results.sort(
        key=lambda item: (
            min([int(i) for i in item.get("global_ue_indices", [])] or [0]),
            str(item.get("shard_id", "")),
        )
    )
    shard_attempts.sort(key=lambda item: str(item.get("shard_id", "")))
    gpu_ids = [int(gpu_id) for gpu_id in getattr(sharding, "gpu_ids", [])]
    config_snapshot = _config_snapshot(config)
    config_snapshot_path = write_manifest(
        manifest_dir / "config_snapshot.json",
        config_snapshot,
    )
    attempts_path = _write_shard_attempts(manifest_dir, shard_attempts)
    aggregate_manifest = {
        "phase": phase,
        "results_h5": "",
        "results": shard_results,
        "results_dir": results_dir.as_posix(),
        "manifest_dir": manifest_dir.as_posix(),
        "config_snapshot_path": config_snapshot_path.as_posix(),
        "shard_attempts_path": attempts_path.as_posix() if attempts_path else "",
        "label_file": config.label_file.as_posix(),
        "scene_file": config.scene_file.as_posix(),
        "scene_id": config.scene_id or config.scene_file.stem,
        "map_id": config.map_id,
        "elapsed_seconds": time.perf_counter() - start_time,
        "sharding": {
            "enabled": True,
            "axis": _normalize_shard_axis(getattr(sharding, "axis", "ue")),
            "requested_axis": str(getattr(sharding, "axis", "ue")),
            "shard_size": int(getattr(sharding, "shard_size", config.max_ue)),
            "planned_shard_count": len(shard_specs),
            "result_file_count": len(shard_results),
            "parallel_workers": int(getattr(sharding, "parallel_workers", 1)),
            "recycle_workers": bool(getattr(sharding, "recycle_workers", False)),
            "gpu_ids": gpu_ids,
            "filename_pattern": getattr(
                sharding, "filename_pattern", "result_{shard_index:03d}.h5"
            ),
            "results_dir": getattr(sharding, "results_dir", "results"),
            "manifest_dir": getattr(sharding, "manifest_dir", "manifest"),
            "visualization_mode": getattr(sharding, "visualization_mode", "first_shard"),
            "fallback": _sharding_fallback_summary(sharding, shard_attempts),
            "postprocess": _sharding_postprocess_summary(sharding),
            "gpu_scheduler": _gpu_scheduler_manifest_summary(
                sharding,
                gpu_ids,
                scheduler_runtime,
            ),
        },
        "config_snapshot": config_snapshot,
        "performance": _aggregate_shard_performance(output_dir, shard_results),
    }
    write_manifest(manifest_dir / "manifest.json", aggregate_manifest)
    _generate_sharded_radio_maps_if_requested(config, output_dir)
    return output_dir


def _run_rt_truth_pipeline_single(config: RTTruthRunConfig) -> Path:
    """Run Phase 2 minimal RT truth and write HDF5, manifest, and log."""

    start = time.perf_counter()
    output_dir = config.output_dir
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    worker_id = (
        f"shard_{_shard_spec_id(config.shard_spec)}"
        if config.shard_spec is not None
        else "main"
    )
    tracer = PerfTracer(output_dir, config.debug_config, worker_id=worker_id)
    tracer.start()
    try:
        return _run_rt_truth_pipeline_single_impl(
            config,
            tracer,
            start=start,
            output_dir=output_dir,
            logs_dir=logs_dir,
        )
    except Exception as exc:
        tracer.finish(
            {"output_dir": output_dir.as_posix()},
            status="failed",
            exception=exc,
        )
        raise


def _run_rt_truth_pipeline_single_impl(
    config: RTTruthRunConfig,
    tracer: PerfTracer,
    *,
    start: float,
    output_dir: Path,
    logs_dir: Path,
    prepare_only: bool = False,
) -> Path | PreparedShardOutput:
    output_plan = _rt_output_plan(config)
    device_report = _rt_device_report(config)
    mapping = resolve_link_roles(config.link_config.phy_link_direction)
    link_config = replace(
        config.link_config,
        tx_role=mapping.tx_role,
        rx_role=mapping.rx_role,
    )
    with tracer.span("topology_load"):
        role_topology = load_role_topology_from_label(
            config.label_file,
            max_bs=config.max_bs,
            max_ue=config.max_ue,
            ue_start=config.shard_spec.ue_start if config.shard_spec else 0,
            ue_count=config.shard_spec.ue_count if config.shard_spec else None,
            ue_indices=config.shard_spec.ue_indices if config.shard_spec else None,
            bs_indices=config.shard_spec.bs_indices if config.shard_spec else None,
        )
        topology = resolve_role_topology(role_topology, mapping)
    antenna = _build_resolved_antenna(config, mapping)
    frequency = FrequencyGrid.from_center_bandwidth(
        config.center_frequency_hz,
        config.bandwidth_hz,
        config.num_subcarriers,
    )
    with tracer.span("rt_solve"):
        adapter_result = run_sionna_rt_truth(
            topology=topology,
            antenna=antenna,
            frequency=frequency,
            config=SionnaRTConfig(
                scene_file=config.scene_file,
                seed=config.seed,
                max_depth=config.max_depth,
                los=config.los,
                specular_reflection=config.specular_reflection,
                diffuse_reflection=config.diffuse_reflection,
                refraction=config.refraction,
                diffraction=config.diffraction,
                synthetic_array=config.synthetic_array,
                normalize_cfr=config.normalize_cfr,
                normalize_delays=config.normalize_delays,
                num_time_steps=config.num_time_steps,
                sampling_frequency_hz=config.sampling_frequency_hz,
                tx_velocity=_resolve_tx_rx_values(
                    config.bs_velocity_mps,
                    config.ue_velocity_mps,
                    mapping,
                )[0],
                rx_velocity=_resolve_tx_rx_values(
                    config.bs_velocity_mps,
                    config.ue_velocity_mps,
                    mapping,
                )[1],
                merge_shapes=config.merge_shapes,
                compute_cfr=output_plan.compute_cfr,
                compute_cir=output_plan.compute_cir,
                compute_path_samples=output_plan.compute_path_samples,
            ),
        )
    elapsed_seconds = time.perf_counter() - start
    environment = collect_basic_environment()
    observation_bundle = None
    phy_waveform = None
    phy_extra: dict = {}
    should_run_phy = config.observation_snr_db is not None or output_plan.write_iq_link_library
    if should_run_phy:
        if adapter_result.truth is None:
            msg = "PHY observation requires RT output plan with compute_cfr=true"
            raise ValueError(msg)
        phy_module = get_phy_module(config.phy_standard)
        with tracer.span(f"{phy_module.standard}_observation"):
            phy_result = phy_module.run(
                PHYContext(
                    config=config,
                    adapter_result=adapter_result,
                    tracer=tracer,
                )
            )
        observation_bundle = phy_result.to_bundle()
        phy_waveform = phy_result.waveform
        phy_extra = {
            "waveform_extras": phy_result.waveform_extras,
            "array_outputs": phy_result.array_outputs,
            "diagnostics": phy_result.diagnostics,
            "metadata": phy_result.metadata,
            "multiuser": phy_result.multiuser,
        }
    phase = (
        5
        if output_plan.write_iq_link_library and phy_waveform is not None
        else 7 if observation_bundle is not None else 3 if config.max_depth > 0 else 2
    )

    scene_id = config.scene_id or config.scene_file.stem
    # Link labels use incoherent ray power irrespective of the sampled CFR products.
    truth_summary = adapter_result.link_summary
    with tracer.span("derived_nlos"):
        derived = build_derived_labels(
            topology,
            truth_summary,
            adapter_result.path_table,
            adapter_result.cir_truth,
            link_config=link_config,
        )
        nlos_path_truth = (
            build_nlos_path_truth(adapter_result.path_table)
            if output_plan.compute_nlos_truth
            else None
        )
    with tracer.span("array_outputs"):
        truth_cfr = adapter_result.truth.cfr if adapter_result.truth is not None else None
        cfr_est = (
            observation_bundle.observation.cfr_est
            if observation_bundle and observation_bundle.observation
            else None
        )
        if phy_extra.get("waveform_extras"):
            _attach_phy_array_outputs(
                phy_extra,
                derived,
                config,
                truth_cfr,
                cfr_est,
                rx_orientation_rad=adapter_result.rx_orientation_rad,
            )
        elif (
            truth_cfr is not None
            and config.spectrum_config.enabled
            and "truth_cfr" in config.spectrum_config.sources
        ):
            phy_extra["array_outputs"] = _build_truth_array_outputs(
                config,
                derived,
                truth_cfr,
                rx_orientation_rad=adapter_result.rx_orientation_rad,
            )
        elif (
            cfr_est is not None
            and config.spectrum_config.enabled
            and "cfr_est" in config.spectrum_config.sources
        ):
            phy_extra["array_outputs"] = _build_cfr_est_array_outputs(
                config,
                derived,
                cfr_est,
                rx_orientation_rad=adapter_result.rx_orientation_rad,
            )
    with tracer.span("ranging"):
        ranging_result = run_ranging_observation(
            observation=observation_bundle.observation if observation_bundle else None,
            frequency=frequency,
            derived=derived,
            config=config.ranging_config,
        )
    shard_metadata = _build_shard_metadata(config, role_topology, mapping)
    with tracer.span("iq_observation"):
        iq_result = (
            build_iq_observation(
                iq_config=config.iq_config,
                noncooperative_config=config.noncooperative_config,
                waveform_extras=phy_extra.get("waveform_extras"),
                multiuser=phy_extra.get("multiuser"),
                topology=topology,
                shard=shard_metadata,
                sample_rate_hz=(
                    phy_waveform.sample_rate_hz
                    if phy_waveform
                    else frequency.bandwidth_hz
                ),
                fft_size=(
                    phy_waveform.fft_size
                    if phy_waveform
                    else frequency.num_subcarriers
                ),
                cp_length=(
                    phy_waveform.cp_length
                    if phy_waveform
                    else config.cp_length
                ),
                num_ofdm_symbols=(
                    phy_waveform.num_ofdm_symbols
                    if phy_waveform
                    else config.num_ofdm_symbols
                ),
            )
            if phy_waveform is not None
            else None
        )
    common_metadata = Metadata(
        run_id=output_dir.name,
        random_seed=config.seed,
        config_snapshot=json.dumps(_config_snapshot(config), sort_keys=True),
        contract_name=output_plan.contract_name,
        output_profile=output_plan.profile,
        measurement_realism_level=f"phase{phase}_rt_truth",
        observation_branch_enabled=(
            observation_bundle is not None and output_plan.write_cfr_observation
        ),
        software_versions=json.dumps(adapter_result.runtime_versions, sort_keys=True),
        output_products=output_plan.products,
    )
    input_spec = InputSpec(
        label_file=config.label_file.as_posix(),
        scene_file=config.scene_file.as_posix(),
        input_dataset_id=_input_dataset_id(config.label_file),
        input_schema=f"standard_label_{STANDARD_LABEL_SCHEMA_VERSION}",
    )
    devices = _build_device_state(
        config,
        topology,
        mapping,
        tx_orientation_rad_scene=adapter_result.tx_orientation_rad,
        rx_orientation_rad_scene=adapter_result.rx_orientation_rad,
    )
    scene = SceneSpec(
        scene_name=config.scene_file.stem,
        scene_file=config.scene_file.as_posix(),
        scene_id=scene_id,
        map_id=config.map_id,
        material_policy="sionna_rt_scene_materials",
    )
    runtime = RuntimeInfo(
        sionna_version=adapter_result.runtime_versions["sionna"],
        sionna_rt_version=adapter_result.runtime_versions["sionna_rt"],
        torch_version=adapter_result.runtime_versions["torch"],
        mitsuba_version=adapter_result.runtime_versions["mitsuba"],
        drjit_version=adapter_result.runtime_versions["drjit"],
        cuda_available=bool(environment["cuda_available"]),
        cuda_device_name=str(environment["cuda_device_name"]),
        command_line="run-rt-truth",
        elapsed_seconds=elapsed_seconds,
    )
    if output_plan.write_iq_link_library:
        if iq_result is None:
            msg = "iq_link_library output requires clean link IQ capture"
            raise ValueError(msg)
        iq_library_result = IQLinkLibraryResult(
            metadata=common_metadata,
            input_spec=input_spec,
            topology=topology,
            devices=devices,
            antenna=antenna,
            scene=scene,
            frequency=frequency,
            runtime=runtime,
            iq=iq_result,
            link=link_config,
            shard=shard_metadata,
        )
        prepared = PreparedShardOutput(
            result=iq_library_result,
            output_plan=output_plan,
            scene_id=scene_id,
            phase=phase,
            elapsed_seconds=elapsed_seconds,
            raw_cfr_shape=adapter_result.raw_cfr_shape,
            internal_cfr_shape=adapter_result.internal_cfr_shape,
            path_count=int(adapter_result.link_summary.geometric_path_count.sum()),
            observation_snr_db=config.observation_snr_db,
            software_versions=dict(adapter_result.runtime_versions),
            device_report=device_report,
            shard_metadata=shard_metadata,
        )
        if prepare_only:
            return prepared
        with tracer.span("hdf5_write"):
            results_path = write_iq_link_library_result(
                output_dir / config.hdf5_filename,
                iq_library_result,
                compression=config.hdf5_compression,
                gzip_level=config.hdf5_gzip_level,
                tracer=tracer,
            )
        with tracer.span("schema_validate"):
            validate_hdf5_contract(results_path)
        manifest_path = _write_single_manifest(
            config=config,
            output_dir=output_dir,
            scene_id=scene_id,
            adapter_result=adapter_result,
            results_path=results_path,
            phase=phase,
            elapsed_seconds=elapsed_seconds,
            shard_metadata=shard_metadata,
            tracer=tracer,
        )
        _write_run_log(
            logs_dir,
            config=config,
            shard_metadata=shard_metadata,
            phase=phase,
            results_path=results_path,
            manifest_path=manifest_path,
            adapter_result=adapter_result,
            path_count=int(adapter_result.link_summary.geometric_path_count.sum()),
        )
        return results_path
    if output_plan.write_compact_link_labels:
        labels_result = RTLabelsOnlyResult(
            metadata=common_metadata,
            input_spec=input_spec,
            topology=topology,
            devices=devices,
            antenna=antenna,
            scene=scene,
            frequency=frequency,
            runtime=runtime,
            derived=derived,
            link_labels=RTCompactLinkLabels.from_topology(
                topology,
                derived,
                shard=shard_metadata,
            ),
            link=link_config,
            shard=shard_metadata,
        )
        prepared = PreparedShardOutput(
            result=labels_result,
            output_plan=output_plan,
            scene_id=scene_id,
            phase=phase,
            elapsed_seconds=elapsed_seconds,
            raw_cfr_shape=adapter_result.raw_cfr_shape,
            internal_cfr_shape=adapter_result.internal_cfr_shape,
            path_count=int(adapter_result.link_summary.geometric_path_count.sum()),
            observation_snr_db=config.observation_snr_db,
            software_versions=dict(adapter_result.runtime_versions),
            device_report=device_report,
            shard_metadata=shard_metadata,
        )
        if prepare_only:
            return prepared
        with tracer.span("hdf5_write"):
            results_path = write_rt_labels_result(
                output_dir / config.hdf5_filename,
                labels_result,
                compression=config.hdf5_compression,
                gzip_level=config.hdf5_gzip_level,
                tracer=tracer,
            )
        with tracer.span("schema_validate"):
            validate_hdf5_contract(results_path)
        manifest_path = _write_single_manifest(
            config=config,
            output_dir=output_dir,
            scene_id=scene_id,
            adapter_result=adapter_result,
            results_path=results_path,
            phase=phase,
            elapsed_seconds=elapsed_seconds,
            shard_metadata=shard_metadata,
            tracer=tracer,
        )
        _write_run_log(
            logs_dir,
            config=config,
            shard_metadata=shard_metadata,
            phase=phase,
            results_path=results_path,
            manifest_path=manifest_path,
            adapter_result=adapter_result,
            path_count=int(adapter_result.link_summary.geometric_path_count.sum()),
        )
        return results_path
    if output_plan.write_cfr_truth and adapter_result.truth is None:
        msg = "Selected cfr_truth output requires RT output plan with compute_cfr=true"
        raise ValueError(msg)
    if output_plan.write_path_samples and adapter_result.path_samples is None:
        msg = "Selected path_samples output requires RT path sample extraction"
        raise ValueError(msg)
    needs_observation_result = (
        output_plan.write_cfr_observation
        or output_plan.write_ranging
        or output_plan.write_iq
        or output_plan.write_multiuser
    )
    result = MeasurementSimulationResult(
        metadata=common_metadata,
        input_spec=input_spec,
        topology=topology,
        devices=devices,
        motion=_build_motion_spec(config),
        antenna=antenna,
        scene=scene,
        frequency=frequency,
        runtime=runtime,
        truth=adapter_result.truth,
        path_samples=(
            adapter_result.path_samples if output_plan.write_path_samples else None
        ),
        cir_truth=adapter_result.cir_truth if output_plan.write_cir_truth else None,
        derived=(
            derived
            if (output_plan.write_derived or output_plan.write_link_labels)
            else None
        ),
        path_table=(
            adapter_result.path_table
            if (config.save_full_paths and output_plan.write_path_full)
            else None
        ),
        nlos_path_truth=nlos_path_truth if output_plan.write_nlos_path_truth else None,
        waveform=(
            observation_bundle.waveform
            if (observation_bundle and needs_observation_result)
            else None
        ),
        observation=(
            observation_bundle.observation
            if (observation_bundle and needs_observation_result)
            else None
        ),
        impairments=(
            observation_bundle.impairments
            if (observation_bundle and needs_observation_result)
            else None
        ),
        receiver=(
            observation_bundle.receiver
            if (observation_bundle and needs_observation_result)
            else None
        ),
        evaluation=(
            observation_bundle.evaluation
            if (observation_bundle and needs_observation_result)
            else None
        ),
        calibration=(
            CalibrationResult.synthetic_default()
            if (
                observation_bundle
                and config.calibration_enabled
                and output_plan.write_calibration
            )
            else None
        ),
        link=link_config,
        shard=shard_metadata,
        waveform_extras=(
            phy_extra.get("waveform_extras") if output_plan.write_cfr_observation else None
        ),
        array_outputs=phy_extra.get("array_outputs") if output_plan.write_array_outputs else None,
        ranging=ranging_result if output_plan.write_ranging else None,
        multiuser=phy_extra.get("multiuser") if output_plan.write_multiuser else None,
        iq=iq_result if output_plan.write_iq else None,
        diagnostics=(
            DiagnosticsReport.from_evaluation(
                observation_bundle.evaluation, observation_bundle.observation
            )
            if observation_bundle
            else None
        ),
    )

    batching_stats = dict(phy_extra.get("diagnostics", {})).get("batching_stats", {})
    prepared = PreparedShardOutput(
        result=result,
        output_plan=output_plan,
        scene_id=scene_id,
        phase=phase,
        elapsed_seconds=elapsed_seconds,
        raw_cfr_shape=adapter_result.raw_cfr_shape,
        internal_cfr_shape=adapter_result.internal_cfr_shape,
        path_count=_adapter_path_count(adapter_result),
        observation_snr_db=config.observation_snr_db,
        software_versions=dict(adapter_result.runtime_versions),
        device_report=device_report,
        shard_metadata=shard_metadata,
        diagnostics=result.diagnostics,
        ranging=result.ranging,
        batching_stats=dict(batching_stats),
    )
    if prepare_only:
        return prepared

    with tracer.span("hdf5_write"):
        results_path = write_measurement_result(
            output_dir / config.hdf5_filename,
            result,
            compression=config.hdf5_compression,
            gzip_level=config.hdf5_gzip_level,
            tracer=tracer,
        )
    with tracer.span("schema_validate"):
        validate_hdf5_contract(results_path)
    visualization_summary = None
    if config.visualization_config.enabled:
        with tracer.span("visualization"):
            visualization_summary = generate_visualization_report(
                results_path,
                output_dir / config.visualization_config.output_dir,
                config.visualization_config,
                mode="sample",
            )
    manifest_data = {
        "phase": phase,
        "output_profile": config.output_profile,
        "output_products": list(output_plan.products),
        "results_h5": results_path.as_posix(),
        "label_file": config.label_file.as_posix(),
        "scene_file": config.scene_file.as_posix(),
        "scene_id": scene_id,
        "map_id": config.map_id,
        "config_snapshot": _config_snapshot(config),
        "software_versions": adapter_result.runtime_versions,
        "device_report": _rt_device_report(config),
        "raw_cfr_shape": adapter_result.raw_cfr_shape,
        "internal_cfr_shape": adapter_result.internal_cfr_shape,
        "path_count": _adapter_path_count(adapter_result),
        "observation_snr_db": config.observation_snr_db,
        "elapsed_seconds": elapsed_seconds,
    }
    if batching_stats:
        manifest_data["nr_pusch_batching"] = batching_stats
    if visualization_summary is not None:
        manifest_data["visualization"] = _manifest_visualization_summary(visualization_summary)
    if result.diagnostics is not None:
        manifest_data["diagnostics"] = result.diagnostics.to_summary_dict()
    if result.ranging is not None:
        manifest_data["ranging"] = _manifest_ranging_summary(result.ranging)
    if shard_metadata is not None:
        manifest_data["shard"] = _manifest_shard_summary(shard_metadata)
    manifest_path = (
        _shard_manifest_path(config)
        if shard_metadata is not None
        else output_dir / "manifest.json"
    )
    with tracer.span("manifest_write"):
        manifest_path = write_manifest(manifest_path, manifest_data)
    perf_summary = tracer.finish({"results_h5": results_path.as_posix()})
    if perf_summary:
        manifest_data["performance"] = {
            "enabled": True,
            "summary_path": perf_summary["logs"]["events"].replace(
                "perf_events", "perf_summary"
            ).replace(".jsonl", ".json"),
            "stage_totals_s": perf_summary.get("stage_totals_s", {}),
            "hardware_summary": perf_summary.get("hardware_summary", {}),
            "dataset_write_summary": perf_summary.get("dataset_write_summary", {}),
        }
        manifest_path = write_manifest(manifest_path, manifest_data)

    run_log_name = (
        f"run_{_shard_spec_id(config.shard_spec)}.log"
        if shard_metadata is not None
        else "run.log"
    )
    (logs_dir / run_log_name).write_text(
        "\n".join(
            [
                f"phase={phase}",
                f"output_profile={config.output_profile}",
                f"output_products={','.join(output_plan.products)}",
                f"results_h5={results_path.as_posix()}",
                f"manifest={manifest_path.as_posix()}",
                f"raw_cfr_shape={adapter_result.raw_cfr_shape}",
                f"internal_cfr_shape={adapter_result.internal_cfr_shape}",
                f"path_count={_adapter_path_count(adapter_result)}",
                f"observation_snr_db={config.observation_snr_db}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return results_path


def _materialize_prepared_output(
    config: RTTruthRunConfig,
    prepared: PreparedShardOutput,
    *,
    tracer: PerfTracer,
    output_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> Path:
    """Write a prepared shard output to HDF5 plus its per-shard sidecars."""

    output_dir = output_dir or config.output_dir
    logs_dir = logs_dir or output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / config.hdf5_filename
    result = prepared.result
    with tracer.span("hdf5_write"):
        if isinstance(result, IQLinkLibraryResult):
            results_path = write_iq_link_library_result(
                target_path,
                result,
                compression=config.hdf5_compression,
                gzip_level=config.hdf5_gzip_level,
                tracer=tracer,
            )
        elif isinstance(result, RTLabelsOnlyResult):
            results_path = write_rt_labels_result(
                target_path,
                result,
                compression=config.hdf5_compression,
                gzip_level=config.hdf5_gzip_level,
                tracer=tracer,
            )
        elif isinstance(result, MeasurementSimulationResult):
            results_path = write_measurement_result(
                target_path,
                result,
                compression=config.hdf5_compression,
                gzip_level=config.hdf5_gzip_level,
                tracer=tracer,
            )
        else:
            msg = f"Unsupported prepared result type: {type(result)!r}"
            raise TypeError(msg)
    with tracer.span("schema_validate"):
        validate_hdf5_contract(results_path)
    visualization_summary = None
    if config.visualization_config.enabled:
        with tracer.span("visualization"):
            visualization_summary = generate_visualization_report(
                results_path,
                output_dir / config.visualization_config.output_dir,
                config.visualization_config,
                mode="sample",
            )
    manifest_path = _write_prepared_manifest(
        config=config,
        output_dir=output_dir,
        prepared=prepared,
        results_path=results_path,
        tracer=tracer,
        visualization_summary=visualization_summary,
    )
    _write_prepared_run_log(
        logs_dir,
        config=config,
        prepared=prepared,
        results_path=results_path,
        manifest_path=manifest_path,
    )
    return results_path


def _write_prepared_manifest(
    *,
    config: RTTruthRunConfig,
    output_dir: Path,
    prepared: PreparedShardOutput,
    results_path: Path,
    tracer: PerfTracer,
    visualization_summary: Any | None = None,
) -> Path:
    manifest_data = {
        "phase": prepared.phase,
        "output_profile": config.output_profile,
        "output_products": list(prepared.output_plan.products),
        "results_h5": results_path.as_posix(),
        "label_file": config.label_file.as_posix(),
        "scene_file": config.scene_file.as_posix(),
        "scene_id": prepared.scene_id,
        "map_id": config.map_id,
        "config_snapshot": _config_snapshot(config),
        "software_versions": prepared.software_versions,
        "device_report": prepared.device_report,
        "raw_cfr_shape": prepared.raw_cfr_shape,
        "internal_cfr_shape": prepared.internal_cfr_shape,
        "path_count": prepared.path_count,
        "observation_snr_db": prepared.observation_snr_db,
        "elapsed_seconds": prepared.elapsed_seconds,
    }
    if prepared.batching_stats:
        manifest_data["nr_pusch_batching"] = dict(prepared.batching_stats)
    if visualization_summary is not None:
        manifest_data["visualization"] = _manifest_visualization_summary(
            visualization_summary
        )
    if prepared.diagnostics is not None:
        manifest_data["diagnostics"] = prepared.diagnostics.to_summary_dict()
    if prepared.ranging is not None:
        manifest_data["ranging"] = _manifest_ranging_summary(prepared.ranging)
    if prepared.shard_metadata is not None:
        manifest_data["shard"] = _manifest_shard_summary(prepared.shard_metadata)
    manifest_path = (
        _shard_manifest_path(config)
        if prepared.shard_metadata is not None
        else output_dir / "manifest.json"
    )
    with tracer.span("manifest_write"):
        manifest_path = write_manifest(manifest_path, manifest_data)
    perf_summary = tracer.finish({"results_h5": results_path.as_posix()})
    if perf_summary:
        manifest_data["performance"] = {
            "enabled": True,
            "summary_path": perf_summary["logs"]["events"].replace(
                "perf_events", "perf_summary"
            ).replace(".jsonl", ".json"),
            "stage_totals_s": perf_summary.get("stage_totals_s", {}),
            "hardware_summary": perf_summary.get("hardware_summary", {}),
            "dataset_write_summary": perf_summary.get("dataset_write_summary", {}),
        }
        manifest_path = write_manifest(manifest_path, manifest_data)
    return manifest_path


def _write_prepared_run_log(
    logs_dir: Path,
    *,
    config: RTTruthRunConfig,
    prepared: PreparedShardOutput,
    results_path: Path,
    manifest_path: Path,
) -> None:
    run_log_name = (
        f"run_{_shard_spec_id(config.shard_spec)}.log"
        if prepared.shard_metadata is not None and config.shard_spec is not None
        else "run.log"
    )
    (logs_dir / run_log_name).write_text(
        "\n".join(
            [
                f"phase={prepared.phase}",
                f"output_profile={config.output_profile}",
                f"output_products={','.join(prepared.output_plan.products)}",
                f"results_h5={results_path.as_posix()}",
                f"manifest={manifest_path.as_posix()}",
                f"raw_cfr_shape={prepared.raw_cfr_shape}",
                f"internal_cfr_shape={prepared.internal_cfr_shape}",
                f"path_count={prepared.path_count}",
                f"observation_snr_db={prepared.observation_snr_db}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _adapter_path_count(adapter_result: Any) -> int:
    path_samples = getattr(adapter_result, "path_samples", None)
    if path_samples is not None:
        return int(path_samples.path_count.sum())
    link_summary = getattr(adapter_result, "link_summary", None)
    if link_summary is not None:
        return int(link_summary.geometric_path_count.sum())
    return 0


def _write_single_manifest(
    *,
    config: RTTruthRunConfig,
    output_dir: Path,
    scene_id: str,
    adapter_result: Any,
    results_path: Path,
    phase: int,
    elapsed_seconds: float,
    shard_metadata: ShardMetadata | None,
    tracer: PerfTracer,
    visualization_summary: Any | None = None,
    diagnostics: DiagnosticsReport | None = None,
    ranging_result: Any | None = None,
    batching_stats: dict | None = None,
) -> Path:
    path_count = (
        int(adapter_result.path_samples.path_count.sum())
        if adapter_result.path_samples is not None
        else int(adapter_result.link_summary.geometric_path_count.sum())
    )
    manifest_data = {
        "phase": phase,
        "output_profile": config.output_profile,
        "output_products": list(config.output_plan.products)
        if config.output_plan is not None
        else list(
            build_rt_output_plan(
                config.output_profile,
                products=config.output_products,
                array_sources=config.spectrum_config.sources,
            ).products
        ),
        "results_h5": results_path.as_posix(),
        "label_file": config.label_file.as_posix(),
        "scene_file": config.scene_file.as_posix(),
        "scene_id": scene_id,
        "map_id": config.map_id,
        "config_snapshot": _config_snapshot(config),
        "software_versions": adapter_result.runtime_versions,
        "device_report": _rt_device_report(config),
        "raw_cfr_shape": adapter_result.raw_cfr_shape,
        "internal_cfr_shape": adapter_result.internal_cfr_shape,
        "path_count": path_count,
        "observation_snr_db": config.observation_snr_db,
        "elapsed_seconds": elapsed_seconds,
    }
    if batching_stats:
        manifest_data["nr_pusch_batching"] = batching_stats
    if visualization_summary is not None:
        manifest_data["visualization"] = _manifest_visualization_summary(
            visualization_summary
        )
    if diagnostics is not None:
        manifest_data["diagnostics"] = diagnostics.to_summary_dict()
    if ranging_result is not None:
        manifest_data["ranging"] = _manifest_ranging_summary(ranging_result)
    if shard_metadata is not None:
        manifest_data["shard"] = _manifest_shard_summary(shard_metadata)
    manifest_path = (
        _shard_manifest_path(config)
        if shard_metadata is not None
        else output_dir / "manifest.json"
    )
    with tracer.span("manifest_write"):
        manifest_path = write_manifest(manifest_path, manifest_data)
    perf_summary = tracer.finish({"results_h5": results_path.as_posix()})
    if perf_summary:
        manifest_data["performance"] = {
            "enabled": True,
            "summary_path": perf_summary["logs"]["events"].replace(
                "perf_events", "perf_summary"
            ).replace(".jsonl", ".json"),
            "stage_totals_s": perf_summary.get("stage_totals_s", {}),
            "hardware_summary": perf_summary.get("hardware_summary", {}),
            "dataset_write_summary": perf_summary.get("dataset_write_summary", {}),
        }
        manifest_path = write_manifest(manifest_path, manifest_data)
    return manifest_path


def _write_run_log(
    logs_dir: Path,
    *,
    config: RTTruthRunConfig,
    shard_metadata: ShardMetadata | None,
    phase: int,
    results_path: Path,
    manifest_path: Path,
    adapter_result: Any,
    path_count: int,
) -> None:
    run_log_name = (
        f"run_{_shard_spec_id(config.shard_spec)}.log"
        if shard_metadata is not None
        else "run.log"
    )
    (logs_dir / run_log_name).write_text(
        "\n".join(
            [
                f"phase={phase}",
                f"output_profile={config.output_profile}",
                f"output_products={','.join(config.output_products or ())}",
                f"results_h5={results_path.as_posix()}",
                f"manifest={manifest_path.as_posix()}",
                f"raw_cfr_shape={adapter_result.raw_cfr_shape}",
                f"internal_cfr_shape={adapter_result.internal_cfr_shape}",
                f"path_count={path_count}",
                f"observation_snr_db={config.observation_snr_db}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _should_run_sharded(config: RTTruthRunConfig) -> bool:
    sharding = config.output_sharding_config
    return (
        sharding is not None
        and bool(getattr(sharding, "enabled", False))
        and config.shard_spec is None
    )


def _build_shard_specs(config: RTTruthRunConfig) -> list[ShardSpec]:
    sharding = config.output_sharding_config
    if sharding is None:
        return []
    axis = _normalize_shard_axis(getattr(sharding, "axis", "ue"))
    shard_size = int(getattr(sharding, "shard_size", config.max_ue))
    if shard_size < 1:
        msg = "output.sharding.shard_size must be positive"
        raise ValueError(msg)
    available_bs, available_ue = count_topology_points(config.label_file)
    effective_ue_count = min(config.max_ue, available_ue)
    if min(config.max_bs, available_bs) < 1 or effective_ue_count < 1:
        msg = "Label file must contain at least one selected BS and UE"
        raise ValueError(msg)
    shard_count = (effective_ue_count + shard_size - 1) // shard_size
    specs = [
        ShardSpec(
            shard_index=shard_index,
            shard_count=shard_count,
            axis=axis,
            ue_start=shard_index * shard_size,
            ue_count=min(shard_size, effective_ue_count - shard_index * shard_size),
        )
        for shard_index in range(shard_count)
    ]
    # This planner also serves the cross-scene scheduler, which bypasses run-full.
    _shard_manifest_dir(config)
    if not getattr(getattr(sharding, "bundle", None), "enabled", False):
        paths = set()
        for spec in specs:
            path = _shard_hdf5_path(config, spec)
            if path in paths:
                raise ValueError(f"Duplicate shard output path: {path}")
            paths.add(path)
    return specs


def _normalize_shard_axis(axis: object) -> str:
    axis_str = str(axis)
    if axis_str in ("rx", "ue"):
        return "ue"
    msg = f"Only rx/ue sharding is supported, got {axis_str!r}"
    raise ValueError(msg)


def _check_output_target(root: Path, relative: Path, *, directory: bool = False) -> Path:
    """Check a validated child path without following symlinks or truncating hard links."""
    target = root / relative
    path = root
    for part in relative.parts:
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            break
        if directory or path != target:
            valid = stat.S_ISDIR(info.st_mode)
        else:
            valid = stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        if not valid:
            raise ValueError(f"Unsafe or aliased output path: {path}")
    return target


def _shard_results_dir(config: RTTruthRunConfig) -> Path:
    name = getattr(config.output_sharding_config, "results_dir", "results")
    relative = relative_output_path(str(name), "output.sharding.results_dir", directory=True)
    return _check_output_target(config.output_dir, relative, directory=True)


def _shard_manifest_dir(config: RTTruthRunConfig) -> Path:
    name = getattr(config.output_sharding_config, "manifest_dir", "manifest")
    relative = relative_output_path(str(name), "output.sharding.manifest_dir", directory=True)
    directory = _check_output_target(config.output_dir, relative, directory=True)
    _check_output_target(directory, Path("shard_attempts.jsonl"))
    return directory


def _bundle_dir(config: RTTruthRunConfig) -> Path:
    bundle = getattr(config.output_sharding_config, "bundle", None)
    name = getattr(bundle, "bundles_dir", "bundles")
    relative = relative_output_path(str(name), "output.sharding.bundle.bundles_dir", directory=True)
    return _check_output_target(config.output_dir, relative, directory=True)


def _shard_spec_id(spec: ShardSpec) -> str:
    return str(spec.shard_id or f"{spec.shard_index:03d}")


def _shard_manifest_path(config: RTTruthRunConfig) -> Path:
    spec = config.shard_spec
    if spec is None:
        return config.output_dir / "manifest.json"
    return _shard_manifest_dir(config) / f"manifest_{_shard_spec_id(spec)}.json"


def _shard_hdf5_path(config: RTTruthRunConfig, spec: ShardSpec) -> Path:
    pattern = getattr(
        config.output_sharding_config, "filename_pattern", "result_{shard_index:03d}.h5"
    )
    filename = validate_output_pattern(pattern).format(
        shard_index=spec.shard_index, shard_count=spec.shard_count
    )
    path = relative_output_path(filename, "output.sharding.filename_pattern")
    if spec.shard_id and spec.shard_id != f"{spec.shard_index:03d}":
        # Preserve template subdirectories and the original index formatting.
        # Replacing a matching digit string could rewrite an unrelated literal.
        suffix = spec.shard_id.removeprefix(f"{spec.shard_index:03d}_")
        path = path.with_name(f"{path.stem}_{suffix}{path.suffix}")
    return _check_output_target(_shard_results_dir(config), path)


def _build_shard_run_config(config: RTTruthRunConfig, spec: ShardSpec) -> RTTruthRunConfig:
    hdf5_filename = _shard_hdf5_path(config, spec).relative_to(config.output_dir).as_posix()
    visualization_config = _shard_visualization_config(config, spec)
    return replace(
        config,
        hdf5_filename=hdf5_filename,
        shard_spec=spec,
        visualization_config=visualization_config,
    )


def _shard_visualization_config(
    config: RTTruthRunConfig,
    spec: ShardSpec,
) -> VisualizationRunConfig:
    sharding = config.output_sharding_config
    mode = (
        getattr(sharding, "visualization_mode", "first_shard")
        if sharding is not None
        else "first_shard"
    )
    vis = config.visualization_config
    if mode == "none":
        return replace(vis, enabled=False)
    vis = _without_aggregate_visualization_plots(vis)
    if mode == "first_shard" and spec.shard_index != 0:
        return replace(vis, enabled=False)
    if mode == "all_shards":
        return replace(vis, output_dir=f"{vis.output_dir}_{spec.shard_index:03d}")
    return vis


def _without_aggregate_visualization_plots(
    config: VisualizationRunConfig,
) -> VisualizationRunConfig:
    """Remove plots that are generated once from the aggregate manifest."""

    plots = tuple(plot for plot in config.plots if plot != "radio_map")
    if plots == config.plots:
        return config
    if not plots:
        return replace(config, enabled=False, plots=plots)
    return replace(config, plots=plots)


def _generate_sharded_radio_maps_if_requested(
    config: RTTruthRunConfig,
    output_dir: Path,
) -> None:
    vis = config.visualization_config
    if not vis.enabled or "radio_map" not in vis.plots:
        return
    generate_radio_map_heatmaps(
        output_dir,
        output_dir / vis.output_dir / "heatmaps",
        config=RadioMapRenderConfig(
            render_mode=vis.radio_map_mode,
            grid_resolution_m=vis.radio_map_grid_resolution_m,
            dpi=vis.dpi,
            show_samples_on_interpolated=vis.radio_map_show_samples,
        ),
    )


def _run_shard_worker(config: RTTruthRunConfig, gpu_id: int | None) -> Path:
    config = _worker_config(config, gpu_id)
    try:
        return _run_rt_truth_pipeline_single(config)
    finally:
        _clear_accelerator_caches()


def _run_shard_worker_prepare(
    config: RTTruthRunConfig,
    gpu_id: int | None,
) -> PreparedShardOutput:
    """Compute one shard and return the in-memory result before HDF5 materialization."""

    config = _worker_config(config, gpu_id)
    start = time.perf_counter()
    output_dir = config.output_dir
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    worker_id = (
        f"shard_{_shard_spec_id(config.shard_spec)}_compute"
        if config.shard_spec is not None
        else "main_compute"
    )
    tracer = PerfTracer(output_dir, config.debug_config, worker_id=worker_id)
    tracer.start()
    try:
        prepared = _run_rt_truth_pipeline_single_impl(
            config,
            tracer,
            start=start,
            output_dir=output_dir,
            logs_dir=logs_dir,
            prepare_only=True,
        )
    except Exception as exc:
        tracer.finish(
            {"output_dir": output_dir.as_posix(), "prepare_only": True},
            status="failed",
            exception=exc,
        )
        raise
    if not isinstance(prepared, PreparedShardOutput):
        msg = "prepare_only pipeline must return PreparedShardOutput"
        raise TypeError(msg)
    finish_extra = {
        "output_dir": output_dir.as_posix(),
        "prepare_only": True,
    }
    if config.shard_spec is not None:
        finish_extra["shard_id"] = _shard_spec_id(config.shard_spec)
    tracer.finish(finish_extra)
    _clear_accelerator_caches()
    return prepared


def _fallback_isolation_mode(config: RTTruthRunConfig) -> str:
    fallback = getattr(getattr(config, "output_sharding_config", None), "fallback", None)
    if fallback is None or not bool(getattr(fallback, "enabled", False)):
        return "never"
    mode = str(getattr(fallback, "isolation_mode", "always"))
    if mode not in {"always", "on_failure", "never"}:
        return "always"
    return mode


def _should_isolate_shard_attempt(
    config: RTTruthRunConfig,
    spec: ShardSpec | None,
    *,
    reason: str = "",
) -> bool:
    mode = _fallback_isolation_mode(config)
    if mode == "always":
        return True
    if mode == "never":
        return False
    if spec is None:
        return False
    return int(spec.fallback_level) > 0 or bool(reason or spec.fallback_reason)


def _run_shard_worker_attempt(
    config: RTTruthRunConfig,
    gpu_id: int | None,
    *,
    force_isolated: bool = False,
) -> Path:
    """Run one shard attempt, optionally isolating work in a fresh process."""

    if force_isolated:
        return _run_shard_worker_in_isolated_process(config, gpu_id)
    return _run_shard_worker(config, gpu_id)


def _attempt_plan(config: RTTruthRunConfig, gpu_id: int | None) -> DevicePlan:
    """Keep the parent's single physical binding across isolated retries."""
    if config.device == "cpu":
        return DevicePlan(torch_deterministic=config.torch_deterministic)
    require_worker_device(config.device, gpu_id)
    report = current_device_report()
    return DevicePlan(
        devices=((gpu_id, str(report["gpu_uuid"])),),
        torch_deterministic=config.torch_deterministic,
    )


def _run_shard_worker_prepare_attempt(
    config: RTTruthRunConfig,
    gpu_id: int | None,
    *,
    force_isolated: bool = False,
) -> PreparedShardOutput:
    """Compute one shard attempt, optionally in an isolated child process."""

    if force_isolated:
        with DevicePool(_attempt_plan(config, gpu_id)) as pool:
            return pool.submit_on(gpu_id, _run_shard_worker_prepare, config, gpu_id).result()
    return _run_shard_worker_prepare(config, gpu_id)


def _run_shard_worker_in_isolated_process(
    config: RTTruthRunConfig,
    gpu_id: int | None,
) -> Path:
    """Run a shard attempt in a fresh process so Dr.Jit/CUDA OOM state is released."""

    with DevicePool(_attempt_plan(config, gpu_id)) as pool:
        return pool.submit_on(gpu_id, _run_shard_worker, config, gpu_id).result()


def _shard_async_write_enabled(config: RTTruthRunConfig) -> bool:
    sharding = getattr(config, "output_sharding_config", None)
    postprocess = getattr(sharding, "postprocess", None)
    return bool(getattr(postprocess, "async_write", False))


def _max_pending_shard_writes(config: RTTruthRunConfig) -> int:
    sharding = getattr(config, "output_sharding_config", None)
    postprocess = getattr(sharding, "postprocess", None)
    return max(int(getattr(postprocess, "max_pending_writes", 16)), 1)


def _recycle_shard_workers(config: RTTruthRunConfig) -> bool:
    sharding = getattr(config, "output_sharding_config", None)
    return bool(getattr(sharding, "recycle_workers", False))


class _ShardDevicePool(DevicePool):
    def submit(self, fn, config, *args):
        # All shard and bundle entry points take the physical index last.
        gpu_id = args[-1] if self.plan.devices else None
        return self.submit_on(gpu_id, fn, config, *args)


def _new_shard_process_pool(
    max_workers: int,
    config: RTTruthRunConfig,
    plan: DevicePlan,
) -> _ShardDevicePool:
    bundle = getattr(config.output_sharding_config, "bundle", None)
    return _ShardDevicePool(
        plan,
        recycle=_recycle_shard_workers(config),
        cpu_workers=max_workers,
        coordinator=(
            _fallback_isolation_mode(config) == "always"
            and not getattr(bundle, "enabled", False)
        ),
    )


def _start_async_prepared_shard_write(
    config: RTTruthRunConfig,
    prepared: PreparedShardOutput,
    attempt: dict[str, object],
) -> PendingShardWrite:
    """Return a parent-process writer task for an already computed shard."""

    if config.shard_spec is None:
        msg = "async shard write requires shard_spec"
        raise ValueError(msg)
    pending_attempt = dict(attempt)
    pending_attempt["status"] = "write_pending"
    pending_attempt["async_write"] = True
    return PendingShardWrite(
        shard_id=_shard_spec_id(config.shard_spec),
        config=config,
        prepared=prepared,
        attempt=pending_attempt,
    )


def _merge_shard_outcome(
    outcome: dict[str, object],
    shard_results: list[dict[str, object]],
    shard_attempts: list[dict[str, object]],
    pending_writes: list[PendingShardWrite],
) -> None:
    shard_results.extend(list(outcome.get("results", [])))
    shard_attempts.extend(list(outcome.get("attempts", [])))
    pending_writes.extend(list(outcome.get("pending_writes", [])))


def _submit_pending_shard_writes(
    pending_writes: list[PendingShardWrite],
    active_writes: dict[object, PendingShardWrite],
    writer_executor: ThreadPoolExecutor,
    *,
    max_active_writes: int,
) -> None:
    while pending_writes and len(active_writes) < max_active_writes:
        pending = pending_writes.pop(0)
        future = writer_executor.submit(_materialize_pending_shard_write, pending)
        active_writes[future] = pending


def _materialize_pending_shard_write(
    pending: PendingShardWrite,
) -> dict[str, object]:
    config = pending.config
    if config.shard_spec is None:
        msg = "pending shard write requires shard_spec"
        raise ValueError(msg)
    worker_id = f"shard_{_shard_spec_id(config.shard_spec)}_write"
    tracer = PerfTracer(config.output_dir, config.debug_config, worker_id=worker_id)
    tracer.start()
    started = time.perf_counter()
    result_path = _materialize_prepared_output(
        config,
        pending.prepared,
        tracer=tracer,
        output_dir=config.output_dir,
        logs_dir=config.output_dir / "logs",
    )
    attempt = dict(pending.attempt)
    attempt["status"] = "succeeded"
    attempt["write_duration_s"] = time.perf_counter() - started
    return {
        "result": _shard_result_summary(config, result_path),
        "attempt": attempt,
    }


def _collect_completed_shard_write_futures(
    active_writes: dict[object, PendingShardWrite],
    shard_results: list[dict[str, object]],
    shard_attempts: list[dict[str, object]],
    completed: set[object] | None = None,
) -> int:
    futures = completed if completed is not None else {
        future for future in active_writes if future.done()
    }
    completed = 0
    for future in list(futures):
        if future not in active_writes:
            continue
        pending = active_writes.pop(future)
        completed += 1
        try:
            status = future.result()
        except Exception as exc:
            attempt = dict(pending.attempt)
            attempt.update(
                {
                    "status": "failed",
                    "error": str(exc),
                }
            )
            shard_attempts.append(attempt)
            raise RuntimeError(
                f"Async shard writer failed for {pending.shard_id}: {exc}"
            ) from exc
        result = status.get("result") if isinstance(status, dict) else None
        if not isinstance(result, dict):
            attempt = dict(pending.attempt)
            attempt.update({"status": "failed", "error": "missing writer result"})
            shard_attempts.append(attempt)
            raise RuntimeError(f"Async shard writer status missing result: {pending.shard_id}")
        shard_results.append(result)
        attempt = status.get("attempt")
        shard_attempts.append(attempt if isinstance(attempt, dict) else dict(pending.attempt))
    return completed


def _wait_for_shard_write_futures(
    active_writes: dict[object, PendingShardWrite],
    shard_results: list[dict[str, object]],
    shard_attempts: list[dict[str, object]],
    *,
    poll_interval_s: float,
) -> None:
    while active_writes:
        done, _ = wait(
            list(active_writes),
            timeout=max(float(poll_interval_s), 0.01),
            return_when=FIRST_COMPLETED,
        )
        if done:
            _collect_completed_shard_write_futures(
                active_writes,
                shard_results,
                shard_attempts,
                done,
            )


def _drain_shard_writes(
    pending_writes: list[PendingShardWrite],
    active_writes: dict[object, PendingShardWrite],
    writer_executor: ThreadPoolExecutor,
    shard_results: list[dict[str, object]],
    shard_attempts: list[dict[str, object]],
    *,
    max_active_writes: int,
    poll_interval_s: float,
) -> None:
    while pending_writes or active_writes:
        _submit_pending_shard_writes(
            pending_writes,
            active_writes,
            writer_executor,
            max_active_writes=max_active_writes,
        )
        _collect_completed_shard_write_futures(
            active_writes,
            shard_results,
            shard_attempts,
        )
        if active_writes:
            _wait_for_shard_write_futures(
                active_writes,
                shard_results,
                shard_attempts,
                poll_interval_s=poll_interval_s,
            )


def _dynamic_gpu_scheduler_enabled(
    config: RTTruthRunConfig,
    sharding: object,
) -> bool:
    scheduler = getattr(sharding, "gpu_scheduler", None)
    return bool(getattr(scheduler, "enabled", False)) and str(config.device).startswith(
        "cuda"
    )


def _run_shard_specs_with_dynamic_gpu_scheduler(
    config: RTTruthRunConfig,
    shard_specs: list[ShardSpec],
    *,
    parallel_workers: int,
    plan: DevicePlan,
) -> dict[str, object]:
    """Run shard specs only when a candidate GPU has enough free memory."""

    sharding = config.output_sharding_config
    scheduler = getattr(sharding, "gpu_scheduler", None)
    threshold = float(getattr(scheduler, "free_memory_threshold", 0.6))
    scan_interval_s = float(getattr(scheduler, "scan_interval_s", 1.0))
    candidate_gpu_ids = list(plan.gpu_ids)
    admission = GPUAdmission(candidate_gpu_ids, scheduler)

    max_active_workers = min(
        max(int(parallel_workers), 1),
        len(candidate_gpu_ids),
        len(shard_specs),
    )
    pending: deque[ShardSpec] = deque(shard_specs)
    shard_results: list[dict[str, object]] = []
    shard_attempts: list[dict[str, object]] = []
    pending_writes: list[PendingShardWrite] = []
    active_writes: dict[object, PendingShardWrite] = {}
    active: dict[object, tuple[ShardSpec, int]] = {}
    scheduled_count = 0
    wait_count = 0
    scan_count = 0
    max_pending_writes = _max_pending_shard_writes(config)

    with (
        _new_shard_process_pool(max_active_workers, config, plan) as executor,
        ThreadPoolExecutor(max_workers=max_pending_writes) as writer_executor,
    ):
        while pending or active or pending_writes or active_writes:
            _collect_completed_dynamic_shards(
                active,
                shard_results,
                shard_attempts,
                pending_writes,
            )
            _submit_pending_shard_writes(
                pending_writes,
                active_writes,
                writer_executor,
                max_active_writes=max_pending_writes,
            )
            _collect_completed_shard_write_futures(
                active_writes,
                shard_results,
                shard_attempts,
            )
            scheduled_this_scan = False
            while (
                pending
                and len(active) < max_active_workers
                and len(pending_writes) + len(active_writes) < max_pending_writes
            ):
                scan_count += 1
                free_ratios = _query_gpu_free_memory_ratios(candidate_gpu_ids)
                busy_gpu_ids = {gpu_id for _, gpu_id in active.values()}
                gpu_id = admission.select(free_ratios, busy_gpu_ids)
                if gpu_id is None:
                    break
                spec = pending.popleft()
                future = executor.submit(
                    _run_shard_spec_with_fallback,
                    config,
                    spec,
                    gpu_id,
                )
                active[future] = (spec, gpu_id)
                scheduled_count += 1
                scheduled_this_scan = True

            if active:
                done, _ = wait(
                    list(active),
                    timeout=admission.poll_interval(),
                    return_when=FIRST_COMPLETED,
                )
                if done:
                    _collect_completed_dynamic_shards(
                        active,
                        shard_results,
                        shard_attempts,
                        pending_writes,
                        done,
                    )
                elif pending:
                    wait_count += 1
                continue

            if pending and not scheduled_this_scan:
                wait_count += 1
                time.sleep(admission.poll_interval())
                continue

            if pending_writes:
                _submit_pending_shard_writes(
                    pending_writes,
                    active_writes,
                    writer_executor,
                    max_active_writes=max_pending_writes,
                )

            if active_writes:
                done, _ = wait(
                    list(active_writes),
                    timeout=scan_interval_s,
                    return_when=FIRST_COMPLETED,
                )
                if done:
                    _collect_completed_shard_write_futures(
                        active_writes,
                        shard_results,
                        shard_attempts,
                        done,
                    )

    return {
        "results": shard_results,
        "attempts": shard_attempts,
        "scheduler": {
            "enabled": True,
            **plan.summary(),
            "free_memory_threshold": threshold,
            "scan_interval_s": scan_interval_s,
            "max_active_workers": max_active_workers,
            "scheduled_count": scheduled_count,
            "wait_count": wait_count,
            "scan_count": scan_count,
            "max_pending_writes": max_pending_writes,
        },
    }


def _collect_completed_dynamic_shards(
    active: dict[object, tuple[ShardSpec, int]],
    shard_results: list[dict[str, object]],
    shard_attempts: list[dict[str, object]],
    pending_writes: list[PendingShardWrite],
    completed: set[object] | None = None,
) -> None:
    futures = completed if completed is not None else {
        future for future in active if future.done()
    }
    for future in list(futures):
        if future not in active:
            continue
        active.pop(future)
        outcome = future.result()
        _merge_shard_outcome(outcome, shard_results, shard_attempts, pending_writes)



def _run_shard_spec_with_fallback(
    config: RTTruthRunConfig,
    spec: ShardSpec,
    gpu_id: int | None,
) -> dict[str, object]:
    if str(config.device).startswith("cuda"):
        config = _worker_config(config, gpu_id)
    return _run_shard_spec_attempt(config, spec, gpu_id, reason="")


def _run_shard_spec_attempt(
    config: RTTruthRunConfig,
    spec: ShardSpec,
    gpu_id: int | None,
    *,
    reason: str,
) -> dict[str, object]:
    shard_config = _build_shard_run_config(config, spec)
    isolate_attempt = _should_isolate_shard_attempt(config, spec, reason=reason)
    async_write = _shard_async_write_enabled(config)
    fallback_children: list[ShardSpec] | None = None
    fallback_reason = ""
    attempt: dict[str, object] = {
        "shard_id": spec.shard_id or f"{spec.shard_index:03d}",
        "shard_index": spec.shard_index,
        "parent_shard_index": (
            spec.parent_shard_index
            if spec.parent_shard_index is not None
            else spec.shard_index
        ),
        "fallback_level": spec.fallback_level,
        "ue_start": spec.ue_start,
        "ue_count": spec.ue_count,
        "reason": reason or spec.fallback_reason,
        "status": "started",
        "gpu_id": gpu_id,
        "isolation_mode": _fallback_isolation_mode(config),
        "isolated": isolate_attempt,
        "async_write": async_write,
    }
    try:
        if async_write:
            prepared = _run_shard_worker_prepare_attempt(
                shard_config,
                gpu_id,
                force_isolated=isolate_attempt,
            )
            pending = _start_async_prepared_shard_write(
                shard_config,
                prepared,
                attempt,
            )
            return {"results": [], "attempts": [], "pending_writes": [pending]}
        result_path = _run_shard_worker_attempt(
            shard_config,
            gpu_id,
            force_isolated=isolate_attempt,
        )
    except Exception as exc:
        retry_error = _classify_retryable_shard_error(exc)
        fallback_reason = retry_error or "retryable"
        attempt.update(
            {
                "status": "failed",
                "retry_error": retry_error or "",
                "error": str(exc),
            }
        )
        if not _can_fallback_shard(config, spec, retry_error):
            raise
        split_factor = int(
            getattr(
                getattr(config.output_sharding_config, "fallback", None),
                "split_factor",
                2,
            )
        )
        fallback_children = _split_shard_spec_for_fallback(
            spec,
            fallback_reason,
            split_factor=split_factor,
        )
        attempt.update(
            {
                "status": "split",
                "children": [child.shard_id for child in fallback_children],
                "exception_traceback_cleared": True,
            }
        )
        _clear_retry_exception_references(exc)

    if fallback_children is not None:
        _clear_accelerator_caches()
        results: list[dict[str, object]] = []
        attempts: list[dict[str, object]] = [attempt]
        pending_writes: list[PendingShardWrite] = []
        for child in fallback_children:
            _clear_accelerator_caches()
            outcome = _run_shard_spec_attempt(
                config,
                child,
                gpu_id,
                reason=fallback_reason,
            )
            _merge_shard_outcome(outcome, results, attempts, pending_writes)
        return {
            "results": results,
            "attempts": attempts,
            "pending_writes": pending_writes,
        }
    attempt["status"] = "succeeded"
    return {
        "results": [_shard_result_summary(shard_config, result_path)],
        "attempts": [attempt],
        "pending_writes": [],
    }


def _assign_specs_to_bundle_workers(
    shard_specs: list[ShardSpec],
    parallel_workers: int,
) -> list[list[ShardSpec]]:
    """Assign contiguous shard ranges to bundle workers."""

    if not shard_specs:
        return []
    worker_count = min(max(int(parallel_workers), 1), len(shard_specs))
    base, remainder = divmod(len(shard_specs), worker_count)
    groups: list[list[ShardSpec]] = []
    start = 0
    for worker_index in range(worker_count):
        size = base + (1 if worker_index < remainder else 0)
        groups.append(shard_specs[start : start + size])
        start += size
    return groups


def _chunk_specs_for_bundles(
    specs: list[ShardSpec],
    max_planned_shards_per_bundle: int,
) -> list[list[ShardSpec]]:
    max_items = max(int(max_planned_shards_per_bundle), 1)
    return [specs[index : index + max_items] for index in range(0, len(specs), max_items)]


def _bundle_file_path(
    config: RTTruthRunConfig,
    *,
    worker_index: int,
    bundle_index: int,
    specs: list[ShardSpec],
) -> Path:
    sharding = config.output_sharding_config
    bundle_cfg = getattr(sharding, "bundle", None)
    pattern = str(
        getattr(
            bundle_cfg,
            "filename_pattern",
            "bundle_worker{worker_index:03d}_{bundle_index:03d}.h5",
        )
    )
    shard_indices = [int(spec.shard_index) for spec in specs]
    filename = validate_output_pattern(pattern, bundle=True).format(
        worker_index=int(worker_index),
        bundle_index=int(bundle_index),
        shard_start=min(shard_indices) if shard_indices else 0,
        shard_end=max(shard_indices) if shard_indices else 0,
        shard_count=len(specs),
    )
    relative = relative_output_path(filename, "output.sharding.bundle.filename_pattern")
    return _check_output_target(_bundle_dir(config), relative)


def _run_bundle_worker(
    config: RTTruthRunConfig,
    worker_index: int,
    specs: list[ShardSpec],
    gpu_id: int | None,
) -> dict[str, object]:
    """Run one bundle worker and append each computed shard to bundle HDF5 files."""

    config = _worker_config(config, gpu_id)
    worker_id = f"bundle_worker_{worker_index:03d}"
    tracer = PerfTracer(config.output_dir, config.debug_config, worker_id=worker_id)
    tracer.start()
    bundle_cfg = getattr(getattr(config, "output_sharding_config", None), "bundle", None)
    max_planned = int(getattr(bundle_cfg, "max_planned_shards_per_bundle", 10))
    validate_schema = bool(getattr(bundle_cfg, "validate_schema", True))
    results: list[dict[str, object]] = []
    attempts: list[dict[str, object]] = []
    bundles: list[dict[str, object]] = []
    try:
        for bundle_index, bundle_specs in enumerate(
            _chunk_specs_for_bundles(specs, max_planned)
        ):
            if not bundle_specs:
                continue
            bundle_path = _bundle_file_path(
                config,
                worker_index=worker_index,
                bundle_index=bundle_index,
                specs=bundle_specs,
            )
            result_start = len(results)
            with tracer.span(
                "hdf5_bundle_write",
                bundle_index=bundle_index,
                planned_shard_count=len(bundle_specs),
            ):
                with HDF5ResultBundleWriter(
                    bundle_path,
                    compression=config.hdf5_compression,
                    gzip_level=config.hdf5_gzip_level,
                    tracer=tracer,
                ) as writer:
                    for spec in bundle_specs:
                        outcome = _run_bundle_spec_attempt(
                            config,
                            spec,
                            gpu_id,
                            writer,
                            tracer,
                            reason="",
                            bundle_path=bundle_path,
                        )
                        results.extend(outcome["results"])
                        attempts.extend(outcome["attempts"])
            if validate_schema:
                with tracer.span("schema_validate", bundle_index=bundle_index):
                    validate_hdf5_contract(bundle_path)
            fragment_results = results[result_start:]
            bundles.append(
                _bundle_manifest_summary(
                    bundle_path,
                    worker_index=worker_index,
                    bundle_index=bundle_index,
                    planned_specs=bundle_specs,
                    fragment_results=fragment_results,
                    schema_validated=validate_schema,
                )
            )
    except Exception as exc:
        perf_summary = tracer.finish(
            {
                "worker_index": worker_index,
                "gpu_id": gpu_id,
                "bundle_count": len(bundles),
                "result_count": len(results),
            },
            status="failed",
            exception=exc,
        )
        if perf_summary:
            perf_summary["worker_index"] = worker_index
        raise
    perf_summary = tracer.finish(
        {
            "worker_index": worker_index,
            "gpu_id": gpu_id,
            "bundle_count": len(bundles),
            "result_count": len(results),
        }
    )
    if perf_summary:
        perf_summary["worker_index"] = worker_index
    return {
        "worker_index": worker_index,
        "results": results,
        "attempts": attempts,
        "bundles": bundles,
        "perf_summary": perf_summary,
    }


def _run_bundle_spec_attempt(
    config: RTTruthRunConfig,
    spec: ShardSpec,
    gpu_id: int | None,
    writer: HDF5ResultBundleWriter,
    tracer: PerfTracer,
    *,
    reason: str,
    bundle_path: Path,
) -> dict[str, list[dict[str, object]]]:
    shard_config = _build_shard_run_config(config, spec)
    attempt: dict[str, object] = {
        "shard_id": spec.shard_id or f"{spec.shard_index:03d}",
        "shard_index": spec.shard_index,
        "parent_shard_index": (
            spec.parent_shard_index
            if spec.parent_shard_index is not None
            else spec.shard_index
        ),
        "fallback_level": spec.fallback_level,
        "ue_start": spec.ue_start,
        "ue_count": spec.ue_count,
        "reason": reason or spec.fallback_reason,
        "status": "started",
        "bundle_h5": bundle_path.as_posix(),
        "gpu_id": gpu_id,
        "device_report": _rt_device_report(config),
    }
    try:
        prepared = _run_rt_truth_pipeline_single_impl(
            shard_config,
            tracer,
            start=time.perf_counter(),
            output_dir=shard_config.output_dir,
            logs_dir=shard_config.output_dir / "logs",
            prepare_only=True,
        )
    except Exception as exc:
        retry_error = _classify_retryable_shard_error(exc)
        attempt.update(
            {
                "status": "failed",
                "retry_error": retry_error or "",
                "error": str(exc),
            }
        )
        if not _can_fallback_shard(config, spec, retry_error):
            raise
        _clear_accelerator_caches()
        split_factor = int(
            getattr(
                getattr(config.output_sharding_config, "fallback", None),
                "split_factor",
                2,
            )
        )
        children = _split_shard_spec_for_fallback(
            spec,
            retry_error or "retryable",
            split_factor=split_factor,
        )
        attempt.update(
            {
                "status": "split",
                "children": [child.shard_id for child in children],
            }
        )
        results: list[dict[str, object]] = []
        attempts: list[dict[str, object]] = [attempt]
        for child in children:
            _clear_accelerator_caches()
            outcome = _run_bundle_spec_attempt(
                config,
                child,
                gpu_id,
                writer,
                tracer,
                reason=retry_error or "retryable",
                bundle_path=bundle_path,
            )
            results.extend(outcome["results"])
            attempts.extend(outcome["attempts"])
        return {"results": results, "attempts": attempts}

    if not isinstance(prepared, PreparedShardOutput):
        msg = "prepare_only pipeline must return PreparedShardOutput"
        raise TypeError(msg)
    try:
        with tracer.span("hdf5_bundle_append", shard_id=_shard_spec_id(spec)):
            append_summary = writer.append_result(
                prepared.result,
                shard_spec=spec,
                fragment_id=_shard_spec_id(spec),
            )
    except Exception as exc:
        attempt.update({"status": "failed", "error": str(exc), "retry_error": ""})
        raise
    attempt["status"] = "succeeded"
    return {
        "results": [
            _prepared_bundle_fragment_summary(
                shard_config,
                prepared,
                append_summary,
                bundle_path,
            )
        ],
        "attempts": [attempt],
    }


def _bundle_manifest_summary(
    bundle_path: Path,
    *,
    worker_index: int,
    bundle_index: int,
    planned_specs: list[ShardSpec],
    fragment_results: list[dict[str, object]],
    schema_validated: bool,
) -> dict[str, object]:
    ue_indices: list[int] = []
    for item in fragment_results:
        ue_indices.extend(int(index) for index in item.get("global_ue_indices", []))
    return {
        "bundle_h5": bundle_path.as_posix(),
        "worker_index": int(worker_index),
        "bundle_index": int(bundle_index),
        "planned_shard_indices": [int(spec.shard_index) for spec in planned_specs],
        "fragment_count": len(fragment_results),
        "ue_count": len(ue_indices),
        "global_ue_indices": ue_indices,
        "schema_validated": bool(schema_validated),
    }


def _prepared_bundle_fragment_summary(
    config: RTTruthRunConfig,
    prepared: PreparedShardOutput,
    append_summary: BundleAppendSummary,
    bundle_path: Path,
) -> dict[str, object]:
    spec = config.shard_spec
    if spec is None:
        msg = "bundle fragment summary requires shard_spec"
        raise ValueError(msg)
    shard = prepared.shard_metadata
    tx_indices = (
        shard.global_tx_indices.astype(int).tolist()
        if shard is not None
        else list(append_summary.global_ue_indices)
    )
    rx_indices = (
        shard.global_rx_indices.astype(int).tolist()
        if shard is not None
        else list(range(int(config.max_bs)))
    )
    link = getattr(prepared.result, "link", None)
    tx_role = str(getattr(link, "tx_role", "tx"))
    rx_role = str(getattr(link, "rx_role", "rx"))
    if tx_role == "bs":
        bs_indices = tx_indices
    elif rx_role == "bs":
        bs_indices = rx_indices
    else:
        bs_indices = rx_indices
    ue_indices = [int(index) for index in append_summary.global_ue_indices]
    summary: dict[str, object] = {
        "shard_id": spec.shard_id or f"{spec.shard_index:03d}",
        "shard_index": spec.shard_index,
        "shard_count": spec.shard_count,
        "parent_shard_index": append_summary.parent_shard_index,
        "fallback_level": append_summary.fallback_level,
        "fallback_reason": append_summary.fallback_reason,
        "axis": spec.axis,
        "result_h5": bundle_path.as_posix(),
        "bundle_h5": bundle_path.as_posix(),
        "bundle_fragment_id": append_summary.fragment_id,
        "append_start": append_summary.append_start,
        "append_count": append_summary.append_count,
        "manifest": "",
        "ue_start": spec.ue_start,
        "ue_count": append_summary.append_count,
        "global_rx_start": int(rx_indices[0] if rx_indices else 0),
        "global_rx_count": len(rx_indices),
        "global_rx_indices": rx_indices,
        "global_tx_indices": tx_indices,
        "global_ue_count": len(ue_indices),
        "global_ue_indices": ue_indices,
        "global_bs_indices": bs_indices,
        "raw_cfr_shape": prepared.raw_cfr_shape,
        "internal_cfr_shape": prepared.internal_cfr_shape,
        "path_count": prepared.path_count,
        "observation_snr_db": prepared.observation_snr_db,
    }
    if prepared.batching_stats:
        summary["nr_pusch_batching"] = dict(prepared.batching_stats)
    return summary


def _clear_accelerator_caches() -> None:
    """Release best-effort accelerator caches before retrying a smaller shard."""

    gc.collect()
    try:
        import drjit as dr

        dr.flush_malloc_cache()
        dr.flush_kernel_cache()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _clear_retry_exception_references(exc: BaseException) -> None:
    """Drop traceback references before launching fallback children.

    Retryable shard failures can carry Sionna/Dr.Jit/CUDA arrays in traceback
    frame locals. If fallback children are launched while that exception graph
    is still alive, the outer worker may retain large GPU allocations even after
    cache flushing.
    """

    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        ident = id(current)
        if ident in seen:
            continue
        seen.add(ident)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        tb = current.__traceback__
        while tb is not None:
            try:
                tb.tb_frame.clear()
            except RuntimeError:
                pass
            tb = tb.tb_next
        current.__traceback__ = None
        current.__cause__ = None
        current.__context__ = None


def _classify_retryable_shard_error(exc: BaseException) -> str | None:
    # Inspect exception messages only. Traceback source lines and scene paths
    # (e.g. bedroom.xml) must never turn a data error into a retry or a split.
    seen = set()
    current = exc
    oom = False
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).lower()
        if "jit_var_counter" in message or "exceeds the limit of 2^32" in message:
            return "drjit_array_limit"
        if (
            "out of memory" in message
            or "cuda_error_out_of_memory" in message
            or re.search(r"\boom\b", message)
            or type(current).__name__ == "OutOfMemoryError"
        ):
            oom = True
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return "cuda_oom" if oom else None


def _can_fallback_shard(
    config: RTTruthRunConfig,
    spec: ShardSpec,
    retry_error: str | None,
) -> bool:
    sharding = config.output_sharding_config
    fallback = getattr(sharding, "fallback", None)
    if fallback is None or not bool(getattr(fallback, "enabled", False)):
        return False
    if retry_error not in set(getattr(fallback, "retry_errors", [])):
        return False
    count = _shard_ue_count(spec)
    min_size = int(getattr(fallback, "min_shard_size", 1))
    return count > min_size


def _shard_ue_count(spec: ShardSpec) -> int:
    if spec.ue_indices is not None:
        return len(spec.ue_indices)
    return int(spec.ue_count or 0)


def _split_shard_spec_for_fallback(
    spec: ShardSpec,
    reason: str,
    *,
    split_factor: int = 2,
) -> list[ShardSpec]:
    count = _shard_ue_count(spec)
    if count <= 1:
        return []
    split_factor = max(int(split_factor), 2)
    base = count // split_factor
    remainder = count % split_factor
    sizes = [
        base + (1 if index < remainder else 0)
        for index in range(split_factor)
        if base + (1 if index < remainder else 0) > 0
    ]
    parent_id = _shard_spec_id(spec)
    children: list[ShardSpec] = []
    offset = 0
    for child_index, size in enumerate(sizes):
        if spec.ue_indices is None:
            ue_start = spec.ue_start + offset
            ue_indices = None
        else:
            selected = spec.ue_indices[offset : offset + size]
            ue_start = int(selected[0])
            ue_indices = tuple(int(index) for index in selected)
        children.append(
            replace(
                spec,
                ue_start=ue_start,
                ue_count=size,
                ue_indices=ue_indices,
                shard_id=f"{parent_id}_{child_index:02d}",
                parent_shard_index=(
                    spec.parent_shard_index
                    if spec.parent_shard_index is not None
                    else spec.shard_index
                ),
                fallback_level=spec.fallback_level + 1,
                fallback_reason=reason,
            )
        )
        offset += size
    return children


def _shard_result_summary(config: RTTruthRunConfig, result_path: Path) -> dict[str, object]:
    spec = config.shard_spec
    if spec is None:
        msg = "shard result summary requires shard_spec"
        raise ValueError(msg)
    manifest_path = _shard_manifest_path(config)
    shard_manifest = _read_json_if_exists(manifest_path)
    shard_summary = shard_manifest.get("shard", {})
    rx_indices = [
        int(index)
        for index in shard_summary.get(
            "global_rx_indices",
            list(range(int(config.max_bs))),
        )
    ]
    tx_indices = [
        int(index)
        for index in shard_summary.get(
            "global_tx_indices",
            list(range(spec.ue_start, spec.ue_start + int(spec.ue_count or 0))),
        )
    ]
    ue_indices = [
        int(index)
        for index in shard_summary.get("global_ue_indices", tx_indices)
    ]
    bs_indices = [
        int(index)
        for index in shard_summary.get("global_bs_indices", rx_indices)
    ]
    return {
        "shard_id": spec.shard_id or f"{spec.shard_index:03d}",
        "shard_index": spec.shard_index,
        "shard_count": spec.shard_count,
        "parent_shard_index": (
            spec.parent_shard_index
            if spec.parent_shard_index is not None
            else spec.shard_index
        ),
        "fallback_level": spec.fallback_level,
        "fallback_reason": spec.fallback_reason,
        "axis": str(shard_summary.get("axis", spec.axis)),
        "result_h5": Path(result_path).as_posix(),
        "manifest": manifest_path.as_posix(),
        "ue_start": spec.ue_start,
        "ue_count": int(spec.ue_count or len(tx_indices)),
        "global_rx_start": int(
            shard_summary.get("global_rx_start", rx_indices[0] if rx_indices else 0)
        ),
        "global_rx_count": len(rx_indices),
        "global_rx_indices": rx_indices,
        "global_tx_indices": tx_indices,
        "global_ue_count": len(ue_indices),
        "global_ue_indices": ue_indices,
        "global_bs_indices": bs_indices,
        "nr_pusch_batching": shard_manifest.get("nr_pusch_batching", {}),
    }


def _read_json_if_exists(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_shard_attempts(
    manifest_dir: Path,
    shard_attempts: list[dict[str, object]],
) -> Path | None:
    if not shard_attempts:
        return None
    path = manifest_dir / "shard_attempts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in shard_attempts) + "\n",
        encoding="utf-8",
    )
    return path


def _sharding_fallback_summary(
    sharding: object,
    shard_attempts: list[dict[str, object]],
) -> dict[str, object]:
    fallback = getattr(sharding, "fallback", None)
    split_attempts = [
        item for item in shard_attempts if str(item.get("status", "")) == "split"
    ]
    return {
        "enabled": bool(getattr(fallback, "enabled", False)),
        "min_shard_size": int(getattr(fallback, "min_shard_size", 1)),
        "split_factor": int(getattr(fallback, "split_factor", 2)),
        "retry_errors": list(getattr(fallback, "retry_errors", [])),
        "failure_policy": str(getattr(fallback, "failure_policy", "fail_run")),
        "isolation_mode": str(getattr(fallback, "isolation_mode", "always")),
        "split_count": len(split_attempts),
        "split_shard_ids": [str(item.get("shard_id", "")) for item in split_attempts],
    }


def _sharding_postprocess_summary(sharding: object) -> dict[str, object]:
    postprocess = getattr(sharding, "postprocess", None)
    return {
        "async_write": bool(getattr(postprocess, "async_write", False)),
        "max_pending_writes": int(getattr(postprocess, "max_pending_writes", 16)),
    }


def _gpu_scheduler_manifest_summary(
    sharding: object,
    configured_gpu_ids: list[int],
    runtime: dict[str, object] | None = None,
) -> dict[str, object]:
    scheduler = getattr(sharding, "gpu_scheduler", None)
    summary: dict[str, object] = {
        "enabled": bool(getattr(scheduler, "enabled", False)),
        "free_memory_threshold": float(
            getattr(scheduler, "free_memory_threshold", 0.6)
        ),
        "scan_interval_s": float(getattr(scheduler, "scan_interval_s", 1.0)),
        "wait_timeout_s": float(getattr(scheduler, "wait_timeout_s", 300.0)),
        "cross_scene_pipeline": bool(
            getattr(scheduler, "cross_scene_pipeline", False)
        ),
        "configured_gpu_ids": list(configured_gpu_ids),
    }
    if runtime:
        summary.update(runtime)
    return summary


def _aggregate_shard_performance(
    output_dir: Path,
    shard_results: list[dict[str, object]],
) -> dict[str, object]:
    summaries: list[dict[str, object]] = []
    stage_totals: dict[str, float] = {}
    total_durations: list[float] = []
    for shard in shard_results:
        shard_id = str(shard.get("shard_id", f"{int(shard['shard_index']):03d}"))
        shard_index = int(shard["shard_index"])
        summary_path = output_dir / "logs" / f"perf_summary_shard_{shard_id}.json"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        summaries.append(
            {
                "shard_index": shard_index,
                "summary_path": summary_path.as_posix(),
                "total_duration_s": summary.get("total_duration_s"),
                "stage_totals_s": summary.get("stage_totals_s", {}),
                "hardware_summary": summary.get("hardware_summary", {}),
                "dataset_write_summary": summary.get("dataset_write_summary", {}),
            }
        )
        total_duration = summary.get("total_duration_s")
        if isinstance(total_duration, (int, float)):
            total_durations.append(float(total_duration))
        for name, value in dict(summary.get("stage_totals_s", {})).items():
            stage_totals[str(name)] = stage_totals.get(str(name), 0.0) + float(value)
    hardware = _aggregate_perf_hardware(summaries)
    dataset_writes = _aggregate_perf_dataset_writes(summaries)
    return {
        "enabled": bool(summaries),
        "shard_summaries": summaries,
        "stage_totals_s": stage_totals,
        "max_shard_duration_s": max(total_durations) if total_durations else None,
        "sum_shard_duration_s": sum(total_durations) if total_durations else None,
        "hardware_summary": hardware,
        "dataset_write_summary": dataset_writes,
    }


def _aggregate_bundle_worker_performance(
    perf_summaries: list[dict[str, object]],
) -> dict[str, object]:
    worker_summaries: list[dict[str, object]] = []
    stage_totals: dict[str, float] = {}
    total_durations: list[float] = []
    for summary in perf_summaries:
        worker_summary = {
            "worker_index": summary.get("worker_index"),
            "worker_id": summary.get("worker_id"),
            "summary_path": str(summary.get("summary_path", "")),
            "total_duration_s": summary.get("total_duration_s"),
            "stage_totals_s": summary.get("stage_totals_s", {}),
            "hardware_summary": summary.get("hardware_summary", {}),
            "dataset_write_summary": summary.get("dataset_write_summary", {}),
            "bundle_count": summary.get("bundle_count"),
            "result_count": summary.get("result_count"),
            "logs": summary.get("logs", {}),
        }
        if not worker_summary["summary_path"]:
            logs = summary.get("logs", {})
            if isinstance(logs, dict):
                events_path = str(logs.get("events", ""))
                worker_summary["summary_path"] = events_path.replace(
                    "perf_events",
                    "perf_summary",
                ).replace(".jsonl", ".json")
        worker_summaries.append(worker_summary)
        total_duration = summary.get("total_duration_s")
        if isinstance(total_duration, (int, float)):
            total_durations.append(float(total_duration))
        for name, value in dict(summary.get("stage_totals_s", {})).items():
            stage_totals[str(name)] = stage_totals.get(str(name), 0.0) + float(value)
    return {
        "enabled": bool(worker_summaries),
        "worker_summaries": worker_summaries,
        "stage_totals_s": stage_totals,
        "max_worker_duration_s": max(total_durations) if total_durations else None,
        "sum_worker_duration_s": sum(total_durations) if total_durations else None,
        "hardware_summary": _aggregate_perf_hardware(perf_summaries),
        "dataset_write_summary": _aggregate_perf_dataset_writes(perf_summaries),
    }


def _aggregate_perf_hardware(summaries: list[dict[str, object]]) -> dict[str, object]:
    hardware_items = [
        dict(item.get("hardware_summary", {}))
        for item in summaries
        if isinstance(item.get("hardware_summary"), dict)
    ]
    if not hardware_items:
        return {}
    return {
        "sample_count": sum(int(item.get("sample_count", 0) or 0) for item in hardware_items),
        "gpu_sample_count": sum(
            int(item.get("gpu_sample_count", 0) or 0) for item in hardware_items
        ),
        "peak_rss_mb": _max_optional(item.get("peak_rss_mb") for item in hardware_items),
        "peak_gpu_mem_used_mb": _max_optional(
            item.get("peak_gpu_mem_used_mb") for item in hardware_items
        ),
        "max_gpu_util_percent": _max_optional(
            item.get("max_gpu_util_percent") for item in hardware_items
        ),
        "mean_gpu_util_percent": _mean_optional(
            item.get("mean_gpu_util_percent") for item in hardware_items
        ),
    }


def _aggregate_perf_dataset_writes(
    summaries: list[dict[str, object]],
) -> dict[str, object]:
    items = [
        dict(item.get("dataset_write_summary", {}))
        for item in summaries
        if isinstance(item.get("dataset_write_summary"), dict)
    ]
    if not items:
        return {}
    total_raw = sum(int(item.get("total_raw_bytes", 0) or 0) for item in items)
    storage_values = [
        int(item.get("total_storage_bytes", 0) or 0)
        for item in items
        if item.get("total_storage_bytes") is not None
    ]
    total_storage = sum(storage_values)
    return {
        "dataset_count": sum(int(item.get("dataset_count", 0) or 0) for item in items),
        "total_raw_bytes": total_raw,
        "total_storage_bytes": total_storage if storage_values else None,
        "storage_to_raw_ratio": (
            float(total_storage) / float(total_raw)
            if total_raw > 0 and storage_values
            else None
        ),
        "raw_to_storage_ratio": (
            float(total_raw) / float(total_storage)
            if total_storage > 0 and storage_values
            else None
        ),
    }


def _max_optional(values: object) -> float | None:
    finite: list[float] = []
    for value in values:
        if isinstance(value, (int, float)):
            finite.append(float(value))
    return max(finite) if finite else None


def _mean_optional(values: object) -> float | None:
    finite: list[float] = []
    for value in values:
        if isinstance(value, (int, float)):
            finite.append(float(value))
    return sum(finite) / len(finite) if finite else None


def _build_shard_metadata(
    config: RTTruthRunConfig,
    role_topology: RoleTopology,
    mapping: LinkRoleMapping,
) -> ShardMetadata | None:
    spec = config.shard_spec
    if spec is None:
        return None
    tx_indices, rx_indices = resolved_global_indices(role_topology, mapping)
    return ShardMetadata.from_spec(
        spec,
        global_rx_indices=rx_indices,
        global_tx_indices=tx_indices,
    )


def _manifest_shard_summary(shard: ShardMetadata) -> dict[str, object]:
    return {
        "shard_index": int(shard.shard_index),
        "shard_count": int(shard.shard_count),
        "axis": shard.axis,
        "global_rx_start": int(shard.global_rx_start),
        "global_rx_indices": shard.global_rx_indices.astype(int).tolist(),
        "global_tx_indices": shard.global_tx_indices.astype(int).tolist(),
    }


def _build_device_state(
    config: RTTruthRunConfig,
    topology: Topology,
    mapping: LinkRoleMapping,
    tx_orientation_rad_scene: np.ndarray | None = None,
    rx_orientation_rad_scene: np.ndarray | None = None,
) -> DeviceState:
    num_snap = max(config.num_time_steps, 1)
    tx_velocity, rx_velocity = _resolve_tx_rx_values(
        config.bs_velocity_mps,
        config.ue_velocity_mps,
        mapping,
    )
    v_tx = np.array(tx_velocity, dtype=np.float32)
    v_rx = np.array(rx_velocity, dtype=np.float32)
    tx_v = np.tile(v_tx.reshape(1, 1, 3), (num_snap, topology.num_tx, 1))
    rx_v = np.tile(v_rx.reshape(1, 1, 3), (num_snap, topology.num_rx, 1))

    if tx_orientation_rad_scene is not None:
        tx_orient = tx_orientation_rad_scene.reshape(1, topology.num_tx, 3)
        tx_o = np.tile(tx_orient, (num_snap, 1, 1)).astype(np.float32, copy=False)
    else:
        tx_orientation, _rx_orientation = _resolve_tx_rx_values(
            config.bs_orientation_rad,
            config.ue_orientation_rad,
            mapping,
        )
        tx_orient = np.array(tx_orientation, dtype=np.float32).reshape(1, 1, 3)
        tx_o = np.tile(tx_orient, (num_snap, topology.num_tx, 1))

    if rx_orientation_rad_scene is not None:
        rx_orient = rx_orientation_rad_scene.reshape(1, topology.num_rx, 3)
        rx_o = np.tile(rx_orient, (num_snap, 1, 1)).astype(np.float32, copy=False)
    else:
        _tx_orientation, rx_orientation = _resolve_tx_rx_values(
            config.bs_orientation_rad,
            config.ue_orientation_rad,
            mapping,
        )
        rx_orient = np.array(rx_orientation, dtype=np.float32).reshape(1, 1, 3)
        rx_o = np.tile(rx_orient, (num_snap, topology.num_rx, 1))

    return DeviceState(
        tx_velocity_mps=tx_v,
        rx_velocity_mps=rx_v,
        tx_orientation_rad=tx_o,
        rx_orientation_rad=rx_o,
    )


def _resolve_tx_rx_values(
    bs_value,
    ue_value,
    mapping: LinkRoleMapping,
):
    return resolve_role_pair(bs_value=bs_value, ue_value=ue_value, mapping=mapping)


def _build_resolved_antenna(
    config: RTTruthRunConfig,
    mapping: LinkRoleMapping,
) -> AntennaSpec:
    (tx_rows, rx_rows) = _resolve_tx_rx_values(
        config.bs_num_rows,
        config.ue_num_rows,
        mapping,
    )
    (tx_cols, rx_cols) = _resolve_tx_rx_values(
        config.bs_num_cols,
        config.ue_num_cols,
        mapping,
    )
    (tx_pol, rx_pol) = _resolve_tx_rx_values(
        config.bs_polarization,
        config.ue_polarization,
        mapping,
    )
    (tx_spacing, rx_spacing) = _resolve_tx_rx_values(
        config.bs_spacing_lambda,
        config.ue_spacing_lambda,
        mapping,
    )
    (tx_pattern, rx_pattern) = _resolve_tx_rx_values(
        config.bs_pattern,
        config.ue_pattern,
        mapping,
    )
    (tx_orientation_mode, rx_orientation_mode) = _resolve_tx_rx_values(
        config.bs_orientation_mode,
        config.ue_orientation_mode,
        mapping,
    )
    (tx_orientation, rx_orientation) = _resolve_tx_rx_values(
        config.bs_orientation_rad,
        config.ue_orientation_rad,
        mapping,
    )
    return AntennaSpec(
        tx_array_type="single" if tx_rows * tx_cols == 1 else "planar",
        rx_array_type="single" if rx_rows * rx_cols == 1 else "planar",
        tx_num_rows=int(tx_rows),
        tx_num_cols=int(tx_cols),
        rx_num_rows=int(rx_rows),
        rx_num_cols=int(rx_cols),
        tx_polarization=str(tx_pol),
        rx_polarization=str(rx_pol),
        tx_spacing_lambda=tuple(float(v) for v in tx_spacing),
        rx_spacing_lambda=tuple(float(v) for v in rx_spacing),
        tx_pattern=str(tx_pattern),
        rx_pattern=str(rx_pattern),
        tx_orientation_mode=str(tx_orientation_mode),
        tx_orientation_rad=tuple(float(v) for v in tx_orientation),
        rx_orientation_mode=str(rx_orientation_mode),
        rx_orientation_rad=tuple(float(v) for v in rx_orientation),
        synthetic_array=bool(config.synthetic_array),
    )


def _build_motion_spec(config: RTTruthRunConfig) -> MotionSpec | None:
    if config.num_time_steps <= 1 and config.sampling_frequency_hz <= 0:
        return None
    return MotionSpec.doppler_synthetic(
        num_time_steps=max(config.num_time_steps, 1),
        sampling_frequency_hz=config.sampling_frequency_hz or 1.0,
    )


def _attach_phy_array_outputs(
    phy_extra: dict,
    derived,
    config,
    truth_cfr: np.ndarray,
    cfr_est: np.ndarray | None,
    *,
    rx_orientation_rad: np.ndarray | None = None,
) -> None:
    waveform_extras = phy_extra.get("waveform_extras") or {}
    rx_grid = waveform_extras.get("rx_grid")
    if rx_grid is None:
        return
    from sionna_measurement_sim.phy.nr_pusch_observation import (
        build_array_outputs_from_waveform,
    )
    from sionna_measurement_sim.phy.spatial_spectrum import (
        project_cfr_to_ul_receiver_samples,
    )

    rx_grid = np.asarray(rx_grid)
    num_snap = rx_grid.shape[0]
    aoa_2d = np.stack(
        (
            derived.first_path_aoa_zenith_rad,
            derived.first_path_aoa_azimuth_rad,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)
    aoa = np.broadcast_to(aoa_2d[np.newaxis, ...], (num_snap, *aoa_2d.shape))
    resolved_antenna = _build_resolved_antenna(
        config,
        resolve_link_roles(config.link_config.phy_link_direction),
    )
    phy_extra["array_outputs"] = build_array_outputs_from_waveform(
        rx_grid,
        aoa_label_rad=aoa,
        spectrum_config=config.spectrum_config,
        rx_num_rows=resolved_antenna.rx_num_rows,
        rx_num_cols=resolved_antenna.rx_num_cols,
        rx_spacing_lambda=tuple(float(v) for v in resolved_antenna.rx_spacing_lambda),
        rx_orientation_rad=rx_orientation_rad,
        truth_spectrum_samples=project_cfr_to_ul_receiver_samples(truth_cfr),
        cfr_est_spectrum_samples=(
            project_cfr_to_ul_receiver_samples(cfr_est) if cfr_est is not None else None
        ),
    )


def _build_truth_array_outputs(
    config,
    derived,
    truth_cfr: np.ndarray,
    *,
    rx_orientation_rad: np.ndarray | None = None,
) -> dict:
    from sionna_measurement_sim.phy.spatial_spectrum import (
        build_angle_grid_rad,
        build_aoa_heatmap_label,
        build_bartlett_spectrum,
        project_cfr_to_ul_receiver_samples,
    )

    samples = project_cfr_to_ul_receiver_samples(truth_cfr)
    link_shape = samples.shape[:3]
    aoa_2d = np.stack(
        (
            derived.first_path_aoa_zenith_rad,
            derived.first_path_aoa_azimuth_rad,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)
    aoa = np.broadcast_to(aoa_2d[np.newaxis, ...], (link_shape[0], *aoa_2d.shape))
    angle_grid = build_angle_grid_rad(config.spectrum_config)
    labels, heatmap = build_aoa_heatmap_label(aoa, angle_grid, link_shape)
    outputs: dict[str, object] = {
        "aoa_label_rad": labels,
        "aoa_heatmap_label": heatmap,
        "angle_grid_rad": angle_grid,
        "spectrum_policy": config.spectrum_config.policy,
    }
    resolved_antenna = _build_resolved_antenna(
        config,
        resolve_link_roles(config.link_config.phy_link_direction),
    )
    outputs["spatial_spectrum_truth"] = build_bartlett_spectrum(
        samples,
        rx_num_rows=resolved_antenna.rx_num_rows,
        rx_num_cols=resolved_antenna.rx_num_cols,
        rx_spacing_lambda=tuple(float(v) for v in resolved_antenna.rx_spacing_lambda),
        rx_orientation_rad=rx_orientation_rad,
        config=config.spectrum_config,
    )
    return outputs


def _build_cfr_est_array_outputs(
    config,
    derived,
    cfr_est: np.ndarray,
    *,
    rx_orientation_rad: np.ndarray | None = None,
) -> dict:
    from sionna_measurement_sim.phy.spatial_spectrum import (
        build_angle_grid_rad,
        build_aoa_heatmap_label,
        build_bartlett_spectrum,
        project_cfr_to_ul_receiver_samples,
    )

    samples = project_cfr_to_ul_receiver_samples(cfr_est)
    link_shape = samples.shape[:3]
    aoa_2d = np.stack(
        (
            derived.first_path_aoa_zenith_rad,
            derived.first_path_aoa_azimuth_rad,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)
    aoa = np.broadcast_to(aoa_2d[np.newaxis, ...], (link_shape[0], *aoa_2d.shape))
    angle_grid = build_angle_grid_rad(config.spectrum_config)
    labels, heatmap = build_aoa_heatmap_label(aoa, angle_grid, link_shape)
    outputs: dict[str, object] = {
        "aoa_label_rad": labels,
        "aoa_heatmap_label": heatmap,
        "angle_grid_rad": angle_grid,
        "spectrum_policy": config.spectrum_config.policy,
    }
    resolved_antenna = _build_resolved_antenna(
        config,
        resolve_link_roles(config.link_config.phy_link_direction),
    )
    outputs["spatial_spectrum_cfr_est"] = build_bartlett_spectrum(
        samples,
        rx_num_rows=resolved_antenna.rx_num_rows,
        rx_num_cols=resolved_antenna.rx_num_cols,
        rx_spacing_lambda=tuple(float(v) for v in resolved_antenna.rx_spacing_lambda),
        rx_orientation_rad=rx_orientation_rad,
        config=config.spectrum_config,
    )
    return outputs


def _config_snapshot(config: RTTruthRunConfig) -> dict[str, object]:
    return {
        "label_file": config.label_file.as_posix(),
        "scene_file": config.scene_file.as_posix(),
        "scene_id": config.scene_id or config.scene_file.stem,
        "map_id": config.map_id,
        "center_frequency_hz": config.center_frequency_hz,
        "bandwidth_hz": config.bandwidth_hz,
        "num_subcarriers": config.num_subcarriers,
        "output_profile": config.output_profile,
        "output_products": list(
            config.output_plan.products
            if config.output_plan is not None
            else config.output_products or ()
        ),
        "device": config.device,
        "require_gpu": config.require_gpu,
        "torch_deterministic": config.torch_deterministic,
        "max_depth": config.max_depth,
        "los": config.los,
        "specular_reflection": config.specular_reflection,
        "diffuse_reflection": config.diffuse_reflection,
        "refraction": config.refraction,
        "diffraction": config.diffraction,
        "synthetic_array": config.synthetic_array,
        "normalize_cfr": config.normalize_cfr,
        "normalize_delays": config.normalize_delays,
        "merge_shapes": config.merge_shapes,
        "bs_num_rows": config.bs_num_rows,
        "bs_num_cols": config.bs_num_cols,
        "ue_num_rows": config.ue_num_rows,
        "ue_num_cols": config.ue_num_cols,
        "bs_spacing_lambda": list(config.bs_spacing_lambda),
        "ue_spacing_lambda": list(config.ue_spacing_lambda),
        "visualization": {
            "enabled": config.visualization_config.enabled,
            "output_dir": config.visualization_config.output_dir,
            "sample_policy": config.visualization_config.sample_policy,
            "random_seed": config.visualization_config.random_seed,
            "max_bs": config.visualization_config.max_bs,
            "sample_ue_count": config.visualization_config.sample_ue_count,
            "max_ue": config.visualization_config.max_ue,
            "dpi": config.visualization_config.dpi,
            "format": config.visualization_config.format,
            "plots": list(config.visualization_config.plots),
            "radio_map_mode": config.visualization_config.radio_map_mode,
            "radio_map_grid_resolution_m": (
                config.visualization_config.radio_map_grid_resolution_m
            ),
            "radio_map_show_samples": config.visualization_config.radio_map_show_samples,
        },
        "spectrum_config": {
            "enabled": config.spectrum_config.enabled,
            "sources": list(config.spectrum_config.sources),
            "method": config.spectrum_config.method,
            "zenith_bins": config.spectrum_config.zenith_bins,
            "azimuth_bins": config.spectrum_config.azimuth_bins,
            "zenith_min_rad": config.spectrum_config.zenith_min_rad,
            "zenith_max_rad": config.spectrum_config.zenith_max_rad,
            "azimuth_min_rad": config.spectrum_config.azimuth_min_rad,
            "azimuth_max_rad": config.spectrum_config.azimuth_max_rad,
            "normalize": config.spectrum_config.normalize,
            "aggregate_subcarriers": config.spectrum_config.aggregate_subcarriers,
            "aggregate_symbols": config.spectrum_config.aggregate_symbols,
            "link_chunk_size": config.spectrum_config.link_chunk_size,
        },
        "bs_pattern": config.bs_pattern,
        "ue_pattern": config.ue_pattern,
        "bs_polarization": config.bs_polarization,
        "ue_polarization": config.ue_polarization,
        "bs_orientation_mode": config.bs_orientation_mode,
        "bs_orientation_rad": list(config.bs_orientation_rad),
        "ue_orientation_mode": config.ue_orientation_mode,
        "ue_orientation_rad": list(config.ue_orientation_rad),
        "num_time_steps": config.num_time_steps,
        "sampling_frequency_hz": config.sampling_frequency_hz,
        "bs_velocity_mps": list(config.bs_velocity_mps),
        "ue_velocity_mps": list(config.ue_velocity_mps),
        "seed": config.seed,
        "max_bs": config.max_bs,
        "max_ue": config.max_ue,
        "ebno_db": config.ebno_db,
        "observation_snr_db": config.observation_snr_db,
        "observation_seed": config.observation_seed,
        "phy_standard": config.phy_standard,
        "tx_power_dbm": config.tx_power_dbm,
        "power_config": _power_config_snapshot(config.power_config),
        "iq_config": _plain_config_snapshot(config.iq_config),
        "noncooperative": _plain_config_snapshot(config.noncooperative_config),
        "srs_config": _srs_config_snapshot(config.srs_config),
        "ranging": _ranging_config_snapshot(config.ranging_config),
        "link_config": {
            "duplex_mode": config.link_config.duplex_mode,
            "phy_link_direction": config.link_config.phy_link_direction,
            "tx_role": config.link_config.tx_role,
            "rx_role": config.link_config.rx_role,
        },
        "mimo_mode": config.mimo_mode,
        "channel_backend": config.channel_backend,
        "mimo_detector": config.mimo_detector,
        "channel_estimator": config.channel_estimator,
        "receiver_failure_policy": config.receiver_failure_policy,
        "su_mimo_link_batch_size": config.su_mimo_link_batch_size,
        "hdf5_compression": config.hdf5_compression,
        "hdf5_gzip_level": config.hdf5_gzip_level,
        "debug": {
            "enabled": bool(getattr(config.debug_config, "enabled", False)),
            "hardware_interval_s": float(
                getattr(config.debug_config, "hardware_interval_s", 1.0)
            ),
            "link_log_interval": int(
                getattr(config.debug_config, "link_log_interval", 250)
            ),
            "torch_synchronize": bool(
                getattr(config.debug_config, "torch_synchronize", True)
            ),
            "write_hardware_samples": bool(
                getattr(config.debug_config, "write_hardware_samples", True)
            ),
        },
        "sharding": {
            "enabled": bool(getattr(config.output_sharding_config, "enabled", False)),
            "axis": str(getattr(config.output_sharding_config, "axis", "ue")),
            "shard_size": int(
                getattr(config.output_sharding_config, "shard_size", config.max_ue)
            ),
            "filename_pattern": str(
                getattr(
                    config.output_sharding_config,
                    "filename_pattern",
                    "result_{shard_index:03d}.h5",
                )
            ),
            "results_dir": str(
                getattr(config.output_sharding_config, "results_dir", "results")
            ),
            "manifest_dir": str(
                getattr(config.output_sharding_config, "manifest_dir", "manifest")
            ),
            "parallel_workers": int(
                getattr(config.output_sharding_config, "parallel_workers", 1)
            ),
            "recycle_workers": bool(
                getattr(config.output_sharding_config, "recycle_workers", False)
            ),
            "gpu_ids": [
                int(gpu_id)
                for gpu_id in getattr(config.output_sharding_config, "gpu_ids", [])
            ],
            "visualization_mode": str(
                getattr(config.output_sharding_config, "visualization_mode", "first_shard")
            ),
            "fallback": {
                "enabled": bool(
                    getattr(
                        getattr(config.output_sharding_config, "fallback", None),
                        "enabled",
                        False,
                    )
                ),
                "min_shard_size": int(
                    getattr(
                        getattr(config.output_sharding_config, "fallback", None),
                        "min_shard_size",
                        1,
                    )
                ),
                "split_factor": int(
                    getattr(
                        getattr(config.output_sharding_config, "fallback", None),
                        "split_factor",
                        2,
                    )
                ),
                "retry_errors": list(
                    getattr(
                        getattr(config.output_sharding_config, "fallback", None),
                        "retry_errors",
                        [],
                    )
                ),
                "failure_policy": str(
                    getattr(
                        getattr(config.output_sharding_config, "fallback", None),
                        "failure_policy",
                        "fail_run",
                    )
                ),
                "isolation_mode": str(
                    getattr(
                        getattr(config.output_sharding_config, "fallback", None),
                        "isolation_mode",
                        "always",
                    )
                ),
            },
            "postprocess": {
                "async_write": bool(
                    getattr(
                        getattr(config.output_sharding_config, "postprocess", None),
                        "async_write",
                        False,
                    )
                ),
                "max_pending_writes": int(
                    getattr(
                        getattr(config.output_sharding_config, "postprocess", None),
                        "max_pending_writes",
                        16,
                    )
                ),
            },
            "bundle": {
                "enabled": bool(
                    getattr(
                        getattr(config.output_sharding_config, "bundle", None),
                        "enabled",
                        False,
                    )
                ),
                "max_planned_shards_per_bundle": int(
                    getattr(
                        getattr(config.output_sharding_config, "bundle", None),
                        "max_planned_shards_per_bundle",
                        10,
                    )
                ),
                "bundles_dir": str(
                    getattr(
                        getattr(config.output_sharding_config, "bundle", None),
                        "bundles_dir",
                        "bundles",
                    )
                ),
                "filename_pattern": str(
                    getattr(
                        getattr(config.output_sharding_config, "bundle", None),
                        "filename_pattern",
                        "bundle_worker{worker_index:03d}_{bundle_index:03d}.h5",
                    )
                ),
                "validate_schema": bool(
                    getattr(
                        getattr(config.output_sharding_config, "bundle", None),
                        "validate_schema",
                        True,
                    )
                ),
            },
            "gpu_scheduler": _gpu_scheduler_manifest_summary(
                config.output_sharding_config,
                [
                    int(gpu_id)
                    for gpu_id in getattr(config.output_sharding_config, "gpu_ids", [])
                ],
            ),
        },
    }


def _input_dataset_id(label_file: Path) -> str:
    label_dir = label_file.parent
    if label_dir.name == "label":
        return label_dir.parent.as_posix()
    return label_dir.as_posix()


def _plain_config_snapshot(config: Any | None) -> dict[str, object]:
    if config is None:
        return {}
    if hasattr(config, "model_dump"):
        return dict(config.model_dump(mode="json"))
    if hasattr(config, "__dict__"):
        snapshot: dict[str, object] = {}
        for key, value in vars(config).items():
            if hasattr(value, "model_dump"):
                snapshot[key] = dict(value.model_dump(mode="json"))
            elif hasattr(value, "__dict__"):
                snapshot[key] = dict(vars(value))
            else:
                snapshot[key] = value
        return snapshot
    return {}


def _ranging_config_snapshot(config: RangingConfig) -> dict[str, object]:
    return {
        "enabled": config.enabled,
        "source": config.source,
        "estimators": list(config.estimators),
        "default_estimator": config.default_estimator,
        "write_rtt_equivalent": config.write_rtt_equivalent,
        "pdp_peak": {
            "oversampling_factor": config.pdp_peak.oversampling_factor,
            "window": config.pdp_peak.window,
            "peak_policy": config.pdp_peak.peak_policy,
            "relative_threshold_db": config.pdp_peak.relative_threshold_db,
            "min_peak_snr_db": config.pdp_peak.min_peak_snr_db,
            "interpolation": config.pdp_peak.interpolation,
            "max_delay_s": config.pdp_peak.max_delay_s,
        },
        "phase_slope": {
            "unwrap": config.phase_slope.unwrap,
            "aggregate": config.phase_slope.aggregate,
            "min_mean_power": config.phase_slope.min_mean_power,
        },
    }


def _power_config_snapshot(config: Any | None) -> dict[str, object]:
    if config is None:
        return {
            "reference_tx_power_dbm": 0.0,
            "apply_tx_power_to_grid": True,
            "noise_mode": "relative_snr",
            "thermal_noise": {
                "temperature_k": 290.0,
                "noise_figure_db": 7.0,
                "bandwidth_hz": None,
            },
            "uplink_control": {
                "enabled": False,
                "serving_rx_policy": "strongest_path",
                "open_loop_enabled": True,
                "p0_dbm": 0.0,
                "alpha": 0.8,
                "closed_loop_enabled": False,
                "tpc_offset_db": 0.0,
                "accumulation_db": 0.0,
                "min_tx_power_dbm": -40.0,
                "max_tx_power_dbm": 23.0,
            },
        }
    if hasattr(config, "model_dump"):
        return dict(config.model_dump())
    if hasattr(config, "__dict__"):
        snapshot: dict[str, object] = {}
        for key, value in vars(config).items():
            if hasattr(value, "model_dump"):
                snapshot[key] = dict(value.model_dump())
            elif hasattr(value, "__dict__"):
                snapshot[key] = dict(vars(value))
            else:
                snapshot[key] = value
        return snapshot
    return {}


def _srs_config_snapshot(config: Any | None) -> dict[str, object]:
    if config is None:
        return {}
    if hasattr(config, "model_dump"):
        return dict(config.model_dump())
    fields = (
        "slot_length_symbols",
        "start_symbol",
        "num_srs_symbols",
        "comb_size",
        "comb_offset",
        "bwp_start_prb",
        "bwp_num_prb",
        "trigger_mode",
        "periodicity_slots",
        "slot_offset",
        "slot_number",
        "sequence_type",
        "sequence_id",
        "group_hopping",
        "sequence_hopping",
        "cyclic_shift_multiplexing",
        "cyclic_shift_indices",
        "hopping",
        "ports",
        "power_control",
        "multiuser",
    )
    snapshot: dict[str, object] = {}
    for field_name in fields:
        if not hasattr(config, field_name):
            continue
        value = getattr(config, field_name)
        if hasattr(value, "model_dump"):
            snapshot[field_name] = dict(value.model_dump())
        elif hasattr(value, "__dict__"):
            snapshot[field_name] = dict(vars(value))
        else:
            snapshot[field_name] = value
    return snapshot


def _manifest_ranging_summary(ranging: object) -> dict[str, object]:
    summary = {"default_estimator": str(ranging.default_estimator)}
    for name in ("pdp_peak", "phase_slope"):
        result = getattr(ranging, name, None)
        if result is None:
            continue
        success = np.asarray(result.detection_success, dtype=np.bool_)
        abs_error = np.abs(np.asarray(result.range_error_m, dtype=np.float32))
        finite_error = np.isfinite(abs_error) & success
        summary[name] = {
            "finite_rate": float(np.mean(finite_error)) if finite_error.size else 0.0,
            "mean_abs_range_error_m": (
                float(np.mean(abs_error[finite_error])) if np.any(finite_error) else float("nan")
            ),
            "median_abs_range_error_m": (
                float(np.median(abs_error[finite_error])) if np.any(finite_error) else float("nan")
            ),
        }
    return summary


def _manifest_visualization_summary(summary: dict[str, object]) -> dict[str, object]:
    return {
        "enabled": True,
        "output_dir": summary["output_dir"],
        "index_path": summary["index_path"],
        "selected_bs_indices": summary["selected_bs_indices"],
        "selected_ue_indices": summary["selected_ue_indices"],
        "generated_files": summary["generated_files"],
        "skipped_plots": summary["skipped_plots"],
    }

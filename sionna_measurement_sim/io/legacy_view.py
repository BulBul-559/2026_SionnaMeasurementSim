"""Read-only projections of historical H5 files. Never produce stage references.

CFR and CIR use [snapshot,link,rx_ant,tx_ant,k/path] in the returned arrays.
Estimates use [observation,rx_ant,tx_ant,k]. Other products retain their
source axes. These are inspection views, not certified receiver inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.domain.constants import (
    FULL_CONTRACT_NAME,
    IQ_LINK_LIBRARY_CONTRACT_NAME,
    RT_LABELS_CONTRACT_NAME,
)
from sionna_measurement_sim.domain.derived import DerivedLabels
from sionna_measurement_sim.domain.path import PathTable
from sionna_measurement_sim.domain.results import RTCompactLinkLabels
from sionna_measurement_sim.io.h5_access import open_h5_read

_SCENE_CFR = "sionna_cfr_scene_dataset"
_SCENE_LABELS = "sionna_rt_label_scene_dataset"
_PROFILES = {
    (FULL_CONTRACT_NAME, "2.3.0"): "full",
    (RT_LABELS_CONTRACT_NAME, "2.3.0"): "rt_labels_only",
    (IQ_LINK_LIBRARY_CONTRACT_NAME, "2.3.0"): "iq_link_library",
    (_SCENE_CFR, "0.2.0"): "scene_cfr",
    (_SCENE_LABELS, "0.1.0"): "scene_labels",
}
_AXES = {
    "axes/frequencies_hz": "frequency/frequencies_hz",
    "axes/carrier_hz": "frequency/center_frequency_hz",
    "axes/bandwidth_hz": "frequency/bandwidth_hz",
}
_CIR = {
    f"channel/cir/{name}": f"channel/truth/cir_{name}"
    for name in ("coefficients", "delays_s", "valid")
}


class LegacyCapabilityError(ValueError):
    """The archive does not establish a requested capability."""


def _dataset(h5: h5py.File, key: str) -> h5py.Dataset | None:
    """Disallow links that smuggle excluded data or redirect to another file."""
    group = h5
    for part in key.split("/"):
        if not isinstance(group, h5py.Group):
            raise ValueError(f"Unexpected dataset in {key}")
        link = group.get(part, getlink=True)
        if link is None:
            return None
        if not isinstance(link, h5py.HardLink):
            raise ValueError(f"Indirect H5 link: {key}")
        group = group[part]
        if h5py.h5o.get_info(group.id).rc != 1:
            raise ValueError(f"Aliased H5 object: {key}")
    if not isinstance(group, h5py.Dataset) or group.is_virtual or group.external:
        raise ValueError(f"Expected local H5 dataset: {key}")
    return group


def _string(h5: h5py.File, name: str) -> str:
    ds = _dataset(h5, name)
    return ds.asstr()[()] if ds is not None else ""


def _truth_fields(h5: h5py.File, profile: str) -> dict[str, str]:
    if profile == "iq_link_library":
        raise LegacyCapabilityError("IQ library has no propagation truth")
    fields = {
        "links/direction": "link/phy_link_direction",
        "links/scene_id": "scene/scene_id",
        **{f"labels/{k}": f"labels/link/{k}" for k in RTCompactLinkLabels.__dataclass_fields__},
    }
    if profile in {"scene_cfr", "scene_labels"}:
        fields.update({
            "links/link_id": "link_id", "links/tx_id": "tx_id", "links/rx_id": "rx_id",
            "quality/legacy_valid": "valid_mask",
        })
        if profile == "scene_cfr":
            fields.update({
                "channel/cfr": "cfr", "devices/tx_positions_m": "tx_pos",
                "devices/rx_positions_m": "rx_pos", "quality/mean_cfr_power_db": "csi_power_db",
            })
        return fields
    fields.update({f"derived/{k}": f"derived/{k}" for k in DerivedLabels.__dataclass_fields__})
    fields.update({
        "axes/time_s": "motion/timestamp_s",
        "links/tx_id": "shard/global_tx_indices", "links/rx_id": "shard/global_rx_indices",
        "devices/tx_positions_m": "topology/tx_positions_m",
        "devices/rx_positions_m": "topology/rx_positions_m",
        "devices/tx_orientation_rad": "devices/tx_orientation_rad",
        "devices/rx_orientation_rad": "devices/rx_orientation_rad",
    })
    if profile == "full":
        fields.update({
            "channel/cfr": "channel/truth/cfr",
            # In 2.3 full output this is a first-frame response flag. A
            # destructive sum can vanish even when several paths exist.
            "quality/legacy_nonzero": "channel/truth/has_geometric_signal",
            "quality/geometric_exists": "channel/truth/geometric_path_count",
            "quality/legacy_path_power_db": "channel/truth/path_power_db",
            "quality/path_count": "channel/truth/geometric_path_count",
            "quality/los_exists": "channel/truth/los_exists",
            "quality/nlos_exists": "channel/truth/nlos_exists",
            "array/aoa_label_rad": "array/aoa_label_rad",
            "array/spatial_spectrum_truth": "array/spatial_spectrum_truth",
            **{f"paths/{k}": f"paths/full/{k}" for k in PathTable.__dataclass_fields__},
        })
        cir = [_dataset(h5, k) for k in _CIR.values()]
        if all(ds is not None for ds in cir):
            if len({ds.shape for ds in cir}) != 1 or cir[0].ndim != 6 or cir[2].dtype.kind != "b":
                raise ValueError("Inconsistent legacy CIR axes or mask")
            fields.update(_CIR)
    return fields


def _obs_fields(h5: h5py.File, profile: str) -> dict[str, str]:
    if profile not in {"full", "iq_link_library"}:
        raise LegacyCapabilityError(f"{profile} has no observation products")
    fields = {
        f"signal/{name}": f"iq/link/{name}"
        for name in ("frequency_clean", "time_clean")
    }
    fields.update({
        f"signal/{name}": f"iq/{name}"
        for name in ("sample_rate_hz", "fft_size", "cp_length", "num_ofdm_symbols")
    })
    if profile == "iq_link_library":
        return fields
    fields.update({
        "signal/time_observed": "iq/link/time_observed",
        "signal/frequency_observed": "iq/link/frequency_observed",
        "signal/rx_grid_shared": "multiuser/rx_grid_shared",
        "signal/rx_time_observed": "iq/noncooperative/rx_time_observed",
        "signal/rssi_dbm": "observation/rssi_dbm",
        "status/decoding": "observation/decode_completed",
    })
    available = _dataset(h5, "observation/detection_available")
    if available is not None and (available.shape != () or available.dtype.kind != "b"):
        raise ValueError("Invalid historical detection availability")
    # Earlier 2.3 files predate this marker and record their detector directly.
    if available is None or bool(available[()]):
        fields["status/detection"] = "observation/detection_success"
    # Old PUSCH LS could silently substitute H_true. Require the newer explicit
    # failure bookkeeping. Never expose perfect CSI or ambiguous fallback values.
    estimator = _string(h5, "receiver/estimator_type")
    if estimator not in {"ls", "srs_ls", "pusch_ls"}:
        return fields
    pusch = estimator == "pusch_ls" or _string(h5, "receiver/receiver_type") == "pusch_receiver"
    failure = _dataset(h5, "observation/failure_code")
    if pusch and failure is None:
        return fields
    mask = _dataset(h5, "observation/estimation_success")
    estimate = _dataset(h5, "observation/cfr_est")
    if mask is None or estimate is None:
        return fields
    if mask.dtype.kind != "b" or estimate.ndim != 6 or mask.shape != estimate.shape[:3]:
        raise ValueError("Inconsistent historical estimator mask")
    fields["status/estimation_success"] = "observation/estimation_success"
    if pusch and (
        failure.shape != mask.shape or failure.dtype.kind != "u"
        or not np.array_equal((failure[()] & 1) == 0, mask[()])
    ):
        raise ValueError("Inconsistent PUSCH failure indicator")
    if mask[()].all():
        fields["estimates/cfr"] = "observation/cfr_est"
        fields["estimates/cfr_resource"] = "observation/cfr_est_resource"
        fields["estimates/spatial_spectrum"] = "array/spatial_spectrum_cfr_est"
        for method in ("pdp_peak", "phase_slope"):
            for name in ("toa_est_s", "one_way_range_est_m", "detection_success"):
                fields[f"estimates/{method}/{name}"] = f"ranging/{method}/{name}"
    return fields


def _mapping(h5: h5py.File, kind: str) -> tuple[str, dict[str, str]]:
    pair = _string(h5, "meta/contract_name"), _string(h5, "meta/schema_version")
    if pair not in _PROFILES:
        raise LegacyCapabilityError(f"Unsupported historical H5 contract/version {pair}")
    profile = _PROFILES[pair]
    if not profile.startswith("scene_") and _string(h5, "meta/output_profile") != profile:
        raise ValueError("Historical H5 profile does not match contract")
    fields = (_truth_fields if kind == "truth" else _obs_fields)(h5, profile)
    available = {k: v for k, v in fields.items() if _dataset(h5, v) is not None}
    if not available or (
        kind == "truth"
        and not any(k.startswith(("channel/", "paths/", "labels/", "derived/", "array/"))
                    for k in available)
    ):
        raise LegacyCapabilityError(f"No {kind} fields in {profile}")
    available.update({k: v for k, v in _AXES.items() if _dataset(h5, v) is not None})
    return profile, available


def _project_cfr(h5: h5py.File, profile: str, data: np.ndarray) -> np.ndarray:
    grid = _dataset(h5, "frequency/frequencies_hz")
    if (
        data.ndim == 0 or data.dtype.kind != "c" or not data.size
        or grid is None or grid.shape != (data.shape[-1],)
        or not np.isfinite(grid[()]).all() or np.any(np.diff(grid[()]) <= 0)
    ):
        raise LegacyCapabilityError("Missing or incompatible legacy CFR frequency axis")
    if profile == "scene_cfr":
        if data.ndim != 4:
            raise ValueError("Expected link-first historical scene CFR")
        return data[None]
    if data.ndim != 5:
        raise ValueError("Expected TX-first historical CFR")
    snapshots = _dataset(h5, "channel/truth/cfr_snapshots")
    if snapshots is None:
        return data.reshape(1, -1, *data.shape[2:])
    if snapshots.ndim != 6 or not len(snapshots) or snapshots.shape[1:] != data.shape:
        raise ValueError("Historical CFR snapshot axes disagree")
    if not np.array_equal(snapshots[0], data):
        raise ValueError("Historical CFR first snapshot disagrees with static CFR")
    return snapshots[()].reshape(len(snapshots), -1, *data.shape[2:])


@dataclass(frozen=True)
class LegacyView:
    path: Path
    kind: str
    profile: str
    fields: frozenset[str]

    def read(self, field: str) -> np.ndarray:
        """Read only a named field, returning a detached, non-writeable array."""
        key = field.removeprefix("/")
        if key not in self.fields:
            raise LegacyCapabilityError(f"{self.profile} {self.kind} cannot supply {field}")
        with open_h5_read(self.path) as h5:
            profile, mapping = _mapping(h5, self.kind)
            if profile != self.profile or key not in mapping:
                raise LegacyCapabilityError(f"Archive changed, cannot supply {field}")
            dataset = h5[mapping[key]]
            data = np.asarray(dataset[()])
            if key == "channel/cfr":
                data = _project_cfr(h5, profile, data)
            elif key == "quality/geometric_exists":
                if data.dtype.kind not in "iu" or (data < 0).any():
                    raise ValueError("Invalid historical geometric path count")
                data = data > 0
            elif key.startswith("channel/cir/"):
                n, tx, rx = data.shape[:3]
                data = data.reshape(n, tx * rx, *data.shape[3:])
            elif key == "estimates/cfr":
                data = data.reshape(-1, *data.shape[3:])
            elif key.startswith("status/"):
                data = data.reshape(-1)
            elif key in {"links/tx_id", "links/rx_id"} and not profile.startswith("scene_"):
                tx, rx = (_dataset(h5, f"shard/global_{r}_indices") for r in ("tx", "rx"))
                if tx is None or rx is None:
                    raise LegacyCapabilityError("Missing global shard identifiers")
                data = (
                    np.repeat(tx[()], len(rx)) if key == "links/tx_id" else np.tile(rx[()], len(tx))
                )
        data.setflags(write=False)
        return data


def open_legacy_truth(path: str | Path) -> LegacyView:
    """Inspect link truth without exposing receiver, IQ or evaluation datasets."""
    with open_h5_read(path) as h5:
        profile, mapping = _mapping(h5, "truth")
    return LegacyView(Path(path), "truth", profile, frozenset(mapping))


def open_legacy_obs(path: str | Path) -> LegacyView:
    """Inspect legacy observations; never infer missing receiver evidence."""
    with open_h5_read(path) as h5:
        profile, mapping = _mapping(h5, "obs")
    return LegacyView(Path(path), "obs", profile, frozenset(mapping))

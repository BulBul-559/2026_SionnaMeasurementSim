"""Version 3 field lists. A truth artifact can never double as a receiver input file."""

from __future__ import annotations

from math import prod

import h5py
import numpy as np

from sionna_measurement_sim.domain.derived import DerivedLabels
from sionna_measurement_sim.domain.path import PathTable

VERSION = "3.0.0"
TRUTH = "sionna_truth"
OBS = "sionna_obs"
META = {"meta/schema_version", "meta/contract_name", "meta/products", "meta/recipe_sha256"}
TRUTH_KEYS = {
    "meta/truth_id",
    "links/link_id",
    "links/tx_id",
    "links/rx_id",
    "links/scene_id",
    "links/direction",
    "scene/coordinate_system",
    "scene/map_id",
    *{
        f"devices/{role}_{name}"
        for role in ("tx", "rx")
        for name in ("array_shape", "spacing_lambda", "polarization", "pattern", "velocity_mps")
    },
    "devices/tx_positions_m",
    "devices/rx_positions_m",
    "devices/tx_orientation_rad",
    "devices/rx_orientation_rad",
    "axes/frequencies_hz",
    "axes/time_s",
    "axes/carrier_hz",
    "axes/bandwidth_hz",
    "axes/delay_reference",
    "quality/geometric_exists",
    "quality/los_exists",
    "quality/nlos_exists",
    "quality/path_count",
    "quality/incoherent_path_power_db",
}
PRODUCTS = {
    "cfr": {
        "channel/cfr",
        "quality/finite",
        "quality/nonzero",
        "quality/mean_cfr_power_db",
    },
    "cir": {"channel/cir/coefficients", "channel/cir/delays_s", "channel/cir/valid"},
    "paths": {"paths/" + name for name in PathTable.__dataclass_fields__},
    "labels": {"labels/" + name for name in DerivedLabels.__dataclass_fields__},
}
OBS_KEYS = {
    "meta/obs_id",
    "source/truth_id",
    "source/manifest_sha256",
    "index/observation_id",
    "index/frame_id",
    "index/trial_id",
    "index/snapshot_id",
    "index/link_id",
    "index/rx_id",
    "axes/frequencies_hz",
    "axes/time_s",
    "axes/carrier_hz",
    "resources/measured",
    "resources/interpolated",
    "resources/extrapolated",
    "resources/subcarrier_index",
    "resources/symbol_index",
    "resources/port_map",
    "resources/pilots",
    "resources/fft_bin",
    "resources/spacing_hz",
    "resources/protocol",
    "resources/power_scale",
    "status/noise_variance",
    "status/estimation_success",
    "status/failure_reason",
    "status/detection",
    "status/decoding",
    "estimates/cfr",
}
MIMO_ORDERS = {
    "estimates/cfr": "observation,rx_ant,layer,subcarrier",
    "resources/precoder": "tx_ant,layer",
    "resources/dmrs_ports": "layer",
    "resources/pilots": "layer,symbol,subcarrier",
}

JOINT_ORDERS = {
    "estimates/decoded_bits": "observation,user,bit",
    "estimates/cfr": "observation,rx_ant,user,subcarrier",
    "members/tx_id": "observation,user",
    "members/link_id": "observation,user",
}
ORDERS = {
    "channel/cfr": "snapshot,link,rx_ant,tx_ant,subcarrier",
    "channel/cir/coefficients": "snapshot,link,rx_ant,tx_ant,path",
    "channel/cir/delays_s": "snapshot,link,rx_ant,tx_ant,path",
    "channel/cir/valid": "snapshot,link,rx_ant,tx_ant,path",
    "resources/pilots": "port,symbol,subcarrier",
    "estimates/decoded_bits": "observation,bit",
    "estimates/cfr": "observation,rx_ant,tx_ant,subcarrier",
    "signal/rx_iq": "observation,rx_ant,sample",
    "sampling/cp_sufficient": "observation,rx_ant,symbol",
    "sampling/record_bounds": "observation,start_stop",
    "signal/rx_grid": "observation,rx_ant,symbol,subcarrier",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _contents(group: h5py.Group, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for name in group:
        path = prefix + name
        _require(isinstance(group.get(name, getlink=True), h5py.HardLink), "external reference")
        obj = group[name]
        _require(h5py.h5o.get_info(obj.id).rc == 1, f"aliased dataset: {path}")
        if isinstance(obj, h5py.Group):
            _require(len(obj) > 0, f"empty group: {path}")
            keys.update(_contents(obj, path + "/"))
        else:
            _require(not obj.is_virtual and not obj.external, f"indirect data: {path}")
            keys.add(path)
    return keys


def _axis(h5: h5py.File, key: str) -> int:
    values = h5[key][()]
    _require(values.ndim == 1 and len(values) > 0, f"empty axis: {key}")
    # Subtracting unsigned samples wraps on a descending step.
    _require(
        values.dtype.kind in "iuf"
        and np.isfinite(values).all()
        and (values[1:] > values[:-1]).all(),
        f"invalid axis: {key}",
    )
    return len(values)


def _ids(h5: h5py.File, path: str) -> int:
    ids = h5[path][()]
    _require(ids.ndim == 1 and ids.size and ids.dtype.kind in "iu", f"invalid IDs: {path}")
    _require(np.all(ids >= 0) and len(np.unique(ids)) == len(ids), f"duplicate IDs: {path}")
    return len(ids)


def response_port_count(h5: h5py.File, role: str) -> int:
    """Sionna groups positions by polarization, then by column and row.

    For cross, ports 0..N-1 have -45° slant and N..2N-1 have +45° slant.
    This counts channel responses, independent of protocol pilot ports.
    """
    shape = np.asarray(h5[f"devices/{role}_array_shape"][()])
    _require(
        shape.shape == (2,) and shape.dtype.kind in "iu" and (shape > 0).all(),
        "array dimensions",
    )
    pol = h5[f"devices/{role}_polarization"]
    _require(pol.shape == () and h5py.check_string_dtype(pol.dtype) is not None, "array ports")
    polarization = pol.asstr()[()]
    _require(polarization in {"V", "H", "single", "cross"}, "array ports")
    return int(shape[0]) * int(shape[1]) * (2 if polarization == "cross" else 1)


def _validate_paths(h5: h5py.File, counts: np.ndarray, antennas: list[int]) -> None:
    paths = h5["paths"]
    mask = paths["valid"]
    _require(
        mask.ndim == 4 and mask.shape[:3] == (len(counts), *antennas) and mask.dtype.kind == "b",
        "path antenna axes",
    )
    interactions = paths["interaction_type"]
    _require(interactions.ndim == 5, "path interaction axes")
    depth = interactions.shape[-1]
    for name, field in paths.items():
        expected = mask.shape
        if name in {"interaction_type", "object_id", "primitive_id"}:
            expected = (*expected, depth)
        elif name == "vertices_m":
            expected = (*expected, depth, 3)
        _require(field.shape == expected, f"path axes: {name}")
    if "channel/cir" in h5:
        _require(h5["channel/cir/valid"].shape[1:] == mask.shape, "CIR and path axes")
    # Validate geometry independently of optional CIR/CFR exports. Unused slots
    # may carry sentinels, and zero gain is not a validity indicator.
    numeric = {
        name: paths[name]
        for name in (
            "a",
            "tau_s",
            "doppler_hz",
            "theta_t_rad",
            "phi_t_rad",
            "theta_r_rad",
            "phi_r_rad",
        )
    }
    for name, field in numeric.items():
        _require(field.dtype.kind == ("c" if name == "a" else "f"), f"path type: {name}")
    vertices = paths["vertices_m"]
    _require(vertices.dtype.kind == "f" and interactions.dtype.kind in "iu", "interaction type")
    for j, count in enumerate(counts):
        valid = mask[j]
        _require(np.count_nonzero(valid.any(axis=(0, 1))) == count, "path occupancy")
        if not count:
            continue
        for name, field in numeric.items():
            active = field[j][valid]
            _require(np.isfinite(active).all(), f"non-finite path: {name}")
            if name == "tau_s":
                _require((active >= 0).all(), "invalid path delay")
        if depth:
            used = valid[..., None] & (interactions[j] != 0)
            _require(np.isfinite(vertices[j][used]).all(), "non-finite interaction vertex")


def _validate_truth(h5: h5py.File, products: set[str], nt: int, nf: int) -> None:
    n = _ids(h5, "links/link_id")
    for key in ("links/tx_id", "links/rx_id", "links/scene_id"):
        _require(h5[key].shape == (n,), f"invalid link axis: {key}")
    antennas = []
    scenes = h5["links/scene_id"].asstr()[:]
    _require(bool(scenes[0]) and (scenes == scenes[0]).all(), "ambiguous scene")
    for role in ("rx", "tx"):
        for field in ("positions_m", "orientation_rad"):
            key = h5[f"devices/{role}_{field}"]
            _require(key.shape == (n, 3) and np.isfinite(key[:]).all(), "invalid device geometry")
        spacing = h5[f"devices/{role}_spacing_lambda"][:]
        velocity = h5[f"devices/{role}_velocity_mps"][:]
        _require(
            spacing.shape == (2,) and np.isfinite(spacing).all() and (spacing > 0).all(),
            "array spacing",
        )
        _require(velocity.shape == (3,) and np.isfinite(velocity).all(), "nonfinite velocity")
        antennas.append(response_port_count(h5, role))
    tx, rx = h5["links/tx_id"][:], h5["links/rx_id"][:]
    _require(
        tx.dtype.kind in "iu" and rx.dtype.kind in "iu"
        and (tx < 2**31).all() and (rx < 2**32).all(),
        "endpoint identities exceed packed link ID range",
    )
    pairs = np.stack([tx.astype(np.int64), rx.astype(np.int64)], axis=1)
    _require((pairs >= 0).all() and len(np.unique(pairs, axis=0)) == n, "duplicate endpoints")
    _require(h5["links/direction"].asstr()[()] in {"uplink", "downlink"}, "direction")
    _require(
        np.array_equal(
            (pairs[:, 0] << 32) | pairs[:, 1], h5["links/link_id"][:].astype(np.int64)
        ),
        "endpoint identities",
    )
    _require(h5["axes/delay_reference"].asstr()[()] == "absolute", "delay origin")
    bw = float(h5["axes/bandwidth_hz"][()])
    offsets = h5["axes/frequencies_hz"][:] - h5["axes/carrier_hz"][()]
    _require(0 < bw < np.inf and (abs(offsets) <= bw / 2 + 1e-5).all(), "invalid band")
    q = h5["quality"]
    for field in ("geometric_exists", "los_exists", "nlos_exists", "finite", "nonzero"):
        if field in q:
            _require(q[field].dtype.kind == "b", "quality mask type")
    counts = q["path_count"][:]
    _require(counts.dtype.kind in "iu" and (counts >= 0).all(), "path count")
    _require(np.array_equal(counts > 0, q["geometric_exists"][:]), "path existence")
    _require(np.array_equal(counts > 0, q["los_exists"][:] | q["nlos_exists"][:]), "LOS flags")
    _require(np.isfinite(q["incoherent_path_power_db"][:]).all(), "nonfinite power")
    for name, ds in h5["quality"].items():
        shape = (nt, n) if name in {"finite", "nonzero", "mean_cfr_power_db"} else (n,)
        _require(ds.shape == shape, f"quality axis: {name}")
    if "cfr" in products:
        cfr = h5["channel/cfr"]
        _require(cfr.ndim == 5 and cfr.shape[:2] == (nt, n) and cfr.shape[-1] == nf, "CFR axes")
        _require(cfr.shape[2:4] == tuple(antennas), "CFR antenna axes")
        _require(cfr.dtype.kind == "c" and min(cfr.shape) > 0, "CFR type")
        for i in range(nt):
            for start in range(0, n, 64):
                block = cfr[i, start : start + 64]
                _require(np.isfinite(block).all(), "non-finite CFR")
                _require(h5["quality/finite"][i, start : start + 64].all(), "invalid finite mask")
                with np.errstate(divide="ignore"):
                    power = 10 * np.log10(
                        np.mean(abs(block.astype(np.complex128)) ** 2, axis=(1, 2, 3))
                    )
                _require(
                    np.allclose(
                        power, q["mean_cfr_power_db"][i, start : start + 64], rtol=0, atol=1e-5
                    ),
                    "CFR power",
                )
                nz = np.any(block != 0, axis=(1, 2, 3))
                _require(
                    np.array_equal(nz, h5["quality/nonzero"][i, start : start + 64]), "zero mask"
                )
    if "paths" in products:
        _validate_paths(h5, counts, antennas)
    if "cir" in products:
        a, tau, mask = (h5["channel/cir/" + k] for k in ("coefficients", "delays_s", "valid"))
        _require(a.ndim == 5 and a.shape[:2] == (nt, n), "CIR axes")
        _require(a.shape[2:4] == tuple(antennas), "CIR antenna axes")
        _require(a.shape == tau.shape == mask.shape and mask.dtype.kind == "b", "CIR mask")
        _require(a.dtype.kind == "c" and tau.dtype.kind == "f", "CIR type")
        if "cfr" in products:
            _require(a.shape[:-1] == h5["channel/cfr"].shape[:-1], "CIR and CFR antenna axes")
        for i in range(nt):
            for j in range(n):
                valid = mask[i, j]
                _require(np.count_nonzero(valid.any(axis=(0, 1))) == counts[j], "CIR path count")
                delays = tau[i, j][valid]
                if "paths" in products:
                    _require(np.array_equal(valid, h5["paths/valid"][j]), "CIR and path validity")
                    _require(
                        np.array_equal(delays, h5["paths/tau_s"][j][valid]),
                        "CIR and path delay axes",
                    )
                _require(np.isfinite(a[i, j][valid]).all(), "non-finite path")
                _require(np.isfinite(delays).all() and (delays >= 0).all(), "invalid delay")
    if "labels" in products:
        for key in h5["labels"].values():
            _require(key.shape[0] == n, f"wrong link dimension: {key.name}")


# Cap a single dense array read even for wide MIMO or oversampled frames.
# One complete observation is the minimum validation unit.
_OBS_BLOCK_BYTES = 8 * 1024 * 1024


def _obs_step(h5: h5py.File, block_frames: int) -> int:
    _require(
        isinstance(block_frames, (int, np.integer))
        and not isinstance(block_frames, bool)
        and block_frames > 0,
        "block_frames must be a positive integer",
    )
    largest = 1
    for name in ("estimates/cfr", "estimates/decoded_bits", "signal/rx_grid", "signal/rx_iq"):
        if name in h5:
            ds = h5[name]
            largest = max(largest, prod(ds.shape[1:]) * ds.dtype.itemsize)
    return min(int(block_frames), max(1, _OBS_BLOCK_BYTES // largest))


def _validate_iq_blocks(
    samples: h5py.Dataset, sampling: h5py.Group, duration: int, first_cp: int, step: int
) -> None:
    n = len(samples)
    origin = sampling["first_sample"]
    offsets = sampling["window_offset"]
    _require(origin.shape == () and origin.dtype.kind == "i", "invalid IQ origin")
    first = int(origin[()])
    limit = first + samples.shape[2]
    _require(first <= 0 and limit >= duration, "truncated IQ")
    _require(offsets.dtype.kind == "i" and offsets.shape in ((), (n,)), "invalid IQ window")
    shared_window = int(offsets[()]) if offsets.shape == () else None
    bounds = sampling.get("record_bounds")
    if bounds is not None:
        _require(bounds.shape == (n, 2) and bounds.dtype.kind == "i", "invalid IQ bounds")
    else:
        # Legacy captures have a common window and no per-record padding.
        _require(
            shared_window is not None and first - first_cp <= shared_window <= limit - duration,
            "truncated IQ",
        )
    for i in range(0, n, step):
        rows = slice(i, min(i + step, n))
        if bounds is not None:
            starts, stops = bounds[rows].astype(np.int64, copy=False).T
            _require(
                np.all((first <= starts) & (starts <= 0) & (duration <= stops) & (stops <= limit)),
                "invalid IQ record bounds",
            )
            window = offsets[rows] if shared_window is None else shared_window
            _require(
                np.all((starts - first_cp <= window) & (window <= stops - duration)),
                "truncated IQ record",
            )
        block = samples[rows]
        _require(np.isfinite(block).all(), "invalid IQ")
        if bounds is not None:
            for j, (lo, hi) in enumerate(zip(starts - first, stops - first, strict=True)):
                _require(
                    not block[j, :, :lo].any() and not block[j, :, hi:].any(),
                    "invalid IQ padding outside record bounds",
                )
        del block


def _validate_obs_payload(
    h5: h5py.File, counts: np.ndarray, symbols: int, joint: bool, step: int
) -> None:
    """Compare status, decoder output and estimates using the same frame slices."""
    est = h5["estimates/cfr"]
    n, ra, _, nf = est.shape
    status = dict(h5["status"].items())
    success = status["estimation_success"]
    _require(success.dtype.kind == "b", "invalid status type")
    detection = status["detection"].asstr()
    decoding = status["decoding"].asstr()
    reasons = status["failure_reason"].asstr()
    bits = h5.get("estimates/decoded_bits")
    if bits is not None:
        _require(
            bits.shape[:-1] == success.shape and bits.shape[-1] > 0 and bits.dtype == np.uint8,
            "decoded bit axes",
        )
        _require(status["receiver_code"].dtype.kind in "iu", "invalid failure code")
        states = np.array(["crc_pass", "not_run", "error", "crc_fail"])
    rx = h5.get("signal/rx_grid")
    if rx is not None:
        _require(rx.shape == (n, ra, symbols, nf) and rx.dtype.kind == "c", "receiver grid axes")

    for i in range(0, n, step):
        rows = slice(i, min(i + step, n))
        _require((detection[rows] == "not_run").all(), "unexpected detector")
        p = status["noise_variance"][rows]
        _require(np.isfinite(p).all() and (p >= 0).all(), "invalid physical noise")
        valid = success[rows]
        decoded = decoding[rows]
        if bits is not None:
            codes = status["receiver_code"][rows]
            _require(np.isin(codes, [0, 1, 2, 3]).all(), "invalid failure code")
            _require(np.array_equal(decoded, states[codes]), "decoder state")
            _require(np.array_equal(codes != 1, valid), "estimation state")
            completed = np.isin(codes, [0, 3])
            active = completed.any(axis=1) if joint else completed
            n0 = status["decoder_n0"][rows][active]
            _require(np.isfinite(n0).all() and (n0 > 0).all(), "invalid decoder variance")
            if "receiver_noise_variance" in status:
                prior = status["receiver_noise_variance"][rows]
                _require(
                    prior.dtype.kind == "f"
                    and np.isfinite(prior).all()
                    and (prior >= 0).all()
                    and (n0 >= prior[active]).all(),
                    "invalid receiver noise prior",
                )
            block = bits[rows]
            _require(
                (block[completed] <= 1).all() and (block[~completed] == 255).all(),
                "invalid decoded bits",
            )
            del block
        else:
            _require((decoded == "not_run").all(), "unexpected decoder")
        _require(np.array_equal(reasons[rows] == "", valid), "failure reason")
        values = est[rows]
        if joint:
            for user in (0, 1):
                ok = valid[:, user]
                data = values[:, :, user]
                _require(
                    np.isfinite(data[ok][:, :, counts[user] == 1]).all(),
                    "non-finite joint estimate",
                )
                _require(np.isnan(data[~ok]).all(), "failed joint estimate")
                del data
        else:
            _require(
                np.isfinite(values[valid][:, :, counts == 1]).all(), "non-finite valid estimates"
            )
            _require(np.isnan(values[~valid]).all(), "failed estimates must be missing")
        _require(np.isnan(values[:, :, counts == 0]).all(), "unsounded estimates must be missing")
        del values
        if rx is not None:
            _require(np.isfinite(rx[rows]).all(), "non-finite receiver grid")


def _validate_obs(h5: h5py.File, nt: int, nf: int, block_frames: int) -> None:
    step = _obs_step(h5, block_frames)
    n = _ids(h5, "index/observation_id")
    joint = "members" in h5
    status_shape = (n, 2) if joint else (n,)
    for key in h5["index"].values():
        _require(
            key.shape == (n,) and key.dtype.kind in "iu" and (key[:] >= 0).all(),
            "observation index",
        )
    for name, ds in h5["status"].items():
        per_frame = {"detection", "noise_variance", "receiver_noise_variance", "decoder_n0"}
        expected = (n,) if name in per_frame else status_shape
        _require(ds.shape == expected, f"wrong status dimensions: {name}")
    attributes = ["frame_id", "trial_id", "snapshot_id", "rx_id"]
    if joint:
        attributes.append("group_id")
        for ds in h5["members"].values():
            _require(
                ds.shape == status_shape and ds.dtype.kind in "iu" and (ds[:] >= 0).all(),
                "joint member axes",
            )
        tx = h5["members/tx_id"][:]
        rx = h5["index/rx_id"][:]
        _require((tx < 2**31).all() and (rx < 2**32).all(), "member ID range")
        _require((tx[:, 0] < tx[:, 1]).all(), "duplicate or unsorted UE")
        members = h5["members/link_id"][:]
        _require(
            np.array_equal(
                members.astype(np.int64), (tx.astype(np.int64) << 32) | rx.astype(np.int64)[:, None]
            ),
            "member ID mismatch",
        )
        matches = {}
        for group, row in zip(h5["index/group_id"][:], tx, strict=True):
            _require(
                matches.setdefault(int(group), tuple(row)) == tuple(row), "group membership changed"
            )
        seen = [int(user) for row in matches.values() for user in row]
        _require(len(seen) == len(set(seen)), "duplicate UE across groups")
    else:
        attributes.append("link_id")
    ids = np.column_stack([h5["index/" + k][:] for k in attributes])
    _require(len(np.unique(ids, axis=0)) == n, "duplicate observations")
    snap = h5["index/snapshot_id"][:]
    _require(((snap >= 0) & (snap < nt)).all(), "snapshot index")
    est = h5["estimates/cfr"]
    _require(est.ndim == 4 and est.shape[0] == n and est.shape[-1] == nf, "observation axes")
    _require(est.dtype.kind == "c", "complex estimate required")
    masks = [h5["resources/" + k][:] for k in ("measured", "interpolated", "extrapolated")]
    _require(all(m.shape == est.shape[2:] and m.dtype.kind == "b" for m in masks), "mask axes")
    counts = np.sum(masks, axis=0)
    _require(masks[0].any() and not np.any(counts > 1), "overlapping resource masks")
    r = h5["resources"]
    pilots = r["pilots"][:]
    _require(
        pilots.ndim == 3
        and pilots.shape[-1] == nf
        and pilots.dtype.kind == "c"
        and np.isfinite(pilots).all(),
        "pilot grid",
    )
    ports, symbols, _ = pilots.shape
    scale = r["power_scale"][:]
    _require(
        scale.shape == (ports,) and (scale > 0).all() and np.isfinite(scale).all(),
        "pilot calibration",
    )
    mapping = r["port_map"][:]
    sym, sub = r["symbol_index"][:], r["subcarrier_index"][:]
    _require(sym.shape == sub.shape and sym.ndim == 1 and len(sym) > 0, "resource indices")
    bins = r["fft_bin"][:]
    protocol = r["protocol"].asstr()[()]
    _require(
        protocol
        in {"nr_pusch", "nr_srs", "wifi_he_su", "nr_srs_joint", "nr_pusch_joint", "nr_pusch_mimo"},
        "unsupported protocol",
    )
    if protocol == "nr_pusch_mimo":
        from sionna_measurement_sim.domain.precoding import pilot_ports, validate_precoder

        validate_precoder(r["precoder"][:], ports)
        _require(
            est.shape[1] >= ports == est.shape[2]
            and r["dmrs_ports"].dtype.kind in "iu"
            and np.array_equal(r["dmrs_ports"][:], pilot_ports(ports)),
            "MIMO DMRS ports",
        )
        _require(
            mapping.dtype.kind in "iu"
            and np.array_equal(mapping, np.repeat(np.arange(ports)[:, None], 2, axis=1)),
            "MIMO layer order",
        )
        _require(
            symbols == 14
            and np.array_equal(
                np.any(pilots != 0, axis=1),
                np.arange(nf)[None, :] % 2 == (pilot_ports(ports) // 2)[:, None],
            ),
            "MIMO comb",
        )
    _require(protocol.endswith("_joint") == joint, "membership and protocol disagree")
    _require(
        protocol.startswith("nr_pusch") == ("estimates/decoded_bits" in h5), "protocol mismatch"
    )
    if joint:
        _require(
            est.shape[2] == ports == 2 and not ((abs(pilots) > 0).sum(axis=0) > 1).any(),
            "joint port collision",
        )
        _require(
            np.array_equal(mapping, np.repeat(np.arange(2)[:, None], mapping.shape[-1], axis=1)),
            "joint port order",
        )
    df = float(r["spacing_hz"][()])
    fc = float(h5["axes/carrier_hz"][()])
    _require(df > 0 and bins.dtype.kind == "i" and bins.shape == (nf,), "invalid FFT grid")
    _require(
        np.allclose(fc + df * bins, h5["axes/frequencies_hz"][:], rtol=0, atol=1e-5),
        "grid misalignment",
    )
    if protocol == "wifi_he_su":
        _require(df == 78125 and np.array_equal(bins, np.r_[-122:-1, 2:123]), "HE bin order")
        _require(symbols == ports == 1 and masks[0].all(), "HE symbols")
    else:
        _require(nf % 12 == 0 and np.array_equal(bins, np.arange(nf) - nf // 2), "FFT bin order")
    if "signal/rx_iq" in h5:
        samples = h5["signal/rx_iq"]
        sampling = h5["sampling"]
        size = int(sampling["fft_size"][()])
        factor = int(sampling["oversampling"][()])
        _require(factor in (1, 2, 4) and size % factor == 0, "IQ oversampling")
        cp = sampling["cp_length"][:]
        _require(
            size >= nf and (bins >= -(size // 2)).all() and (bins < (size + 1) // 2).all(), "IQ FFT"
        )
        _require(sampling["sample_rate_hz"][()] == size * df, "sample rate mismatch")
        _require(
            cp.shape == (symbols,) and cp.dtype.kind in "iu" and ((cp >= 0) & (cp <= size)).all(),
            "CP lengths",
        )
        if protocol == "wifi_he_su":
            _require(size == 256 * factor and cp[0] == 64 * factor, "HE IQ timing")
        flags = sampling["cp_sufficient"]
        _require(flags.shape == (*est.shape[:2], symbols) and flags.dtype.kind == "b", "CP mask")
        _require(
            samples.ndim == 3 and samples.shape[:2] == est.shape[:2] and samples.dtype.kind == "c",
            "IQ axes",
        )
        _validate_iq_blocks(samples, sampling, int(cp.sum()) + size * symbols, int(cp[0]), step)
    _require(all(v.dtype.kind in "iu" for v in (mapping, sym, sub)), "resource index dtype")
    _require(((sym >= 0) & (sym < symbols) & (sub >= 0) & (sub < nf)).all(), "out of grid")
    _require(
        np.array_equal(np.argwhere((pilots != 0).any(axis=0)), np.column_stack([sym, sub])),
        "pilot indices",
    )
    used = np.unique(sym)
    _require(
        mapping.shape == (ports, len(used)) and ((mapping >= -1) & (mapping < est.shape[2])).all(),
        "port mapping",
    )
    measured = np.zeros_like(masks[0])
    for port, row in enumerate(mapping):
        for ant, symbol in zip(row, used, strict=True):
            if ant >= 0:
                measured[ant] |= pilots[port, symbol] != 0
    _require(np.array_equal(measured, masks[0]), "inconsistent measured resources")
    _validate_obs_payload(h5, counts, symbols, joint, step)


def validate_stage(h5: h5py.File, contract: str, *, block_frames: int = 64) -> None:
    """Reject undeclared products, cross-stage fields and malformed physical axes.

    For observations, block_frames bounds payload reads. A wide frame can reduce
    the step further, down to a single frame. Index uniqueness remains global.
    """
    keys = _contents(h5)
    _require(META <= keys, "missing stage metadata")
    _require(h5["meta/contract_name"].asstr()[()] == contract, "wrong stage contract")
    _require(h5["meta/schema_version"].asstr()[()] == VERSION, "unknown stage schema")
    names = h5["meta/products"].asstr()[:].tolist()
    products = set(names)
    _require(products and len(names) == len(products), "duplicate or empty products")
    if contract == TRUTH:
        _require(products <= PRODUCTS.keys(), "unsupported truth product")
        expected = META | TRUTH_KEYS | set.union(*(PRODUCTS[k] for k in products))
    elif contract == OBS:
        _require(
            {"cfr_est"} <= products <= {"cfr_est", "rx_grid", "decoded_bits", "rx_iq", "members"},
            "unsupported obs product",
        )
        expected = META | OBS_KEYS | ({"signal/rx_grid"} if "rx_grid" in products else set())
        if "resources/protocol" in keys and h5["resources/protocol"].asstr()[()] == "nr_pusch_mimo":
            expected.update({"resources/precoder", "resources/dmrs_ports"})
        if "members" in products:
            expected.remove("index/link_id")
            expected.update({"index/group_id", "members/link_id", "members/tx_id"})
        if "rx_iq" in products:
            if "sampling/record_bounds" in keys:
                expected.add("sampling/record_bounds")
            expected.update(
                {
                    "signal/rx_iq",
                    *{
                        "sampling/" + k
                        for k in (
                            "sample_rate_hz",
                            "cp_length",
                            "cp_sufficient",
                            "first_sample",
                            "window_offset",
                            "fft_size",
                            "oversampling",
                        )
                    },
                }
            )
        if "decoded_bits" in products:
            expected.update({"estimates/decoded_bits", "status/decoder_n0", "status/receiver_code"})
            if "status/receiver_noise_variance" in keys:
                expected.add("status/receiver_noise_variance")
    else:
        raise ValueError(f"unknown contract: {contract}")
    _require(keys == expected, f"stage fields mismatch: {sorted(keys ^ expected)}")
    orders = {**ORDERS, **JOINT_ORDERS} if "members" in products else ORDERS
    if "resources/precoder" in keys:
        orders = {**orders, **MIMO_ORDERS}
    for key, order in orders.items():
        if key in keys:
            _require(h5[key].attrs.get("index_order") == order, f"wrong axis order: {key}")
    nt = _axis(h5, "axes/time_s")
    nf = _axis(h5, "axes/frequencies_hz")
    _require(0 < float(h5["axes/carrier_hz"][()]) < np.inf, "invalid carrier")
    _require(h5["axes/frequencies_hz"][0] > 0 and h5["axes/time_s"][0] == 0, "axis origin")
    if contract == TRUTH:
        _validate_truth(h5, products, nt, nf)
    else:
        _validate_obs(h5, nt, nf, block_frames)

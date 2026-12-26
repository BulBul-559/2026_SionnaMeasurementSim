"""Read-only channel sampling. This module never invokes a propagation backend."""

from __future__ import annotations

import h5py
import numpy as np

from sionna_measurement_sim.domain.channel_ops import frequency_indices, sample_cir


def _read_rows(ds: h5py.Dataset, rows: np.ndarray | None, bins=None) -> np.ndarray:
    """Read sorted contiguous H5 runs, then restore frame and member order."""
    if rows is None:
        return ds[:] if bins is None else ds[..., bins]
    r = np.asarray(rows)
    nt, nl, nr, na, width = ds.shape
    if (
        r.dtype.kind not in "iu"
        or r.ndim not in (1, 2)
        or not r.size
        or r.min() < 0
        or r.max() >= nt * nl
    ):
        raise ValueError("invalid physical row selection")
    if r.ndim == 2 and na != 1:
        raise ValueError("joint sounding requires one antenna per UE")
    unique, inverse = np.unique(r.reshape(-1), return_inverse=True)
    width = width if bins is None else len(bins)
    buf = np.empty((len(unique), nr, na, width), dtype=ds.dtype)
    start = 0
    while start < len(unique):
        snapshot, first = divmod(int(unique[start]), nl)
        stop = start + 1
        while (
            stop < len(unique)
            and unique[stop] == unique[stop - 1] + 1
            and unique[stop] // nl == snapshot
        ):
            stop += 1
        links = slice(first, first + stop - start)
        buf[start:stop] = ds[snapshot, links] if bins is None else ds[snapshot, links, :, :, bins]
        start = stop
    if r.ndim == 1:
        return buf if np.array_equal(unique, r) else buf[inverse]
    return buf[inverse, :, 0, :].reshape(*r.shape, nr, width).transpose(0, 2, 1, 3)


def cir_rows(h5: h5py.File, rows: np.ndarray | None, *, geometry_only: bool = False):
    keys = ("delays_s", "valid") if geometry_only else ("coefficients", "delays_s", "valid")
    return tuple(_read_rows(h5["channel/cir/" + k], rows) for k in keys)


def require_doppler(h5: h5py.File) -> None:
    """Require the verified phase convention. Snapshot spacing never identifies Doppler."""
    import json
    from pathlib import Path

    from sionna_measurement_sim.io.stage_store import digest

    if "paths/doppler_hz" not in h5 or "channel/cir" not in h5:
        raise ValueError("path Doppler requires published paths and CIR")
    recipe = json.loads(Path(h5.filename).with_name("manifest.json").read_bytes())["recipe"]
    spec = recipe.get("spec", {})
    rt = spec.get("rt", {})
    if (
        digest(recipe) != h5["meta/recipe_sha256"].asstr()[()]
        or recipe.get("time_model") != "frozen_geometry_doppler"
        or recipe.get("coefficient_reference") != "baseband_including_carrier_phase"
        or recipe.get("gain_normalization") != "none"
        or recipe.get("versions", {}).get("sionna_rt") != "2.0.1"
        or rt.get("engine") != "sionna_rt"
        or rt.get("normalize_delays")
        or rt.get("normalize_cfr")
    ):
        raise ValueError("unverified Doppler time model or carrier reference")
    time = h5["axes/time_s"][:]
    fs = spec.get("sampling_hz", 0)
    if (
        len(time) != spec.get("snapshots")
        or (len(time) > 1 and not fs > 0)
        or not np.array_equal(time, np.arange(len(time)) / (fs or 1))
    ):
        raise ValueError("inconsistent Doppler snapshot times")


def doppler_rows(h5: h5py.File, rows: np.ndarray, cir) -> np.ndarray:
    """Per-path signed Hz for the ordered CIR block, never a frequency inferred from phases."""
    ids = np.asarray(rows)
    snapshots, links = np.divmod(ids, len(h5["links/link_id"]))
    unique, inverse = np.unique(links.ravel(), return_inverse=True)
    shifts = h5["paths/doppler_hz"][unique][inverse]
    if ids.ndim == 2:
        if shifts.shape[2] != 1 or not np.all(snapshots == snapshots[:, :1]):
            raise ValueError("invalid joint Doppler axes")
        shifts = (
            shifts[:, :, 0]
            .reshape(*ids.shape, shifts.shape[1], shifts.shape[3])
            .transpose(0, 2, 1, 3)
        )
    coeff, _, valid = cir
    if shifts.shape != coeff.shape or not np.isfinite(shifts[valid]).all():
        raise ValueError("invalid Doppler path map")
    # Reference the actual CIR at the CP origin. Its phase already includes
    # both the carrier term and all elapsed time before this frame.
    if np.any(snapshots):
        a0 = _read_rows(h5["channel/cir/coefficients"], links)
        ts = h5["axes/time_s"][:][snapshots.reshape(len(ids), -1)[:, 0]]
        phase = 2 * np.pi * ts[:, None, None, None] * np.where(valid, shifts, 0)
        expected = a0[valid] * np.exp(1j * phase[valid])
        # Allow the FP32 RT phase error to grow with elapsed turns, with a
        # hard ceiling to avoid accepting unverified long-horizon records.
        tolerance = np.minimum(3e-3, 1e-5 + 1e-6 * np.abs(phase[valid]))
        if not np.all(np.abs(expected - coeff[valid]) <= tolerance * np.abs(expected)):
            raise ValueError("CIR phase does not follow the declared path Doppler")
    return shifts


def _frequencies(h5: h5py.File, frequencies_hz: np.ndarray):
    f = np.asarray(frequencies_hz, np.float64)
    fc = float(h5["axes/carrier_hz"][()])
    bandwidth = float(h5["axes/bandwidth_hz"][()])
    if f.ndim != 1 or not f.size or not np.isfinite(f).all() or np.any(np.diff(f) <= 0):
        raise ValueError("invalid requested frequency vector")
    if np.max(abs(f - fc)) > bandwidth / 2 + 1e-5:
        raise ValueError("requested frequency outside the published band")
    return f, fc


class FullBandCFR:
    """Bind a complete validated grid to one open immutable truth file."""

    def __init__(self, h5: h5py.File, frequencies_hz: np.ndarray):
        freq, _ = _frequencies(h5, frequencies_hz)
        source = h5["axes/frequencies_hz"][:]
        if source.shape != freq.shape:
            raise ValueError("expected the full published CFR grid")
        # Validate the physical bins before dropping the HDF5 point selection.
        # An increasing full-length match is necessarily the identity permutation.
        frequency_indices(source, freq)
        self._dataset = h5["channel/cfr"]
        if self._dataset.shape[-1] != len(freq):
            raise ValueError("full CFR grid and payload length disagree")

    def read(self, rows: np.ndarray):
        return _read_rows(self._dataset, rows)


def channel_at(
    h5: h5py.File,
    frequencies_hz: np.ndarray,
    *,
    require_cir: bool = False,
    rows: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Sample the full grid or selected physical rows in [frame,rx,stream,f] order."""
    f, fc = _frequencies(h5, frequencies_hz)
    if require_cir and "channel/cir" not in h5:
        raise ValueError("this observation requires published CIR")
    if "channel/cfr" in h5 and not require_cir:
        try:
            indices = frequency_indices(h5["axes/frequencies_hz"][:], f)
        except ValueError:
            if "channel/cir" not in h5:
                raise
        else:
            return _read_rows(h5["channel/cfr"], rows, indices), "exact_cfr"
    if "channel/cir" not in h5:
        raise ValueError("observation requires published CFR or CIR")
    return sample_cir(*cir_rows(h5, rows), f - fc), "sampled_cir"

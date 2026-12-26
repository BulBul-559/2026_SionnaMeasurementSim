"""Opt-in lossless sparse CIR derived from a completed V3 truth publication."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import prod
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.domain.channel_ops import sample_cir
from sionna_measurement_sim.domain.stages import TruthRef
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_contract import TRUTH_KEYS, _contents, response_port_count
from sionna_measurement_sim.io.stage_store import (
    checksum,
    digest,
    open_truth,
    publication,
    write_record,
)

_CONTRACT = "sionna_compact_cir"
_VERSION = "1.0.0"
_FILE = "compact_cir.h5"
_ORDER = "snapshot,link,rx_ant,tx_ant,path"
_PAYLOAD = ("path_index", "coefficients", "delays_s")
_META = TRUTH_KEYS - {"meta/truth_id"}
_REASONS = ("active", "no_geometric_path", "no_valid_path_for_antenna_pair")
_REFERENCE = "baseband_including_carrier_phase"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class CIRRows:
    """A compact row batch. offsets are local to this selection, in request order."""

    row_ids: np.ndarray
    offsets: np.ndarray
    path_index: np.ndarray
    coefficients: np.ndarray
    delays_s: np.ndarray
    reason: np.ndarray
    path_width: int
    carrier_hz: float
    bandwidth_hz: float

    def dense(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Restore active source values at original positions. Ignore invalid padding."""
        shape = (len(self.row_ids), self.path_width)
        a = np.zeros(shape, self.coefficients.dtype)
        tau = np.zeros(shape, self.delays_s.dtype)
        mask = np.zeros(shape, bool)
        index = (np.repeat(np.arange(len(self.row_ids)), np.diff(self.offsets)), self.path_index)
        a[index] = self.coefficients
        tau[index] = self.delays_s
        mask[index] = True
        return a, tau, mask

    def cfr(self, frequencies_hz: Sequence[float]) -> np.ndarray:
        """Physical absolute frequencies in Hz. No allocation along the padded path axis."""
        freq = np.asarray(frequencies_hz, dtype=np.float64)
        delta = freq - self.carrier_hz
        _require(
            freq.ndim == 1
            and len(freq) > 0
            and np.isfinite(freq).all()
            and (freq > 0).all()
            and (abs(delta) <= self.bandwidth_hz / 2 + 1e-5).all(),
            "invalid or out-of-band frequencies",
        )
        out = np.zeros((len(self.row_ids), len(freq)), np.complex64)
        for i, (start, end) in enumerate(zip(self.offsets[:-1], self.offsets[1:], strict=True)):
            if start == end:
                continue
            sl = slice(start, end)
            out[i] = sample_cir(
                self.coefficients[sl], self.delays_s[sl], np.ones(end - start, bool), delta
            )
        return out


class CompactCIR:
    """Read many row selections through a single validated, read-only handle."""

    def __init__(self, h5: h5py.File):
        self.h5 = h5
        self.shape = tuple(map(int, h5["cir/dense_shape"][:]))
        self.carrier_hz = float(h5["axes/carrier_hz"][()])
        self.bandwidth_hz = float(h5["axes/bandwidth_hz"][()])

    def read_rows(self, row_ids: Sequence[int]) -> CIRRows:
        """Read sorted adjacent physical spans once, then restore duplicates and order."""
        ids = np.asarray(row_ids)
        n = prod(self.shape[:-1])
        _require(
            ids.ndim == 1
            and (not len(ids) or ids.dtype.kind in "iu")
            and not (
                isinstance(row_ids, (tuple, list))
                and any(isinstance(i, (bool, np.bool_)) for i in row_ids)
            )
            and (ids >= 0).all()
            and (ids < n).all(),
            "invalid compact row IDs",
        )
        ids = ids.astype(np.int64, copy=True)
        unique, inv = np.unique(ids, return_inverse=True)
        cir = self.h5["cir"]
        bounds = cir["offsets"]
        start, end = bounds[unique], bounds[unique + 1]
        sizes = end - start
        requested = np.r_[0, np.cumsum(sizes[inv])]
        stored = np.r_[0, np.cumsum(sizes)]
        gather = np.arange(requested[-1]) + np.repeat(stored[inv] - requested[:-1], sizes[inv])
        breaks = np.r_[0, np.flatnonzero(np.diff(unique) > 1) + 1, len(unique)]
        values = {}
        for key in _PAYLOAD:
            data = cir[key]
            packed = np.empty(stored[-1], data.dtype)
            for a, b in zip(breaks[:-1], breaks[1:], strict=True):
                if stored[a] != stored[b]:
                    packed[stored[a] : stored[b]] = data[start[a] : end[b - 1]]
            values[key] = packed[gather]
        reasons = np.asarray(_REASONS)[cir["reason"][unique][inv]]
        return CIRRows(
            row_ids=ids,
            offsets=requested,
            reason=reasons,
            path_width=self.shape[-1],
            carrier_hz=self.carrier_hz,
            bandwidth_hz=self.bandwidth_hz,
            **values,
        )


def _source(ref: TruthRef) -> dict:
    return {"truth_id": ref.truth_id, "manifest_sha256": ref.manifest_sha256}


def _blocks(shape: tuple[int, ...], size: int):
    nt, n, ra, ta, _ = shape
    pairs = ra * ta
    for time in range(nt):
        for first in range(0, n, size):
            last = min(first + size, n)
            yield (time, slice(first, last)), (time * n + first) * pairs, (time * n + last) * pairs


def _select(source: h5py.File, sl: tuple[int, slice]) -> tuple[np.ndarray, dict]:
    g = source["channel/cir"]
    valid = g["valid"][sl]
    path_index = np.flatnonzero(valid).astype(np.int64, copy=False)
    if len(path_index):
        path_index %= valid.shape[-1]
    return valid.sum(axis=-1, dtype=np.int64).ravel(), {
        "path_index": path_index,
        "coefficients": g["coefficients"][sl][valid],
        "delays_s": g["delays_s"][sl][valid],
    }


def _reason(counts: np.ndarray, geometry: np.ndarray, pairs: int) -> np.ndarray:
    return np.where(counts > 0, 0, np.where(np.repeat(geometry, pairs), 2, 1)).astype(np.uint8)


def _write(h: h5py.File, t: h5py.File, ref: TruthRef, block_links: int) -> None:
    h.attrs.update(
        contract_name=_CONTRACT,
        schema_version=_VERSION,
        index_order=_ORDER,
        coefficient_reference=_REFERENCE,
        gain_normalization="none",
        **_source(ref),
    )
    for key in sorted(_META):
        group, name = key.split("/")
        t.copy(key, h.require_group(group), name=name)
    source = t["channel/cir"]
    shape = source["valid"].shape
    n = prod(shape[:-1])
    g = h.create_group("cir")
    g["dense_shape"] = np.asarray(shape, np.int64)
    offsets = g.create_dataset("offsets", (n + 1,), dtype="i8")
    offsets[0] = 0
    reasons = g.create_dataset("reason", (n,), dtype="u1")
    for key in _PAYLOAD:
        dtype = np.int64 if key == "path_index" else source[key].dtype
        ds = g.create_dataset(key, (0,), maxshape=(None,), dtype=dtype, chunks=(8192,))
        if key == "delays_s":
            ds.attrs["unit"] = "s"
    position = 0
    for sl, begin, end in _blocks(shape, block_links):
        counts, values = _select(t, sl)
        offsets[begin + 1 : end + 1] = position + np.cumsum(counts)
        reasons[begin:end] = _reason(counts, t["quality/geometric_exists"][sl[1]], prod(shape[2:4]))
        stop = position + len(values["path_index"])
        for key, array in values.items():
            ds = g[key]
            ds.resize((stop,))
            if stop > position:
                ds[position:stop] = array
        position = stop


def _validate(h: h5py.File, source: dict, truth: h5py.File | None, block_links: int) -> None:
    expected = _META | {f"cir/{k}" for k in (*_PAYLOAD, "dense_shape", "offsets", "reason")}
    _require(_contents(h) == expected, "invalid compact fields")
    for key, value in dict(
        contract_name=_CONTRACT,
        schema_version=_VERSION,
        index_order=_ORDER,
        coefficient_reference=_REFERENCE,
        gain_normalization="none",
        **source,
    ).items():
        _require(h.attrs.get(key) == value, f"compact metadata: {key}")
    g = h["cir"]
    raw = g["dense_shape"][:]
    _require(
        raw.dtype == np.int64 and raw.shape == (5,) and (raw[:4] > 0).all() and raw[4] >= 0,
        "invalid compact shape",
    )
    shape = tuple(map(int, raw))
    nt, n, ra, ta, width = shape
    if truth is not None:
        _require(
            "channel/cir" in truth and truth["channel/cir/valid"].shape == shape,
            "source CIR shape mismatch",
        )
        for key in _META:
            _require(np.array_equal(h[key][()], truth[key][()]), f"source mismatch: {key}")
        for key in ("coefficients", "delays_s"):
            _require(g[key].dtype == truth["channel/cir/" + key].dtype, "source precision mismatch")
    time = h["axes/time_s"][:]
    frequencies = h["axes/frequencies_hz"][:]
    fc = h["axes/carrier_hz"][()]
    bw = h["axes/bandwidth_hz"][()]
    _require(
        time.shape == (nt,)
        and time[0] == 0
        and np.isfinite(time).all()
        and (np.diff(time) > 0).all()
        and 0 < fc < np.inf
        and 0 < bw < np.inf
        and frequencies.ndim == 1
        and frequencies.size > 0
        and (frequencies > 0).all()
        and (np.diff(frequencies) > 0).all()
        and (abs(frequencies - fc) <= bw / 2 + 1e-5).all()
        and h["axes/delay_reference"].asstr()[()] == "absolute"
        and g["delays_s"].attrs.get("unit") == "s",
        "invalid compact physical axes",
    )
    scenes = h["links/scene_id"].asstr()[:]
    _require(
        scenes.shape == (n,)
        and bool(scenes[0])
        and np.all(scenes == scenes[0])
        and h["links/direction"].asstr()[()] in {"uplink", "downlink"}
        and h["quality/geometric_exists"].shape == h["quality/path_count"].shape == (n,)
        and h["quality/geometric_exists"].dtype.kind == "b"
        and h["quality/path_count"].dtype.kind in "iu",
        "invalid compact scene or quality",
    )
    links = h["links/link_id"][:]
    tx, rx = h["links/tx_id"][:], h["links/rx_id"][:]
    _require(
        links.shape == tx.shape == rx.shape == (n,)
        and all(a.dtype.kind in "iu" and (a >= 0).all() for a in (tx, rx, links))
        and (tx < 2**31).all()
        and (rx < 2**32).all()
        and len(np.unique(links)) == n
        and np.array_equal(links, (tx.astype(np.int64) << 32) | rx.astype(np.int64))
        and response_port_count(h, "rx") == ra
        and response_port_count(h, "tx") == ta,
        "invalid compact endpoints",
    )
    size = len(g["coefficients"])
    _require(
        all(g[k].shape == (size,) for k in _PAYLOAD)
        and g["path_index"].dtype == np.int64
        and g["coefficients"].dtype.kind == "c"
        and g["delays_s"].dtype.kind == "f",
        "invalid compact payload",
    )
    offsets, reasons = g["offsets"], g["reason"]
    _require(
        offsets.dtype == np.int64
        and offsets.shape == (nt * n * ra * ta + 1,)
        and offsets[0] == 0
        and offsets[-1] == size
        and reasons.shape == (nt * n * ra * ta,)
        and reasons.dtype == np.uint8,
        "invalid compact offsets",
    )
    for sl, begin, end in _blocks(shape, block_links):
        bounds = offsets[begin : end + 1]
        _require(
            (bounds >= 0).all() and (bounds <= size).all() and (bounds[1:] >= bounds[:-1]).all(),
            "nonmonotonic compact offsets",
        )
        counts = np.diff(bounds)
        geometry = h["quality/geometric_exists"][sl[1]]
        _require(
            np.array_equal(reasons[begin:end], _reason(counts, geometry, ra * ta)),
            "wrong compact empty reason",
        )
        packed = slice(bounds[0], bounds[-1])
        idx = g["path_index"][packed]
        _require((idx >= 0).all() and (idx < width).all(), "path index outside source")
        if len(idx):
            # Each antenna pair retains its own mask. Boundaries may repeat.
            ordered = np.r_[True, idx[1:] > idx[:-1]]
            ordered[np.unique(bounds[:-1][counts > 0] - bounds[0])] = True
            _require(ordered.all(), "duplicate or unordered path index")
        per_link = counts.reshape(-1, ra * ta).sum(axis=1)
        keys = np.repeat(np.arange(len(geometry)), per_link)
        active = np.unique(keys * width + idx)
        path_counts = np.bincount(active // max(1, width), minlength=len(geometry))
        _require(
            np.array_equal(geometry, path_counts > 0)
            and np.array_equal(h["quality/path_count"][sl[1]], path_counts),
            "invalid compact path counts",
        )
        a, tau = g["coefficients"][packed], g["delays_s"][packed]
        _require(
            np.isfinite(a).all() and np.isfinite(tau).all() and (tau >= 0).all(),
            "invalid compact path value",
        )
        if truth is not None:
            expected_counts, values = _select(truth, sl)
            _require(
                np.array_equal(counts, expected_counts)
                and all(
                    np.array_equal(values[k], arr)
                    for k, arr in zip(_PAYLOAD, (idx, a, tau), strict=True)
                ),
                "active paths differ from parent",
            )


def _truth(ref: TruthRef) -> dict:
    recipe = json.loads((ref.directory / "manifest.json").read_bytes())["recipe"]
    _require(
        recipe.get("coefficient_reference") == _REFERENCE
        and recipe.get("gain_normalization") == "none",
        "unsupported phase or gain reference",
    )
    return recipe


def publish_compact_cir(truth_dir: Path, output_dir: Path, *, block_links: int = 16) -> Path:
    """Create a new archive. Validate every active value before making it visible."""
    _require(
        isinstance(block_links, int) and not isinstance(block_links, bool) and block_links > 0,
        "block_links must be positive",
    )
    ref = open_truth(truth_dir)
    output = Path(output_dir)
    _require(not output.resolve().is_relative_to(ref.directory), "archive must be outside truth")
    recipe = _truth(ref)
    with publication(output) as target:
        path = target / _FILE
        with open_h5_read(ref.directory / "truth.h5") as truth:
            _require("channel/cir" in truth, "published CIR required")
            with h5py.File(path, "x") as h:
                _write(h, truth, ref, block_links)
            with open_h5_read(path) as h:
                _validate(h, _source(ref), truth, block_links)
        _require(open_truth(truth_dir) == ref, "source changed during compaction")
        record = {
            "contract_name": _CONTRACT,
            "schema_version": _VERSION,
            "source": _source(ref),
            "file": {"name": _FILE, "sha256": checksum(path)},
            "reasons": list(_REASONS),
            "producer": {
                "source_sha256": checksum(Path(__file__)),
                "numpy": np.__version__,
                "h5py": h5py.__version__,
            },
            "recipe_sha256": digest(recipe),
        }
        record["archive_id"] = digest(record)
        write_record(target / "manifest.json", record)
    return output.resolve()


@contextmanager
def open_compact_cir(directory: Path, *, truth_dir: Path | None = None) -> Iterator[CompactCIR]:
    """Verify integrity once per handle. Optionally compare against the original T."""
    directory = Path(directory)
    path = directory / _FILE
    manifest = directory / "manifest.json"
    _require(not path.is_symlink() and not manifest.is_symlink(), "indirect compact publication")
    record = json.loads(manifest.read_bytes())
    _require(
        record.get("archive_id") == digest({k: v for k, v in record.items() if k != "archive_id"})
        and record.get("contract_name") == _CONTRACT
        and record.get("schema_version") == _VERSION
        and record.get("reasons") == list(_REASONS)
        and record.get("file") == {"name": _FILE, "sha256": checksum(path)},
        "invalid compact manifest",
    )
    source = record["source"]
    _require(
        set(source) == {"truth_id", "manifest_sha256"}
        and all(
            isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
            for v in source.values()
        ),
        "invalid parent reference",
    )
    with ExitStack() as stack:
        truth = None
        if truth_dir is not None:
            ref = open_truth(truth_dir)
            _require(
                source == _source(ref) and digest(_truth(ref)) == record["recipe_sha256"],
                "wrong compact parent",
            )
            truth = stack.enter_context(open_h5_read(ref.directory / "truth.h5"))
        h = stack.enter_context(open_h5_read(path))
        _validate(h, source, truth, 16)
        yield CompactCIR(h)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-links", type=int, default=16)
    args = parser.parse_args()
    print(publish_compact_cir(args.truth, args.output, block_links=args.block_links))


if __name__ == "__main__":
    main()

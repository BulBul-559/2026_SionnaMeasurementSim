"""Stream verified, disjoint UE slices back to one ordinary TX-major truth file."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.domain.stages import TruthData, TruthRef
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_contract import PRODUCTS, TRUTH_KEYS
from sionna_measurement_sim.io.stage_store import _publish, open_truth

_STATIC = {
    "links/direction",
    "scene/coordinate_system",
    "scene/map_id",
    *(k for k in TRUTH_KEYS if k.startswith("axes/")),
    *(
        k
        for k in TRUTH_KEYS
        if k.startswith("devices/") and not k.endswith(("_positions_m", "_orientation_rad"))
    ),
}


_INTERACTIONS = {
    "paths/interaction_type",
    "paths/object_id",
    "paths/primitive_id",
    "paths/vertices_m",
}
_FILL = {
    "channel/cir/delays_s": -1,
    "paths/tau_s": -1,
    "paths/path_type": b"invalid",
    "paths/object_id": 2**32 - 1,
    "paths/primitive_id": 2**32 - 1,
}


@dataclass(frozen=True)
class Piece:
    ref: TruthRef
    ue_count: int


def _copy_range(src: h5py.Dataset, dst: h5py.Dataset, axis: int, start: int, stop: int, out: int):
    # Bound reads even for very large channel arrays. Never hold the assembled payload.
    if src.size == 0:
        return
    step = max(1, min(64, (8 << 20) // (src.nbytes // src.shape[axis])))
    for i in range(start, stop, step):
        width = min(step, stop - i)
        a = [slice(None)] * src.ndim
        a[axis] = slice(i, i + width)
        b = [slice(0, size) for size in src.shape]
        b[axis] = slice(out, out + width)
        dst[tuple(b)] = src[tuple(a)]
        out += width


def _layout(
    name: str, src: h5py.Dataset, total: int, paths: int, depth: int
) -> tuple[int, tuple[int, ...]]:
    axis = 1 if name in PRODUCTS["cfr"] | PRODUCTS["cir"] else 0
    shape = list(src.shape)
    shape[axis] = total
    if name.startswith("channel/cir/"):
        shape[4] = paths
    if name.startswith("paths/"):
        shape[3] = paths
        if name in _INTERACTIONS:
            shape[4] = depth
    return axis, tuple(shape)


def _write(h5: h5py.File, data: TruthData, pieces: Sequence[Piece], tx: np.ndarray, rx: np.ndarray):
    uplink = data.recipe["spec"]["direction"] == "uplink"
    ue, bs = (tx, rx) if uplink else (rx, tx)
    if (
        not pieces
        or any(p.ue_count < 1 for p in pieces)
        or sum(p.ue_count for p in pieces) != len(ue)
    ):
        raise ValueError("incomplete UE partition")
    keys = TRUTH_KEYS - {"meta/truth_id"}
    for product in data.products:
        keys = keys | PRODUCTS[product]
    paths = depth = 0
    if {"cir", "paths"}.intersection(data.products):
        for piece in pieces:
            with open_h5_read(piece.ref.directory / "truth.h5") as src:
                if "paths" in src:
                    # RT may return no interaction slots at all for an empty solve.
                    levels = {src[k].shape[4] for k in _INTERACTIONS}
                    if len(levels) != 1:
                        raise ValueError("incompatible interaction axes")
                    depth = max(depth, levels.pop())
                for key in ("channel/cir/valid", "paths/valid"):
                    if key in src:
                        paths = max(paths, src[key].shape[-1])
    offset = 0
    for piece in pieces:
        count = piece.ue_count
        rows = count * len(bs)
        with open_h5_read(piece.ref.directory / "truth.h5") as src:
            for key in sorted(keys):
                a = src[key]
                if key in _STATIC:
                    if not offset:
                        h5.require_group(key.partition("/")[0])
                        src.copy(key, h5, name=key)
                    elif not np.array_equal(a[()], h5[key][()]):
                        raise ValueError(f"mismatched constants: {key}")
                    continue
                axis, shape = _layout(key, a, len(tx) * len(rx), paths, depth)
                if a.shape[axis] != rows:
                    raise ValueError(f"wrong shard axis: {key}")
                if not offset:
                    # Missing paths have valid=False, zero gain and a negative delay sentinel.
                    fill = _FILL.get(key)
                    ds = h5.create_dataset(key, shape, dtype=a.dtype, fillvalue=fill)
                    ds.attrs.update(a.attrs)
                ds = h5[key]
                if ds.dtype != a.dtype or ds.shape != shape or dict(ds.attrs) != dict(a.attrs):
                    raise ValueError(f"mismatched layout: {key}")
                if uplink:
                    _copy_range(a, ds, axis, 0, rows, offset * len(bs))
                else:
                    for i in range(len(bs)):
                        _copy_range(a, ds, axis, i * count, (i + 1) * count, i * len(ue) + offset)
        offset += count
    for role, expected in [("tx", tx[:, None]), ("rx", rx[None, :])]:
        if not np.all(h5[f"links/{role}_id"][:].reshape(len(tx), len(rx)) == expected):
            raise ValueError("merged endpoint plan mismatch")


def publish_assembled(
    directory: Path,
    data: TruthData,
    pieces: Sequence[Piece],
    tx: np.ndarray,
    rx: np.ndarray,
    recheck: Callable[[], None],
) -> TruthRef:
    """Recheck sources after the last read, before exposing any file at the final path."""

    def stream(h5: h5py.File):
        _write(h5, data, pieces, tx, rx)
        recheck()

    _publish(directory, data, stream=stream)
    return open_truth(directory)

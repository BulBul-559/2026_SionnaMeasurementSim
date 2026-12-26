"""Atomic, ordered publication of bounded receive-frame blocks in the V3 layout."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.domain.stages import ObservationData, ObsRef
from sionna_measurement_sim.io.stage_alignment import planned_ids
from sionna_measurement_sim.io.stage_contract import JOINT_ORDERS
from sionna_measurement_sim.io.stage_store import _attributes, _publish, _put, open_obs, open_truth


def _shared(name: str) -> bool:
    return name.startswith(("axes/", "resources/")) or (
        name.startswith("sampling/")
        and name
        not in {"sampling/record_bounds", "sampling/cp_sufficient", "sampling/window_offset"}
    )


def publish_blocks(
    directory: Path,
    first: ObservationData,
    remaining: Iterator[ObservationData],
    count: int,
    *,
    replay: ObsRef | None = None,
) -> ObsRef:
    """Publish exactly one ordered observation, or leave no visible partial output."""
    if Path(directory).resolve().is_relative_to(first.parent.directory):
        raise ValueError("observation publication must be separate from parent")
    if replay and Path(directory).resolve().is_relative_to(replay.directory):
        raise ValueError("cannot publish inside replay input")
    joint = "members/link_id" in first.fields
    plan = planned_ids(first.recipe, count)

    def stream(h5: h5py.File) -> None:
        cursor = 0
        offsets = np.empty(count, np.int64) if "sampling/window_offset" in first.fields else None
        for block in chain((first,), remaining):
            fields = block.fields
            if (
                block.parent != first.parent
                or block.recipe != first.recipe
                or fields.keys() != first.fields.keys()
            ):
                raise ValueError("observation block changed recipe, parent or fields")
            ids = fields["index/observation_id"]
            stop = cursor + len(ids)
            expected = plan[cursor:stop]
            if not len(ids) or stop > count or not np.array_equal(ids, expected):
                raise ValueError("missing, duplicated or out-of-order observation frame")
            for name, value in fields.items():
                a = np.asarray(value)
                if _shared(name):
                    if not cursor:
                        _put(h5, name, a)
                    elif not np.array_equal(first.fields[name], a):
                        raise ValueError(f"observation grid changed: {name}")
                    continue
                if name == "sampling/window_offset":
                    if a.shape not in ((), (len(ids),)) or a.dtype.kind != "i":
                        raise ValueError("invalid block window")
                    offsets[cursor:stop] = a
                    continue
                if not a.ndim or len(a) != len(ids):
                    raise ValueError(f"wrong block length: {name}")
                if a.dtype.kind in "UO":
                    a = a.astype(h5py.string_dtype("utf-8"))
                if not cursor:
                    ds = h5.create_dataset(name, (count, *a.shape[1:]), dtype=a.dtype)
                    _attributes(ds, name)
                    if joint and name in JOINT_ORDERS:
                        ds.attrs["index_order"] = JOINT_ORDERS[name]
                ds = h5[name]
                if ds.dtype != a.dtype or ds.shape[1:] != a.shape[1:]:
                    raise ValueError(f"observation block layout changed: {name}")
                ds[cursor:stop] = a
            cursor = stop
        if cursor != count:
            raise ValueError("incomplete observation plan")
        if offsets is not None:
            _put(
                h5,
                "sampling/window_offset",
                offsets[0] if np.all(offsets == offsets[0]) else offsets,
            )
        if open_truth(first.parent.directory) != first.parent:
            raise ValueError("truth changed while computing observations")
        if replay is not None and open_obs(replay.directory, first.parent) != replay:
            raise ValueError("replay changed while computing observations")

    _publish(directory, first, stream=stream)
    return open_obs(directory, first.parent)

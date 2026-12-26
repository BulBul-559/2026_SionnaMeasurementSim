"""Plan shared uplink receptions before any receiver or shard is constructed.

Each plan is scoped to one truth publication. Group, member and observation IDs
are independent of source array order. Only member_index is storage-local.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np

_ID_FIELDS = ("observation_id", "group_id", "snapshot_id", "frame_id", "trial_id", "rx_id")
_MEMBER_FIELDS = ("member_tx_id", "member_link_id")


def _ids(name: str, values: Sequence[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if (
        arr.ndim != 1
        or not len(arr)
        or arr.dtype.kind not in "iu"
        or np.any(arr < 0)
        or int(arr.max()) > np.iinfo(np.int64).max
        or (
            isinstance(values, (list, tuple))
            and any(isinstance(x, (bool, np.bool_)) for x in values)
        )
    ):
        raise ValueError(f"{name} requires a nonempty vector of nonnegative int64 IDs")
    return arr.astype(np.int64, copy=False)


def _axis(name: str, values: Sequence[int] | np.ndarray) -> np.ndarray:
    axis = np.sort(_ids(name, values))
    if np.any(axis[1:] == axis[:-1]):
        raise ValueError(f"duplicate {name}")
    return axis


def _positive(value: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _scene(scene: str | np.ndarray, n: int) -> str:
    arr = np.asarray(scene)
    if arr.shape not in ((), (n,)):
        raise ValueError("scene ID must be scalar or parallel to the link table")
    names = set()
    for value in arr.reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("missing scene ID")
        names.add(str(value))
    if len(names) != 1:
        raise ValueError("mixed scenes in one uplink")
    return names.pop()


@dataclass(frozen=True, eq=False)
class JointPlan:
    """One row per shared reception. Members have shape [observation, user].

    Read source channels with H[snapshot_id[:,None], member_index]. Never pass
    membership, source positions or truth masks into a blind receiver.
    """

    scene_id: str
    observation_id: np.ndarray
    group_id: np.ndarray
    snapshot_id: np.ndarray
    frame_id: np.ndarray
    trial_id: np.ndarray
    rx_id: np.ndarray
    member_tx_id: np.ndarray
    member_link_id: np.ndarray
    member_index: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.observation_id)
        shape = self.member_link_id.shape
        if not n or len(shape) != 2 or shape[0] != n or not shape[1]:
            raise ValueError("invalid joint member table")
        for field in fields(self):
            if field.name == "scene_id":
                continue
            data = getattr(self, field.name)
            expected = (n,) if field.name in _ID_FIELDS else shape
            if data.shape != expected or data.dtype != np.int64 or np.any(data < 0):
                raise ValueError(f"invalid joint index: {field.name}")
            data.setflags(write=False)
        if not np.array_equal(self.member_link_id, (self.member_tx_id << 32) | self.rx_id[:, None]):
            raise ValueError("joint endpoint mismatch")

    def __len__(self) -> int:
        return len(self.observation_id)

    def shards(self, max_groups: int) -> Iterator[JointPlan]:
        """Slice only between groups. All rows retain their original global IDs."""
        size = _positive(max_groups, "max_groups")
        starts = np.r_[0, np.flatnonzero(np.diff(self.group_id)) + 1, len(self)]
        for k in range(0, len(starts) - 1, size):
            sl = slice(starts[k], starts[min(k + size, len(starts) - 1)])
            yield JointPlan(
                self.scene_id,
                **{
                    name: getattr(self, name)[sl]
                    for name in (*_ID_FIELDS, *_MEMBER_FIELDS, "member_index")
                },
            )

    def validate_index(self, index: Mapping[str, np.ndarray]) -> None:
        """Compare a persisted index in any row order against this complete plan.

        member_index is local to the physical source layout and is never required
        as an interchange key. Member column order defines the resource slots.
        """
        missing = set((*_ID_FIELDS, *_MEMBER_FIELDS)).difference(index)
        if missing:
            raise ValueError(f"missing joint associations: {sorted(missing)}")
        obs = _ids("observation_id", index["observation_id"])
        order = np.argsort(obs)
        for name in (*_ID_FIELDS, *_MEMBER_FIELDS):
            data = np.asarray(index[name])
            expected = getattr(self, name)
            if (
                data.dtype.kind not in "iu"
                or data.shape != expected.shape
                or len(obs) != len(self)
                or int(data.max()) > np.iinfo(np.int64).max
                or not np.array_equal(data[order].astype(np.int64, copy=False), expected)
            ):
                raise ValueError(f"invalid joint association: {name}")


def build_joint_plan(
    tx_id: np.ndarray,
    rx_id: np.ndarray,
    link_id: np.ndarray,
    *,
    scene_id: str | np.ndarray,
    groups: Sequence[Sequence[int]],
    snapshot_ids: Sequence[int] = (0,),
    frame_ids: Sequence[int] = (0,),
    trial_ids: Sequence[int] = (0,),
    direction: str = "uplink",
    snapshot_count: int | None = None,
    allow_subset: bool = False,
    expected_rx_ids: Sequence[int] | None = None,
) -> JointPlan:
    """Build a canonical dense joint plan from *global* truth endpoint IDs.

    Use the entire source link table. Explicit equal-width groups partition UEs
    unless allow_subset=True. A reception key is the tuple (scene, group,
    snapshot, frame, trial, rx). Shard the returned plan, never rebuild locally.
    """
    if direction != "uplink":
        raise ValueError("joint reception requires uplink truth")
    tx = _ids("tx_id", tx_id)
    rx = _ids("rx_id", rx_id)
    links = _ids("link_id", link_id)
    scene = _scene(scene_id, len(links))
    if not (tx.shape == rx.shape == links.shape):
        raise ValueError("unaligned endpoint vectors")
    if np.any(tx >= 2**31) or np.any(rx >= 2**32) or not np.array_equal((tx << 32) | rx, links):
        raise ValueError("link ID disagrees with global endpoints")
    order = np.argsort(links)
    sorted_links = links[order]
    if np.any(sorted_links[1:] == sorted_links[:-1]):
        raise ValueError("duplicate source link")
    transmitters, receivers = np.unique(tx), np.unique(rx)
    if expected_rx_ids is not None and not np.array_equal(
        _axis("expected_rx_id", expected_rx_ids), receivers
    ):
        raise ValueError("unexpected receiver coverage")
    if len(transmitters) * len(receivers) != len(links):
        raise ValueError("missing UE/RX source link")

    # Keep each user's resource slot stable even when a file or config is reordered.
    members = sorted(tuple(_axis("group UE", g)) for g in groups)
    if not members or len({len(g) for g in members}) != 1:
        raise ValueError("require nonempty equal-width groups")
    users = np.asarray(members, dtype=np.int64)
    chosen = np.unique(users)
    if len(chosen) != users.size:
        raise ValueError("UE appears in multiple groups")
    if not np.isin(chosen, transmitters).all():
        raise ValueError("missing requested global UE")
    if not allow_subset and len(chosen) != len(transmitters):
        raise ValueError("ungrouped source UE")
    snapshots = _axis("snapshot_id", snapshot_ids)
    if snapshot_count is not None and snapshots[-1] >= _positive(snapshot_count, "snapshot_count"):
        raise ValueError("snapshot outside truth time axis")
    axes = (
        np.arange(len(users), dtype=np.int64),
        snapshots,
        _axis("frame_id", frame_ids),
        _axis("trial_id", trial_ids),
        receivers,
    )
    group, snapshot, frame, trial, receiver = (
        a.ravel() for a in np.meshgrid(*axes, indexing="ij", copy=False)
    )
    user = users[group]
    member_links = (user << 32) | receiver[:, None]
    indices = order[np.searchsorted(sorted_links, member_links)].astype(np.int64, copy=False)
    return JointPlan(
        scene_id=scene,
        observation_id=np.arange(len(group), dtype=np.int64),
        group_id=group,
        snapshot_id=snapshot,
        frame_id=frame,
        trial_id=trial,
        rx_id=receiver,
        member_tx_id=user,
        member_link_id=member_links,
        member_index=indices,
    )

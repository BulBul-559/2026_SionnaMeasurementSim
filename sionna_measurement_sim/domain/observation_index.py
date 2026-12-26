"""Physical link selection for independent and joint receiver frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sionna_measurement_sim.domain.channel_ops import payload_seeds


@dataclass(frozen=True)
class FrameIndex:
    index: dict[str, np.ndarray]
    scenes: np.ndarray
    noise_keys: np.ndarray
    member_rows: np.ndarray | None = None

    @property
    def joint(self) -> bool:
        return self.member_rows is not None

    @property
    def links(self):
        return self.index["members/link_id" if self.joint else "index/link_id"]

    @property
    def snapshots(self):
        return self.index["index/snapshot_id"]

    def gather(self, array: np.ndarray) -> np.ndarray:
        """[time*link,rx_ant,tx_ant,K] to [frame,rx_ant,stream,K]."""
        if not self.joint:
            return array
        if array.shape[2] != 1:
            raise ValueError("joint sounding requires one antenna per UE")
        return array[self.member_rows, :, 0, :].transpose(0, 2, 1, 3)

    @property
    def physical_rows(self) -> np.ndarray:
        """Flat snapshot-major truth rows. Both members of a shared frame stay together."""
        if self.member_rows is not None:
            return self.member_rows
        return self.index["index/observation_id"]

    def subset(self, selected: slice) -> FrameIndex:
        return FrameIndex(
            {k: v[selected] for k, v in self.index.items()},
            self.scenes[selected],
            self.noise_keys[selected],
            None if self.member_rows is None else self.member_rows[selected],
        )

    def seeds(self, seed: int):
        if not self.joint:
            return payload_seeds(seed, self.scenes, self.links, self.snapshots)
        # A UE transmits one transport block, shared across its receivers.
        tx = self.index["members/tx_id"]
        return (
            np.asarray(
                payload_seeds(
                    seed,
                    np.repeat(self.scenes, tx.shape[1]),
                    tx.ravel(),
                    np.repeat(self.snapshots, tx.shape[1]),
                ),
                dtype=np.uint64,
            )
            .reshape(tx.shape)
            .tolist()
        )


def frame_ranges(count: int, block_frames: int):
    """Partition the plan, never a transport block, symbol or multi-user frame."""
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer")
    if count < 1:
        raise ValueError("empty receive plan")
    for start in range(0, count, block_frames):
        yield slice(start, min(count, start + block_frames))


def plan_frames(spec, tx, rx, links, scene_ids, nt):
    n = nt * len(links)
    groups = getattr(spec, "groups", None)
    requested = {x.tx_id for x in getattr(spec, "tx_effects", ())}
    available = set(tx) if groups is None else {x for group in groups for x in group}
    if requested - available:
        raise ValueError("unknown TX chain device in selected plan")
    slot = getattr(getattr(spec, "srs", None), "slot_number", 0)
    if groups is None:
        ids = np.tile(links, nt)
        return FrameIndex(
            {
                "index/observation_id": np.arange(n),
                "index/link_id": ids,
                "index/rx_id": np.tile(rx, nt),
                "index/snapshot_id": np.repeat(np.arange(nt), len(links)),
                "index/trial_id": np.full(n, spec.trial_id),
                "index/frame_id": np.full(n, slot),
            },
            np.tile(scene_ids, nt),
            ids,
        )

    from sionna_measurement_sim.domain.joint import build_joint_plan

    p = build_joint_plan(
        tx,
        rx,
        links,
        scene_id=scene_ids,
        groups=groups,
        snapshot_ids=tuple(range(nt)),
        frame_ids=(slot,),
        trial_ids=(spec.trial_id,),
        direction="uplink",
        snapshot_count=nt,
    )
    data = {
        "index/" + k: getattr(p, k)
        for k in ("observation_id", "rx_id", "snapshot_id", "frame_id", "trial_id", "group_id")
    }
    data.update({"members/tx_id": p.member_tx_id, "members/link_id": p.member_link_id})
    # Stable device IDs identify a receiver draw even if other groups are reordered.
    keys = np.array(
        [f"{int(a)}-{int(b)}-{int(r)}" for (a, b), r in zip(p.member_tx_id, p.rx_id, strict=True)]
    )
    import hashlib

    ids = np.array(
        [int.from_bytes(hashlib.sha256(k.encode()).digest()[:8], "big") for k in keys],
        dtype=np.uint64,
    )
    return FrameIndex(
        data,
        scene_ids[p.member_index[:, 0]],
        ids,
        p.snapshot_id[:, None] * len(links) + p.member_index,
    )

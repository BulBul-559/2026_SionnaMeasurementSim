"""Pure NumPy joint uplink scheduling tests. The labels are deliberately nonlocal."""

import numpy as np
import pytest

from sionna_measurement_sim.domain.joint import build_joint_plan

_TX = np.repeat([41, 3, 98, 9], 2)
_RX = np.tile([51, 7], 4)
_LINK = (_TX << 32) | _RX
_GROUPS = ((98, 3), (41, 9))
_KEYS = (
    "observation_id",
    "group_id",
    "snapshot_id",
    "frame_id",
    "trial_id",
    "rx_id",
    "member_tx_id",
    "member_link_id",
)


def _build(order=slice(None), **kwargs):
    params = dict(
        scene_id=np.repeat("room9", len(_LINK))[order],
        groups=_GROUPS,
        snapshot_ids=(3, 0),
        snapshot_count=4,
        frame_ids=[8, 2],
        trial_ids=[7, 6],
    )
    return build_joint_plan(_TX[order], _RX[order], _LINK[order], **(params | kwargs))


def test_shared_grid_has_exactly_one_row_per_key():
    p = _build()
    assert p.scene_id == "room9"
    assert len(p) == 2 * 2 * 2 * 2 * 2
    assert p.member_index.shape == (len(p), 2)
    np.testing.assert_array_equal(p.observation_id, np.arange(len(p)))
    expected = np.array(
        [
            (g, s, f, t, r)
            for g in (0, 1)
            for s in (0, 3)
            for f in (2, 8)
            for t in (6, 7)
            for r in (7, 51)
        ]
    )
    actual = np.column_stack((p.group_id, p.snapshot_id, p.frame_id, p.trial_id, p.rx_id))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(p.member_tx_id, np.repeat([[3, 98], [9, 41]], 16, axis=0))
    np.testing.assert_array_equal(_TX[p.member_index], p.member_tx_id)
    np.testing.assert_array_equal(_LINK[p.member_index], p.member_link_id)
    for field in (*_KEYS, "member_index"):
        assert getattr(p, field).dtype == np.int64
        assert not getattr(p, field).flags.writeable


def test_order_sharding_and_coverage():
    reference = _build()
    order = np.array([2, 4, 1, 7, 5, 0, 6, 3])
    p = _build(
        order,
        groups=((9, 41), (3, 98)),
        trial_ids=[6, 7],
        frame_ids=[2, 8],
        snapshot_ids=[0, 3],
        scene_id=np.repeat(b"room9", 8),
    )
    for field in _KEYS:
        np.testing.assert_array_equal(getattr(p, field), getattr(reference, field))
    signal = np.arange(4 * len(_LINK)).reshape(4, -1)
    aligned = signal[reference.snapshot_id[:, None], reference.member_index]
    np.testing.assert_array_equal(signal[:, order][p.snapshot_id[:, None], p.member_index], aligned)
    chunks = list(p.shards(1))
    assert len(chunks) == 2
    assert len(list(p.shards(3))) == 1
    assert all(np.unique(c.group_id).size == 1 for c in chunks)
    for field in (*_KEYS, "member_index"):
        np.testing.assert_array_equal(
            np.concatenate([getattr(c, field) for c in chunks]), getattr(p, field)
        )
    with pytest.raises(ValueError):
        list(p.shards(0))


def test_subset_only_when_explicit():
    p = _build(groups=((98, 3),), allow_subset=True, scene_id="room9")
    assert len(p) == 16
    np.testing.assert_array_equal(p.member_tx_id, np.tile([3, 98], (16, 1)))


@pytest.mark.parametrize(
    "options",
    [
        {"scene_id": ["room1", "room2"] * 4},
        {"scene_id": "   "},
        {"scene_id": ["room1"]},
        {"direction": "downlink"},
        {"groups": ()},
        {"groups": ((3, 3), (9, 41))},
        {"groups": ((41, 9), (9, 3))},
        {"groups": ((3, 98),)},
        {"groups": ((9, 41, 3), (98,))},
        {"groups": ((0, 1), (2, 3))},
        {"groups": ((3, True), (41, 9))},
        {"snapshot_ids": (0, 4)},
        {"snapshot_count": 0},
        {"frame_ids": [1, 1]},
        {"trial_ids": []},
        {"frame_ids": [1.2]},
        {"trial_ids": [-1]},
        {"snapshot_ids": [0, 0]},
        {"trial_ids": np.array([2**63], dtype=np.uint64)},
    ],
)
def test_invalid_recipe(options):
    with pytest.raises(ValueError):
        _build(**options)


def test_no_local_renumbering_or_partial_group():
    with pytest.raises(ValueError, match="global endpoints"):
        build_joint_plan(_TX % 10, _RX, _LINK, scene_id="x", groups=_GROUPS)
    with pytest.raises(ValueError, match="missing UE/RX"):
        _build(np.arange(7))
    with pytest.raises(ValueError, match="duplicate source"):
        _build(np.r_[np.arange(7), 0])
    with pytest.raises(ValueError, match="missing requested"):
        _build(np.arange(6))
    with pytest.raises(ValueError, match="unaligned"):
        build_joint_plan(_TX[:-1], _RX, _LINK, scene_id="x", groups=_GROUPS)


def test_identity_bit_limits():
    tx = np.array([0, 2**31 - 1])
    rx = np.array([2**32 - 1] * 2)
    p = build_joint_plan(tx, rx, (tx << 32) | rx, scene_id="x", groups=(tx,))
    assert p.member_link_id[0, 1] == np.iinfo(np.int64).max
    with pytest.raises(ValueError, match="endpoints"):
        build_joint_plan(tx, rx + 1, (tx << 32) | rx, scene_id="x", groups=(tx,))


@pytest.mark.parametrize("field", _KEYS)
def test_index_validation_permuted_then_corrupted(field):
    p = _build()
    index = {k: getattr(p, k)[::-1].copy() for k in _KEYS}
    p.validate_index(index)
    index[field][0] += 1
    with pytest.raises(ValueError, match="association"):
        p.validate_index(index)


def test_full_missing_receiver_or_index_column():
    with pytest.raises(ValueError, match="receiver coverage"):
        _build(slice(0, None, 2), expected_rx_ids=[7, 51])
    with pytest.raises(ValueError, match="missing joint associations"):
        _build().validate_index({})


def test_no_float_rounding_at_int64_boundary():
    tx = np.array([0, 2**31 - 1])
    rx = np.array([2**32 - 1] * 2)
    p = build_joint_plan(tx, rx, (tx << 32) | rx, scene_id="x", groups=(tx,))
    index = {k: getattr(p, k).astype(np.uint64) for k in _KEYS}
    p.validate_index(index)
    index["member_link_id"][0, 1] -= 1
    with pytest.raises(ValueError, match="member_link_id"):
        p.validate_index(index)

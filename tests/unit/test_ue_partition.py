"""UE partition comparisons hold the physical request and endpoint identities fixed."""

from copy import deepcopy

import numpy as np
import pytest

from sionna_measurement_sim.benchmark.ue_partition import _recipes, compare


def test_partition_does_not_admit_other_seed_subset_or_backend():
    spec = dict(seed=42, direction="uplink", ue_indices=[1, 4])
    a = dict(recipe=dict(spec=spec, solver_backend="cpu"), producer={}, products=["cfr", "cir"])
    b = deepcopy(a)
    b["recipe"]["sharding"] = dict(
        policy="fixed_ue_solves_v1", seed_per_solve=42, parts=[dict(ue_indices=[i]) for i in (1, 4)]
    )
    assert _recipes(a, b) == [[1], [4]]
    for key, value in (
        ("seed_per_solve", 1),
        ("parts", [dict(ue_indices=[4]), dict(ue_indices=[1])]),
    ):
        c = deepcopy(b)
        c["recipe"]["sharding"][key] = value
        with pytest.raises(ValueError, match="partitions"):
            _recipes(a, c)
    b["recipe"]["solver_backend"] = "cuda"
    with pytest.raises(ValueError, match="propagation settings"):
        _recipes(a, b)


def test_diff_keeps_zero_link_and_local_ordinals():
    a = {
        k: np.arange(2)
        for k in (
            "axes/frequencies_hz",
            "links/link_id",
            "devices/tx_positions_m",
            "devices/rx_positions_m",
            "devices/tx_orientation_rad",
            "devices/rx_orientation_rad",
        )
    }
    a.update(
        {
            "axes/time_s": np.zeros(1),
            "links/tx_id": np.array([1, 4]),
            "links/rx_id": np.zeros(2, int),
            "channel/cfr": np.zeros((1, 2, 1, 1, 2), complex),
            "channel/cir/valid": np.zeros((1, 2, 1, 1, 2), bool),
            "quality/los_exists": np.zeros(2, bool),
            "quality/geometric_exists": np.zeros(2, bool),
        }
    )
    b = deepcopy(a)
    b["channel/cfr"][0, 1] = 1
    b["quality/geometric_exists"][1] = True
    b["channel/cir/valid"][0, 1] = True
    x, y = compare(a, b, [[1], [4]])
    assert x["second_db"] is None and x["first_slot"] == x["second_slot"] == 0
    assert y["geometric"] == [False, True] and y["valid_path_slots"] == [0, 2]
    assert y["first_slot"] == 1 and y["second_slot"] == 0 and y["relative_l2"] is None
    b["links/tx_id"][1] = 5
    with pytest.raises(ValueError, match="misaligned"):
        compare(a, b, [[1], [4]])

"""Historical GPU versus fresh CPU solves have distinct zero/nonzero populations."""

import numpy as np
import pytest

from sionna_measurement_sim.benchmark.vision_drift import differences, summarize


def test_relative_errors_exclude_zero_reference_and_track_phase():
    a = np.array([0, 0, 1, 2, 1], dtype="complex64")[:, None, None, None]
    b = np.array([0, 2, 0, 2j, 2], dtype="complex64")[:, None, None, None]
    vals = differences(a, b)
    assert vals[0] == dict(first_db=None, second_db=None, max_abs=0.0, relative_l2=None)
    assert vals[1]["relative_l2"] is None and vals[2]["relative_l2"] == 1
    assert vals[3]["relative_l2"] == pytest.approx(np.sqrt(2))
    assert vals[3]["first_db"] == vals[3]["second_db"]
    for k, v in enumerate(vals):
        v.update(
            first_pass=bool(a[k, 0, 0, 0]),
            second_pass=bool(b[k, 0, 0, 0]),
            old_record_db=v["first_db"] or 0,
        )
    stats = summarize(vals)
    assert stats["total"] == 5 and stats["common"] == 2 and stats["common_over_3db"] == 1
    assert stats["zero_to_nonzero"] == stats["nonzero_to_zero"] == 1
    assert stats["only_old"] == stats["only_new"] == 1
    assert stats["power_recheck_max_db"] == 0
    assert stats["common_median_abs_db"] == pytest.approx(10 * np.log10(2))


def test_empty_population_does_not_imply_perfect_agreement():
    summary = summarize([])
    assert summary["common_median_abs_db"] is None and summary["power_recheck_max_db"] is None


def test_different_axes_and_nonfinite_values_are_invalid():
    a = np.ones((4, 2, 3, 8), dtype="complex64")
    with pytest.raises(ValueError, match="mismatched"):
        differences(a, a.swapaxes(1, 2))
    b = a.copy()
    b[0, 1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        differences(a, b)

"""Physics diagnostics belong to the independent scorer, never to the receiver."""

import numpy as np
import pytest

from sionna_measurement_sim.app.evaluate import _Separation


def test_ratio_uses_each_matrix_once_and_excludes_silence():
    h = np.array([np.eye(2), [[1j, 2], [1j, 2]], np.diag([1e-4j, 1]), np.zeros((2, 2))])
    truth = h.reshape(2, 2, 2, 2).transpose(0, 2, 3, 1)
    together, split = _Separation(), _Separation()
    together.add(truth)
    for row in truth:
        split.add(row[None] * 1j)
    assert (
        together.result()
        == split.result()
        == {
            "matrices": 4,
            "silent": 1,
            "rank_deficient_active": 1,
            "min_ratio": 0,
            "max_ratio": 1,
        }
    )
    one = _Separation()
    one.add(truth[1:])
    assert one.minimum == pytest.approx(1e-4)
    assert one.deficient == 0


def test_silent_wide_and_nonfinite():
    s = _Separation()
    x = np.zeros((1, 1, 2, 2), np.complex64)
    s.add(x)
    assert s.silent == 2 and s.minimum is None and s.maximum is None
    x[:] = 1
    s.add(x)
    assert s.minimum == s.maximum == 0 and s.deficient == 2
    x[..., 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        s.add(x)

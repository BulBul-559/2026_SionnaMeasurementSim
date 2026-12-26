"""Full-grid reads reuse a validated dataset while its owning view retains the file."""

import h5py
import numpy as np
import pytest
from test_training_view import _index, _plan, _scene

from sionna_measurement_sim.io import channel_source as src
from sionna_measurement_sim.training.stage_view import TrainingView


def test_grid_binds_once_per_handle_and_rebinds_after_eviction(tmp_path, monkeypatch):
    _, a = _scene(tmp_path)
    _, b = _scene(tmp_path, "reserve", "b")
    output, pin = _index(_plan(tmp_path, a, b), "truth")
    reads = []
    calls = []
    original = src._read_rows
    match = src.frequency_indices

    def trace(ds, rows, bins=None):
        reads.append(bins)
        return original(ds, rows, bins)

    def bind(*args):
        calls.append(1)
        return match(*args)

    monkeypatch.setattr(src, "_read_rows", trace)
    monkeypatch.setattr(src, "frequency_indices", bind)
    view = TrainingView(output, pin, split="train", max_open=1)
    with view:
        aa = view.read([15, 0, 1, 1])
        np.testing.assert_array_equal(view.read([0, 15, 0]).cfr, aa.cfr[[1, 0, 1]])
        assert len(calls) == 1
        view.read([16, 17])
        np.testing.assert_array_equal(view.read([15, 0, 1, 1]).cfr, aa.cfr)
        assert len(calls) == 3 and len(view._bands) == 1
    assert not view._bands
    with view:
        view.read([1])
    assert len(calls) == 4 and reads == [None] * 5


def test_full_grid_rejects_subset_wrong_frequency_and_retains_reference(tmp_path):
    t, _ = _scene(tmp_path)
    with h5py.File(t.directory / "truth.h5", "r") as h:
        f = h["axes/frequencies_hz"][:]
        with pytest.raises(ValueError):
            src.FullBandCFR(h, f[:-1])
        with pytest.raises(ValueError):
            src.FullBandCFR(h, f + 0.1)
        with pytest.raises(ValueError):
            src.FullBandCFR(h, f[::-1])
        rows = np.array([9, 1, 0, 9])
        ref, kind = src.channel_at(h, f, rows=rows)
        assert kind == "exact_cfr"
        np.testing.assert_array_equal(src.FullBandCFR(h, f).read(rows), ref)
        subset, kind = src.channel_at(h, f[::2], rows=rows)
        np.testing.assert_array_equal(subset, ref[..., ::2])
        assert kind == "exact_cfr"

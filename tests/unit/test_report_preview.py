"""Reproducible bounded views and full-population legacy summaries."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.visualization.config import VisualizationRunConfig
from sionna_measurement_sim.visualization.preview import MAX_ELEMENTS
from sionna_measurement_sim.visualization.report import generate_visualization_report

_CFG = VisualizationRunConfig(dpi=50, random_seed=19, max_bs=2, sample_ue_count=3)


def _view(tmp_path, plot="auto", name="data"):
    result = generate_visualization_report(
        tmp_path / "test.h5",
        tmp_path / "out",
        _CFG,
        mode="dataset",
        dataset_path=name,
        plot_type=plot,
    )
    index = json.loads(Path(result["index_path"]).read_bytes())
    assert index["link_sampling"] == {"applied": False}
    assert Path(index["generated_files"][0]["path"]).stat().st_size
    return index["dataset_statistics"]["/" + name]


def test_budget_and_replay_windows(tmp_path, monkeypatch):
    values = np.arange(4 * MAX_ELEMENTS, dtype=float).reshape(2, 2, MAX_ELEMENTS)
    values[1, 1, -1] = np.inf
    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["data"] = values
        f["derived/link_valid_mask"] = [np.nan]
    requests = []
    original = h5py.Dataset.__getitem__

    def track(ds, key):
        assert ds.name == "/data"
        value = original(ds, key)
        requests.append(value.size)
        return value

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track)
    first = _view(tmp_path, "hist")
    assert sum(requests) == first["checked"] <= MAX_ELEMENTS
    assert first["scope"] == "sample" and first["total"] == values.size
    assert first["inf"] == first["nonfinite"] == 1
    assert first == _view(tmp_path, "hist")
    windows = first["view"]["start_count"]
    selected = np.concatenate([values.ravel()[i : i + n] for i, n in windows])
    hist = first["histogram"]
    np.testing.assert_array_equal(np.histogram(selected, bins=hist["edges"])[0], hist["counts"])


def test_strides_bound_heatmap(tmp_path):
    values = np.arange(2 * 513 * 360).reshape(2, 513, 360)
    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["data"] = values
    stats = _view(tmp_path, "heatmap")
    a, b, c = stats["view"]["axis_steps"]
    assert a == 0 and b * c > 1
    assert values[0, ::b, ::c].size == stats["checked"] <= MAX_ELEMENTS
    assert stats["scope"] == "sample"


def test_complex_phase_invalid_zero_and_empty(tmp_path):
    values = np.array(
        [0, *np.exp(1j * np.deg2rad([179, -179])), np.nan, np.inf, complex(np.nan, np.inf)]
    )
    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["data"] = values
        f["bad"] = [np.nan, np.inf, -np.inf]
        f["empty"] = np.zeros((0, 3))
        f["scalar"] = 0
    stats = _view(tmp_path)
    assert stats["nonfinite"] == 3 and stats["nan"] == stats["inf"] == 2
    assert stats["finite"] == 3 and stats["zero"] == 1 and stats["phase_count"] == 2
    assert abs(stats["phase_mean_rad"]) == pytest.approx(np.pi)
    assert stats["phase_resultant"] > 0.99
    assert _view(tmp_path, "hist", "bad")["finite"] == 0
    assert _view(tmp_path, "auto", "empty")["finite_fraction"] is None
    assert _view(tmp_path, "line", "scalar")["zero"] == 1


def test_summary_full_scan_including_offscreen_invalid(tmp_path, monkeypatch):
    values = np.arange(MAX_ELEMENTS * 3, dtype=float)
    values[9500:9503] = [np.nan, np.inf, -np.inf]
    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["evaluation/nmse_db"] = values
        f["derived/link_valid_mask"] = np.zeros((256, 1024), bool)
    original = h5py.Dataset.__getitem__

    def bounded(ds, key):
        values = original(ds, key)
        assert values.size <= MAX_ELEMENTS
        return values

    monkeypatch.setattr(h5py.Dataset, "__getitem__", bounded)
    report = generate_visualization_report(
        tmp_path / "test.h5", tmp_path / "full", _CFG, mode="full"
    )
    stats = report["dataset_statistics"]
    nmse = stats["/evaluation/nmse_db"]
    assert nmse["scope"] == "full_scan" and nmse["nonfinite"] == 3
    assert sum(nmse["histogram"]["counts"]) == values.size - 3
    mask = stats["/derived/link_valid_mask"]
    assert mask["checked"] == mask["zero"] == 256 * 1024
    assert mask["view"]["shown"] <= MAX_ELEMENTS
    assert stats["/derived/path_count"]["scope"] == "unavailable"


def _links(tmp_path, mask):
    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["topology/tx_positions_m"] = np.zeros((2, 3))
        f["topology/rx_positions_m"] = np.zeros((6, 3))
        if mask is not None:
            f["derived/link_valid_mask"] = mask
        f["channel/truth/cfr"] = np.ones((2, 6, 1, 1, 4), np.complex64)
    return generate_visualization_report(
        tmp_path / "test.h5", tmp_path / "links", _CFG, plots=("cfr_lines",)
    )


def test_valid_preference_reports_denominator_and_fallback(tmp_path):
    mask = np.zeros((2, 6), bool)
    mask[:, 4] = True
    one = _links(tmp_path, mask)
    assert one["selected_ue_indices"] == _links(tmp_path, mask)["selected_ue_indices"]
    assert 4 in one["selected_ue_indices"]
    p = one["link_sampling"]
    assert p["scope"] == "link_examples_only" and p["seed"] == 19
    assert p["ue_with_any_valid_selected_bs"] == 1 and p["ue_total"] == 6
    assert p["selected_valid_link_pairs"] == 2 and p["selected_link_pairs"] == 6
    assert p["fallback_ue_count"] == 2
    absent = _links(tmp_path, None)["link_sampling"]
    assert absent["policy"] == "random" and absent["selected_valid_link_pairs"] is None


@pytest.mark.parametrize("mask", [np.zeros((6, 2)), np.full((2, 6), np.nan), np.full((2, 6), 2)])
def test_invalid_mask_not_treated_as_valid(tmp_path, mask):
    with pytest.raises(ValueError, match="link_valid_mask"):
        _links(tmp_path, mask)

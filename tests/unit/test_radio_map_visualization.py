import json

import h5py
import matplotlib.image as mpimg
import numpy as np
import pytest

from sionna_measurement_sim.visualization.radio_map import (
    RadioMapRenderConfig,
    _idw_interpolate,
    _interpolate_idw_grid,
    _plot_samples_for_bs,
    generate_radio_map_heatmaps,
    load_radio_map_table,
    resolve_result_files,
)


def test_generate_sharded_radio_map_heatmaps(tmp_path):
    scene_dir = tmp_path / "data" / "scene_0000"
    floorplan_dir = scene_dir / "floorplan"
    label_dir = scene_dir / "label"
    floorplan_dir.mkdir(parents=True)
    label_dir.mkdir()
    label_path = label_dir / "label.json"
    label_path.write_text('{"bs_points": [], "ue_points": []}', encoding="utf-8")
    mpimg.imsave(floorplan_dir / "floorplan_1p60.png", np.ones((16, 16, 3), dtype=np.float32))
    (floorplan_dir / "meta.json").write_text(
        json.dumps({"origin_xy_m": [0.0, 0.0], "extent_xy_m": [4.0, 4.0]}),
        encoding="utf-8",
    )

    run_dir = tmp_path / "outputs" / "run"
    results_dir = run_dir / "results"
    manifest_dir = run_dir / "manifest"
    results_dir.mkdir(parents=True)
    manifest_dir.mkdir()
    result0 = results_dir / "result_000.h5"
    result1 = results_dir / "result_001.h5"
    _write_result(
        result0,
        ue_indices=[0, 1],
        ue_positions=[[0.5, 0.5, 1.6], [1.5, 0.5, 1.6]],
        rss=[[-70.0, -82.0], [-65.0, -78.0]],
    )
    _write_result(
        result1,
        ue_indices=[2],
        ue_positions=[[0.5, 1.5, 1.6]],
        rss=[[-74.0, -68.0]],
    )
    manifest = {
        "label_file": label_path.as_posix(),
        "results": [
            {"result_h5": result0.as_posix(), "shard_index": 0},
            {"result_h5": result1.as_posix(), "shard_index": 1},
        ],
    }
    (manifest_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    summary = generate_radio_map_heatmaps(
        run_dir,
        config=RadioMapRenderConfig(
            render_mode="both",
            grid_resolution_m=1.0,
            dpi=60,
            point_size=8.0,
        ),
    )

    assert summary["ue_count"] == 3
    assert summary["bs_count"] == 2
    assert len(summary["generated_files"]) == 4
    assert (run_dir / "figures" / "heatmaps" / "radio_map_bs_000_interpolated.png").exists()
    assert (run_dir / "figures" / "heatmaps" / "radio_map_bs_001_samples.png").exists()
    assert (run_dir / "figures" / "heatmaps" / "radio_map_values.csv").exists()
    files, _manifest = resolve_result_files(run_dir)
    table = load_radio_map_table(files, RadioMapRenderConfig())
    assert table.bs_positions_m.shape == (2, 3)
    np.testing.assert_allclose(table.bs_positions_m[:, :2], [[0.0, 0.0], [3.0, 0.0]])


def test_radio_map_plot_samples_render_invalid_links_as_floor_min(tmp_path):
    result = tmp_path / "result.h5"
    _write_result(
        result,
        ue_indices=[0, 1, 2],
        ue_positions=[[0.5, 0.5, 1.6], [1.5, 0.5, 1.6], [2.5, 0.5, 1.6]],
        rss=[[-80.0, -60.0], [-70.0, -30.0], [-90.0, -50.0]],
        valid=[[True, True], [True, False], [True, True]],
    )

    table = load_radio_map_table([result], RadioMapRenderConfig())
    _x, _y, values = _plot_samples_for_bs(table, bs_col=1, missing_value_dbm=-90.0)

    np.testing.assert_allclose(values, [-60.0, -90.0, -50.0])


def _write_result(path, *, ue_indices, ue_positions, rss, valid=None):
    valid_array = (
        np.ones((len(ue_indices), 2), dtype=np.bool_)
        if valid is None
        else np.asarray(valid, dtype=np.bool_)
    )
    with h5py.File(path, "w") as h5:
        link = h5.create_group("link")
        link.create_dataset("tx_role", data=np.bytes_("ue"))
        link.create_dataset("rx_role", data=np.bytes_("bs"))
        topology = h5.create_group("topology")
        topology.create_dataset("tx_positions_m", data=np.asarray(ue_positions, dtype=np.float32))
        topology.create_dataset(
            "rx_positions_m",
            data=np.asarray([[0.0, 0.0, 2.5], [3.0, 0.0, 2.5]], dtype=np.float32),
        )
        shard = h5.create_group("shard")
        shard.create_dataset("global_tx_indices", data=np.asarray(ue_indices, dtype=np.int64))
        shard.create_dataset("global_rx_indices", data=np.asarray([0, 1], dtype=np.int64))
        observation = h5.create_group("observation")
        observation.create_dataset("rssi_dbm", data=np.asarray(rss, dtype=np.float32)[None, ...])
        observation.create_dataset(
            "valid_mask",
            data=valid_array[None, ...],
        )


@pytest.mark.parametrize("display_floor", [-120.0, -140.0, -60.0])
def test_idw_excludes_display_floor_even_when_equal_to_valid_rss(tmp_path, display_floor):
    result = tmp_path / "result.h5"
    _write_result(
        result,
        ue_indices=[0, 1],
        ue_positions=[[0, 0, 1], [2, 0, 1]],
        rss=[[-60, -50], [-20, -40]],
        valid=[[True, True], [False, True]],
    )
    table = load_radio_map_table([result], RadioMapRenderConfig())
    x, y, values = _plot_samples_for_bs(table, bs_col=0, missing_value_dbm=display_floor)
    np.testing.assert_array_equal(np.asarray(values), [-60, display_floor])
    np.testing.assert_array_equal(np.ma.getmaskarray(values), [False, True])
    grid, extent = _interpolate_idw_grid(x, y, values, resolution_m=1, neighbors=2, power=2)
    np.testing.assert_array_equal(grid, [[-60, -60, -60]])
    assert extent == (-0.5, 2.5, -0.5, 0.5)
    limited, _ = _interpolate_idw_grid(
        x, y, values, resolution_m=1, neighbors=2, power=2, max_extrapolation_m=1
    )
    np.testing.assert_array_equal(limited, [[-60, -60, np.nan]])
    np.testing.assert_array_equal(table.rss_dbm[:, 0], [-60, -20])


def test_idw_applies_radius_to_each_valid_neighbour_and_preserves_holes():
    points = np.array([[0, 0], [1, 0], [3, 0], [4, 0]], float)
    values = np.ma.array([-60, -140, np.nan, -80], mask=[False, True, False, False])
    out = _idw_interpolate(points, values, points, neighbors=4, power=2, max_extrapolation_m=1.0)
    np.testing.assert_array_equal(out, [-60, -60, -80, -80])
    exact = _idw_interpolate(points, values, points, neighbors=4, power=2, max_extrapolation_m=0)
    np.testing.assert_array_equal(exact, [-60, np.nan, np.nan, -80])
    assert np.isnan(
        _idw_interpolate(points, np.ma.masked_all(4), points, neighbors=3, power=2)
    ).all()


@pytest.mark.parametrize("radius", [-1, np.inf, np.nan])
def test_reject_invalid_radius(radius):
    with pytest.raises(ValueError, match="max_extrapolation_m"):
        RadioMapRenderConfig(max_extrapolation_m=radius)


def test_valid_mask_tracks_selected_snapshot_and_rejects_wrong_shape(tmp_path):
    result = tmp_path / "result.h5"
    _write_result(result, ue_indices=[0], ue_positions=[[0, 0, 1]], rss=[[-60, -30]])
    with h5py.File(result, "r+") as h5:
        del h5["observation/rssi_dbm"], h5["observation/valid_mask"]
        h5["observation/rssi_dbm"] = [[[-60, -30]], [[-40, -90]]]
        h5["observation/valid_mask"] = [[[False, True]], [[True, False]]]
    table = load_radio_map_table([result], RadioMapRenderConfig(snapshot_index=1))
    np.testing.assert_array_equal(table.valid_mask, [[True, False]])
    np.testing.assert_array_equal(table.rss_dbm, [[-40, -90]])
    with h5py.File(result, "r+") as h5:
        del h5["observation/valid_mask"]
        h5["observation/valid_mask"] = np.ones((3, 3), bool)
    with pytest.raises(ValueError, match="does not match RSS"):
        load_radio_map_table([result], RadioMapRenderConfig())


def test_cli_draws_distinct_missing_layer_without_fictitious_scale(tmp_path, monkeypatch, capsys):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from scripts.plot_radio_map_heatmaps import main

    result = tmp_path / "source.h5"
    _write_result(
        result,
        ue_indices=[0, 1],
        ue_positions=[[0.5, 0.5, 1], [1.5, 0.5, 1]],
        rss=[[-30, -50], [-70, -80]],
        valid=[[False, False], [False, False]],
    )
    image = tmp_path / "floor.png"
    meta = tmp_path / "meta.json"
    mpimg.imsave(image, np.ones((12, 12, 3)))
    meta.write_text(json.dumps({"extent_xy_m": [4, 4]}))
    layers = []
    scatter = Axes.scatter

    def track(axis, x, y, **kw):
        if kw.get("label") == "No valid RSS":
            layers.append((list(x), kw["marker"]))
            assert "c" not in kw and "cmap" not in kw
        return scatter(axis, x, y, **kw)

    monkeypatch.setattr(Axes, "scatter", track)
    monkeypatch.setattr(Figure, "colorbar", lambda *a, **kw: pytest.fail("no measurement"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_radio_map_heatmaps",
            str(result),
            "--mode",
            "both",
            "--dpi",
            "50",
            "--output-dir",
            str(tmp_path / "maps"),
            "--floorplan-image",
            str(image),
            "--floorplan-meta",
            str(meta),
            "--max-extrapolation-m",
            "0.75",
        ],
    )
    assert main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["max_extrapolation_m"] == 0.75
    assert summary["missing_link_count"] == 4
    assert summary["rss_dbm"] == {"count": 0, "min": None, "max": None, "mean": None}
    assert len(summary["generated_files"]) == 4
    assert layers == [([0.5, 1.5], "x")] * 4


def test_rendered_grid_keeps_cells_outside_radius_transparent(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    from sionna_measurement_sim.visualization.radio_map import _plot_one_radio_map

    result = tmp_path / "result.h5"
    _write_result(
        result,
        ue_indices=[0, 1],
        ue_positions=[[0, 0, 1], [2, 0, 1]],
        rss=[[-60, -50], [-20, -40]],
        valid=[[True, True], [False, True]],
    )
    table = load_radio_map_table([result], RadioMapRenderConfig())
    x, y, values = _plot_samples_for_bs(table, bs_col=0, missing_value_dbm=-120)
    images = []
    imshow = Axes.imshow

    def track(axis, array, **kw):
        layer = imshow(axis, array, **kw)
        if kw.get("origin") == "lower":
            images.append(layer)
        return layer

    monkeypatch.setattr(Axes, "imshow", track)
    _plot_one_radio_map(
        np.ones((2, 4, 3)),
        (-1, 3, -1, 1),
        x,
        y,
        values,
        title="RSS",
        output_path=tmp_path / "map.png",
        mode="interpolated",
        bs_index=0,
        bs_position_m=table.bs_positions_m[0],
        vmin=-70,
        vmax=-50,
        config=RadioMapRenderConfig(grid_resolution_m=1, max_extrapolation_m=1, dpi=50),
    )
    assert len(images) == 1 and images[0].get_interpolation() == "nearest"
    rendered = images[0].get_array()
    np.testing.assert_array_equal(rendered.compressed(), [-60, -60])
    np.testing.assert_array_equal(np.ma.getmaskarray(rendered), [[False, False, True]])
    assert images[0].get_cmap().get_bad()[-1] == 0

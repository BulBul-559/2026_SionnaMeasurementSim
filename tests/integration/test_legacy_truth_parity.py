"""One frozen CPU recipe through the historical RT and independent V3 entry points."""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec
from sionna_measurement_sim.domain.link import LinkConfig
from sionna_measurement_sim.domain.results import ShardSpec
from sionna_measurement_sim.io.manifest import scene_input_digests
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.postprocess.legacy_parity import legacy_parity, main
from sionna_measurement_sim.rt.truth_pipeline import RTTruthRunConfig, run_rt_truth_pipeline


def _solve(root, direction, bins, synthetic, depth, *, static=False):
    count, rate = (1, 0) if static else (2, 1000)
    velocity = (0, 0, 0) if static else (0, 0.3, 0.5)
    products = ("cfr_truth", "cir_truth", "derived", "path_full")
    fixture = Path("tests/fixtures/scenes/test")
    xml, label = fixture / "scene.xml", fixture / "test5.json"
    inputs = scene_input_digests(xml, label)
    legacy = run_rt_truth_pipeline(
        RTTruthRunConfig(
            label_file=label,
            scene_file=xml,
            output_dir=root / "old",
            link_config=LinkConfig(phy_link_direction=direction),
            max_bs=1,
            max_ue=5,
            shard_spec=ShardSpec(0, 1, ue_indices=(0, 4)),
            synthetic_array=synthetic,
            max_depth=depth,
            num_subcarriers=bins,
            bandwidth_hz=bins * 30000,
            seed=12,
            num_time_steps=count,
            sampling_frequency_hz=rate,
            ue_velocity_mps=velocity,
            bs_num_cols=2,
            bs_orientation_rad=(0.1, 0.2, 0.3),
            bs_spacing_lambda=(0.4, 0.6),
            output_products=products if static else products + ("motion",),
        )
    )
    spec = TruthSpec(
        input=dict(
            scene_file=str(xml),
            label_file=str(label),
            coordinate_system="right_handed_xyz",
            max_bs=1,
            max_ue=5,
        ),
        direction=direction,
        ue_indices=(0, 4),
        grid=dict(
            carrier_hz=3.5e9,
            count=bins,
            spacing_hz=30000,
            layout="legacy_symmetric" if bins % 2 == 0 else "centered_fft",
        ),
        seed=12,
        snapshots=count,
        sampling_hz=rate,
        ue_velocity_mps=velocity,
        rt=dict(max_depth=depth, synthetic_array=synthetic),
        bs=dict(
            num_cols=2,
            orientation_rad=(0.1, 0.2, 0.3),
            vertical_spacing_lambda=0.4,
            horizontal_spacing_lambda=0.6,
        ),
        products=("cfr", "cir", "paths", "labels"),
    )
    ref = simulate(spec, root / "T")
    recipe = json.loads((ref.directory / "manifest.json").read_bytes())["recipe"]
    assert recipe["inputs"] == inputs == scene_input_digests(xml, label)
    return legacy, ref.directory


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        yield _solve(tmp_path_factory.mktemp("parity"), "uplink", 8, False, 0)


def test_old_new_physical_parity_and_read_only_cli(pair, capsys):
    legacy, truth = pair
    pins = [checksum(p) for p in (legacy, truth / "manifest.json", truth / "truth.h5")]
    assert main([str(legacy), str(truth)]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["status"] == "passed"
    assert report["link_ids"] == [0, 4 << 32]
    assert report["numeric"]["channel/cfr/relative_l2"]["count"] == 4
    assert report["numeric"]["channel/cir/coefficients/relative_l2"]["count"] == 4
    assert report["path_alignment"]["matched_slots"] == 4
    assert [checksum(p) for p in (legacy, truth / "manifest.json", truth / "truth.h5")] == pins
    with h5py.File(legacy) as h:
        assert h["antenna/rx_array_type"].asstr()[()] == "planar"
        assert h["antenna/tx_array_type"].asstr()[()] == "single"


def test_downlink_odd_grid_synthetic_reflections(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    legacy, truth = _solve(tmp_path, "downlink", 7, True, 1)
    report = legacy_parity(legacy, truth)
    assert report["status"] == "passed", (report["discrete"], report["numerical_failures"])
    assert report["link_ids"] == [0, 4]
    assert report["path_alignment"]["matched_slots"] > 4
    with h5py.File(legacy) as h:
        assert h["antenna/tx_array_type"].asstr()[()] == "planar"
        assert h["antenna/rx_array_type"].asstr()[()] == "single"

    # Change just the order of valid paths and their matching CIR slots. Reuse
    # the discrete topology for every snapshot, without optimizing phase error.
    reordered = shutil.copyfile(legacy, tmp_path / "reordered.h5")
    with h5py.File(reordered, "r+") as h:
        pair_key = (0, 0, 0, 0)
        a, b = np.flatnonzero(h["paths/full/valid"][pair_key])[:2]
        for ds in h["paths/full"].values():
            values = ds[pair_key]
            values[[a, b]] = values[[b, a]]
            ds[pair_key] = values
        for name in ("coefficients", "delays_s", "valid"):
            ds = h["channel/truth/cir_" + name]
            rows = (slice(None), *pair_key)
            values = ds[rows]
            values[:, [a, b]] = values[:, [b, a]]
            ds[rows] = values
    assert legacy_parity(reordered, truth)["status"] == "passed"


@pytest.fixture
def copy(pair, tmp_path):
    legacy, truth = pair
    return shutil.copyfile(legacy, tmp_path / "edited.h5"), truth


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("direction", "direction"),
        ("half_bin", "frequencies_hz"),
        ("wrong_type", "array_type"),
        ("missing_ids", "global_tx_indices"),
        ("wrong_id", "tx_id"),
        ("first_frame", "first snapshot"),
        ("normalize_cfr", "normalize_cfr"),
        ("normalize_delays", "normalize_delays"),
        ("unknown", "normalize_delays"),
        ("power", "power convention"),
        ("clock", "time_s"),
    ],
)
def test_reject_ambiguous_or_incompatible_legacy_input(copy, case, reason, capsys):
    legacy, truth = copy
    with h5py.File(legacy, "r+") as h:
        if case == "direction":
            h["link/phy_link_direction"][()] = "downlink"
        elif case == "half_bin":
            h["frequency/frequencies_hz"][:] -= 15_000
        elif case == "wrong_type":
            h["antenna/rx_array_type"][()] = "single"
        elif case == "missing_ids":
            del h["shard/global_tx_indices"]
        elif case == "wrong_id":
            h["shard/global_tx_indices"][1] = 1
        elif case == "first_frame":
            h["channel/truth/cfr"][0, 0, 0, 0, 0] *= -1
        elif case == "power":
            h["channel/truth/path_power_db"][0, 0] += 3
        elif case == "clock":
            h["motion/timestamp_s"][1] += 0.01
        else:
            cfg = json.loads(h["meta/config_snapshot"].asstr()[()])
            if case == "unknown":
                del cfg["normalize_delays"]
            else:
                cfg[case] = True
            h["meta/config_snapshot"][()] = json.dumps(cfg)
    assert main([str(legacy), str(truth)]) == 2
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["status"] == "invalid" and reason in report["reason"]


def test_equal_energy_rx_permutation_fails_numerically(copy, capsys):
    legacy, truth = copy
    with h5py.File(legacy, "r+") as h:
        x = h["channel/truth/cfr_snapshots"]
        x[:] = x[:][:, :, :, ::-1]
        h["channel/truth/cfr"][:] = x[0]
    assert main([str(legacy), str(truth)]) == 1
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "channel/cfr/relative_l2" in report["numerical_failures"]
    assert report["numeric"]["channel/cfr/relative_l2"]["worst_index"] is not None
    assert not report["discrete"]


def test_cir_mask_cannot_hide_an_active_path(copy):
    legacy, truth = copy
    with h5py.File(legacy, "r+") as h:
        h["channel/truth/cir_valid"][0, 0, 0, 0, 0, 0] = False
    report = legacy_parity(legacy, truth)
    assert report["status"] == "failed"
    assert report["discrete"][0]["field"] == "channel/cir/valid"
    assert report["skipped"]


def test_opposite_doppler_sign_fails_even_if_cfr_matches(copy):
    legacy, truth = copy
    with h5py.File(legacy, "r+") as h:
        h["paths/full/doppler_hz"][:] *= -1
    report = legacy_parity(legacy, truth)
    assert report["status"] == "failed"
    assert "paths/doppler_hz" in report["numerical_failures"]


def test_explicit_static_clock_without_motion_product(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    legacy, truth = _solve(tmp_path, "uplink", 8, True, 0, static=True)
    with h5py.File(legacy) as h:
        assert "motion" not in h
    report = legacy_parity(legacy, truth)
    assert report["status"] == "passed"
    assert report["numeric"]["channel/cfr/relative_l2"]["count"] == 2

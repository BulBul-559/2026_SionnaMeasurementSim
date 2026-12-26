"""Synthetic 4115sim source pairs. Never open production archives in unit tests."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from test_replay_4115 import archive as archive

from sionna_measurement_sim.io.channel_source import channel_at
from sionna_measurement_sim.io.import_4115 import import_4115_truth
from sionna_measurement_sim.io.stage_store import checksum, open_truth
from sionna_measurement_sim.postprocess.stage_qa import _axis_digest


def _replace(f, key, values):
    del f[key]
    f[key] = values


@pytest.fixture
def pair(archive):
    config, raw, packed = archive
    cfg = yaml.safe_load((Path("config/tasks/4115sim") / config.name).read_text())
    cfg["output"]["root_dir"] = str(raw.parent.parent)
    config.write_text(yaml.safe_dump(cfg))
    inp = cfg["input"]
    snap = {
        **inp,
        **cfg["rt"],
        **cfg["carrier"],
        **cfg["motion"],
        "seed": 42,
        "link_config": cfg["link"],
    }
    with h5py.File(raw, "r+") as f, h5py.File(packed, "r+") as p:
        p.attrs["source"] = "outputs/02_empty_ch01/raw/results.h5"
        p.attrs["plan"] = json.dumps(
            {
                "room": "room02",
                "destination": "outputs/02_empty_ch01",
                "config": "config/tasks/4115sim/02_empty_ch01.yaml",
                "center_hz": 2412000000,
                "tone_spacing_hz": 78125,
                "exclude_bins": [-1, 0, 1],
                "working_tones": 245,
                "cfr_tones": 242,
                "link": "UE_TX_to_BS_RX",
                "fft_size": 256,
            }
        )
        f["scene/map_id"] = ""
        f["frequency/bandwidth_hz"] = 19140625
        for key in ("label_file", "scene_file"):
            f["input/" + key] = inp[key]
        for key, val in {
            "contract_name": "sionna_measurement_sim_hdf5",
            "schema_version": "2.3.0",
            "output_profile": "full",
            "truth_branch_enabled": True,
            "observation_branch_enabled": False,
            "output_products": ["cfr_truth", "cir_truth"],
            "unit_convention": "si_mks",
            "producer": "test",
            "coordinate_system": "right_handed_xyz",
            "run_id": "synthetic",
            "created_at": "2026-01-01",
            "git_commit": "",
            "software_versions": "{}",
            "random_seed": 42,
        }.items():
            f["meta/" + key] = val
        f["topology/rx_labels"] = ["BS01"]
        for axis, role, n in (("tx", "ue", 36), ("rx", "bs", 1)):
            arr = cfg["antenna"][role + "_array"]
            for key in ("num_rows", "num_cols", "pattern", "polarization", "orientation_mode"):
                f[f"antenna/{axis}_{key}"] = snap[f"{role}_{key}"] = arr[key]
            snap[f"{role}_orientation_rad"] = arr["orientation_rad"]
            f[f"antenna/{axis}_spacing_lambda"] = snap[f"{role}_spacing_lambda"] = [0.5, 0.5]
            f[f"antenna/{axis}_num_ant"] = 1
            f[f"devices/{axis}_orientation_rad"] = np.zeros((1, n, 3))
            f[f"devices/{axis}_velocity_mps"] = np.zeros((1, n, 3))
        f["meta/config_snapshot"][()] = json.dumps(snap)
        t = f["channel/truth"]
        t["cfr"].attrs["index_order"] = "tx,rx,rx_ant,tx_ant,subcarrier"
        t["cfr"].attrs["unit"] = "linear_complex"
        # Two equal coherent paths per valid link, 3 dB above the incoherent sum.
        for key in ("coefficients", "delays_s", "valid"):
            dense = np.repeat(t["cir_" + key][:], 2, axis=-1)
            if key == "coefficients":
                dense /= 2
            _replace(t, "cir_" + key, dense)
            if key != "valid":
                _replace(p, "cir/" + key, dense[0, 1:, 0, 0, 0].reshape(-1))
        p["cir/offsets"][:] *= 2
        t["cir_coefficients"].attrs["unit"] = "linear_complex"
        t["cir_delays_s"].attrs["unit"] = "s"
        valid = t["has_geometric_signal"][:].reshape(36, 1)
        _replace(t, "has_geometric_signal", valid)
        _replace(t, "geometric_path_count", valid.astype(int) * 2)
        t["los_exists"] = valid
        t["nlos_exists"] = valid
        t["path_power_db"] = np.where(valid, 10 * np.log10(5.0), -300.0)
        t["path_power_db"].attrs["unit"] = "dB"
    return archive


@pytest.mark.parametrize("cir", [False, True])
def test_import_truth_only(pair, tmp_path, cir):
    cfg, raw, packed = pair
    before = [checksum(x) for x in pair]
    out = tmp_path.parent / (tmp_path.name + "-truth")
    ref = import_4115_truth(cfg, out, include_cir=cir)
    spec = json.loads((out / "manifest.json").read_bytes())["recipe"]["spec"]
    assert not {"samples_per_src", "max_num_paths_per_src"}.intersection(spec["rt"])
    assert open_truth(out) == ref
    assert before == [checksum(x) for x in pair]
    manifest = json.loads((out / "manifest.json").read_text())
    recipe = manifest["recipe"]
    assert recipe["inputs"] == dict(
        zip(("config_sha256", "raw_sha256", "packed_sha256"), before, strict=True)
    )
    assert recipe["source"]["labels"]["rx"] == ["BS01"]
    assert recipe["importer"]["version"]
    assert manifest["products"] == (["cfr", "cir"] if cir else ["cfr"])
    with (
        h5py.File(out / "truth.h5", "r") as t,
        h5py.File(raw, "r") as r,
        h5py.File(packed, "r") as p,
    ):
        assert _axis_digest(t, recipe)
        assert t["channel/cfr"].dtype == r["channel/truth/cfr"].dtype
        np.testing.assert_array_equal(t["channel/cfr"][0], r["channel/truth/cfr"][:, 0])
        np.testing.assert_array_equal(t["links/link_id"][:], np.arange(36, dtype=np.int64) << 32)
        np.testing.assert_array_equal(t["devices/tx_positions_m"][:], p["ue_pos"][:])
        np.testing.assert_allclose(t["quality/incoherent_path_power_db"][1:], 10 * np.log10(2.5))
        np.testing.assert_allclose(t["quality/mean_cfr_power_db"][0, 1:], 10 * np.log10(5.0))
        assert np.isneginf(t["quality/mean_cfr_power_db"][0, 0])
        assert not t["quality/geometric_exists"][0]
        cfr, mode = channel_at(t, p["frequency/frequencies_hz"][:])
        assert mode == "exact_cfr"
        np.testing.assert_array_equal(cfr[0], p["cfr"][:])
        assert ("channel/cir" in t) == cir
        if cir:
            np.testing.assert_array_equal(
                t["channel/cir/valid"][:], r["channel/truth/cir_valid"][:, :, 0]
            )
    with pytest.raises(FileExistsError):
        import_4115_truth(cfg, out)


@pytest.mark.parametrize(
    "file,key,match",
    [
        (1, "channel/truth/cfr", "direct CFR"),
        (1, "channel/truth/cir_valid", "CIR required"),
        (1, "devices/tx_orientation_rad", "incomplete"),
        (1, "meta/schema_version", "incomplete"),
        (1, "meta/coordinate_system", "incomplete"),
        (2, "cir/offsets", "CIR required"),
    ],
)
def test_missing_source_fails_closed(pair, tmp_path, file, key, match):
    with h5py.File(pair[file], "r+") as f:
        del f[key]
    out = tmp_path.parent / (tmp_path.name + "-truth")
    with pytest.raises(ValueError, match=match):
        import_4115_truth(pair[0], out)
    assert not out.exists()


@pytest.mark.parametrize(
    "file,key,idx,match",
    [
        (1, "channel/truth/cfr", (1, 0, 0, 0, 122), "original CFR"),
        (1, "channel/truth/path_power_db", (1, 0), "historical power"),
        (1, "devices/rx_orientation_rad", (0, 0, 2), "pose"),
        (2, "ue_id", 1, "ue_id"),
        (2, "frequency/frequencies_hz", 1, "physical bins"),
    ],
)
def test_inconsistent_pair(pair, tmp_path, file, key, idx, match):
    with h5py.File(pair[file], "r+") as f:
        f[key][idx] += 1
    out = tmp_path.parent / (tmp_path.name + "-truth")
    with pytest.raises(ValueError, match=match):
        import_4115_truth(pair[0], out)
    assert not out.exists()


def test_protect_archive(pair, tmp_path):
    with pytest.raises(ValueError, match="inside source"):
        import_4115_truth(pair[0], tmp_path / "nested")
    assert not (tmp_path / "nested").exists()

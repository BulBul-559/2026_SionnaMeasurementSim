"""Synthetic, CPU-only checks for the historical 4115sim channel comparison."""

import json

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.postprocess.replay_4115 import _evaluate, replay_file, summarize

_CARRIER = 2_412_000_000
_BINS = np.arange(-122, 123)
_ACTIVE = (_BINS < -1) | (_BINS > 1)


def test_direct_sum_matches_tiled_replay():
    rng = np.random.default_rng(88)
    a = rng.normal(size=8203) + 1j * rng.normal(size=8203)
    tau = rng.uniform(1e-9, 2e-6, size=a.size)
    direct = a @ np.exp(-2j * np.pi * tau[:, None] * (_BINS * 78_125))
    np.testing.assert_allclose(_evaluate(a, tau, 78_125), direct, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="invalid CIR"):
        _evaluate(a, -tau, 78_125)


@pytest.fixture
def archive(tmp_path):
    cfg = tmp_path / "02_empty_ch01.yaml"
    rt = {"max_depth": 4, "diffuse_reflection": False}
    cfg.write_text(
        yaml.safe_dump(
            {
                "input": {"scene_id": "room02"},
                "output": {"root_dir": str(tmp_path)},
                "carrier": {
                    "center_frequency_hz": _CARRIER,
                    "num_subcarriers": 245,
                    "subcarrier_spacing_hz": 78125,
                },
                "rt": rt,
            }
        )
    )
    (tmp_path / "raw").mkdir()
    raw_path = tmp_path / "raw/results.h5"
    packed_path = tmp_path / "channel.h5"
    with h5py.File(raw_path, "w") as raw, h5py.File(packed_path, "w") as packed:
        for f, bins in ((raw, _BINS), (packed, _BINS[_ACTIVE])):
            f["link/tx_role"] = "ue"
            f["link/rx_role"] = "bs"
            f["link/phy_link_direction"] = "uplink"
            f["frequency/center_frequency_hz"] = _CARRIER
            f["frequency/num_subcarriers"] = len(bins)
            f["frequency/subcarrier_spacing_hz"] = 78_125
            f["frequency/frequencies_hz"] = _CARRIER + bins * 78_125
        packed.attrs["complete"] = True
        raw["scene/scene_id"] = "room02"
        raw["meta/config_snapshot"] = json.dumps(
            dict(
                **rt,
                normalize_delays=False,
                normalize_cfr=False,
                num_time_steps=1,
            )
        )
        ids = np.arange(36)
        packed["link_id"] = packed["ue_id"] = ids
        packed["bs_id"] = np.zeros(36, int)
        packed["ue_code"] = raw["topology/tx_labels"] = ids.astype("S3")
        packed["ue_pos"] = raw["topology/tx_positions_m"] = np.column_stack(
            (ids, ids, ids * 0 + 0.2)
        )
        raw["topology/rx_positions_m"] = [[0.0, 0.0, 1.2]]
        packed["bs_pos"] = np.tile([0.0, 0.0, 1.2], (36, 1))
        a = np.full(36, 1 + 2j, dtype=np.complex64)
        tau = ((ids + 1) * 7e-9).astype(np.float32)
        # Link zero has no path, its zero-norm reference must stay out of quantiles.
        a[0] = 0.0
        valid = ids > 0
        truth = raw.create_group("channel/truth")
        truth["has_geometric_signal"] = packed["valid_mask"] = valid
        truth["geometric_path_count"] = valid.astype(int)
        truth["cir_coefficients"] = a.reshape(1, 36, 1, 1, 1, 1)
        truth["cir_delays_s"] = tau.reshape(1, 36, 1, 1, 1, 1)
        truth["cir_valid"] = valid.reshape(1, 36, 1, 1, 1, 1)
        packed["cir/coefficients"] = a[1:]
        packed["cir/delays_s"] = tau[1:]
        packed["cir/offsets"] = np.r_[0, ids]
        direct = a[:, None] * np.exp(-2j * np.pi * tau.astype(float)[:, None] * (_BINS * 78_125))
        truth["cfr"] = direct.reshape(36, 1, 1, 1, 245)
        packed["cfr"] = direct[:, _ACTIVE].reshape(36, 1, 1, 242)
    return cfg, raw_path, packed_path


def test_replay_keeps_independent_omitted_reference(archive):
    cfg, raw_path, _ = archive
    case = replay_file(cfg)
    stats = summarize([case])
    assert stats["links"] == 36 and stats["invalid"] == 1 and stats["paths"] == 35
    assert stats["active"]["count"] == 35 and stats["active"]["p50_p95_max"][-1] < 1e-12
    assert case["links"][0]["full"] is None
    with h5py.File(raw_path, "r+") as raw:
        raw["channel/truth/cfr"][1, 0, 0, 0, 122] *= -1
    row = replay_file(cfg)["links"][1]
    assert row["active"] < 1e-12 and row["omitted"] > 1 and row["full"] > 0.1


@pytest.mark.parametrize("filename,dataset", [(1, "channel/truth/cir_valid"), (2, "cir/offsets")])
def test_unavailable_cir(archive, filename, dataset):
    with h5py.File(archive[filename], "r+") as f:
        del f[dataset]
    stats = summarize([replay_file(archive[0])])
    assert stats["unavailable"] == 36 and stats["missing"] == [dataset]
    assert stats["full"] == {"count": 0, "p50_p95_max": None}


@pytest.mark.parametrize(
    "dataset,match",
    [
        ("frequency/frequencies_hz", "physical bins"),
        ("cfr", "raw mask"),
        ("ue_id", "source mismatch"),
        ("cir/offsets", "sparse offsets"),
        ("cir/coefficients", "coefficient mismatch"),
        ("cir/delays_s", "delay mismatch"),
        ("valid_mask", "link validity"),
    ],
)
def test_wrong_packed_data(archive, dataset, match):
    cfg, _, packed_path = archive
    with h5py.File(packed_path, "r+") as f:
        f[dataset][0] = f[dataset][0] + 1
    with pytest.raises(ValueError, match=match):
        replay_file(cfg)


def test_missing_direct_never_substitutes_replay(archive):
    cfg, raw_path, _ = archive
    with h5py.File(raw_path, "r+") as f:
        del f["channel/truth/cfr"]
    with pytest.raises(ValueError, match="missing direct CFR reference"):
        replay_file(cfg)


@pytest.mark.parametrize(
    "carrier,match", [(2_462_000_000, "mixed channels"), (3_500_000_000, "2.4 GHz")]
)
def test_wrong_band(archive, carrier, match):
    cfg, _, packed_path = archive
    with h5py.File(packed_path, "r+") as f:
        f["frequency/center_frequency_hz"][()] = carrier
        f["frequency/frequencies_hz"][:] = carrier + _BINS[_ACTIVE] * 78_125
    with pytest.raises(ValueError, match=match):
        replay_file(cfg)

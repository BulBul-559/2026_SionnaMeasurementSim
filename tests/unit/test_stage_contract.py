"""Physics and publication counterexamples without a ray tracer."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.config.stages import ObservationSpec, TruthSpec
from sionna_measurement_sim.domain.channel_ops import frequency_indices, sample_cir, sample_grid
from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.stage_contract import OBS, TRUTH, validate_stage
from sionna_measurement_sim.io.stage_store import open_obs, open_truth, publish_truth
from sionna_measurement_sim.phy.grid_effects import GridAWGN
from sionna_measurement_sim.phy.srs_receiver import pilot_grid


def fixture(*, legacy=False, direction="uplink"):
    grid = sample_grid(3.5e9, 48, 30e3, "legacy_symmetric" if legacy else "centered_fft")
    cfr = np.ones((1, 2, 1, 1, 48), np.complex64)
    cfr[0, 1] = 0
    fields = {
        "links/link_id": np.arange(2),
        "links/tx_id": np.array([0, 0]),
        "links/rx_id": np.arange(2),
        "links/scene_id": np.array(["analytic", "analytic"]),
        "links/direction": direction,
        "scene/coordinate_system": "xyz",
        "scene/map_id": "unit",
        "axes/carrier_hz": 3.5e9,
        "axes/time_s": np.zeros(1),
        "axes/bandwidth_hz": 48 * 30e3,
        "axes/frequencies_hz": grid.frequencies_hz,
        "axes/delay_reference": "absolute",
        "channel/cfr": cfr,
        "quality/geometric_exists": np.array([True, True]),
        "quality/path_count": np.array([1, 2]),
        "quality/los_exists": np.ones(2, bool),
        "quality/nlos_exists": np.array([False, True]),
        "quality/incoherent_path_power_db": np.array([0, 10 * np.log10(2)]),
        "quality/nonzero": np.array([[True, False]]),
        "quality/finite": np.ones((1, 2), bool),
        "quality/mean_cfr_power_db": np.array([[0, -np.inf]]),
    }
    for role in ("tx", "rx"):
        fields.update(
            {
                f"devices/{role}_positions_m": np.zeros((2, 3)),
                f"devices/{role}_orientation_rad": np.zeros((2, 3)),
                f"devices/{role}_array_shape": [1, 1],
                f"devices/{role}_spacing_lambda": [0.5, 0.5],
                f"devices/{role}_polarization": "V",
                f"devices/{role}_pattern": "iso",
                f"devices/{role}_velocity_mps": np.zeros(3),
            }
        )
    return TruthData(
        fields, {"fixture": "analytic", "legacy": legacy, "direction": direction}, ("cfr",)
    )


def srs(**kwargs):
    return ObservationSpec(protocol="nr_srs", spacing_hz=30e3, num_prb=4, **kwargs)


def test_unsigned_frequency_reversal_is_not_a_valid_grid(tmp_path):
    truth = fixture()
    axis = truth.fields["axes/frequencies_hz"].astype(np.uint64)
    axis[1:3] = axis[1:3][::-1]
    truth.fields["axes/frequencies_hz"] = axis
    with pytest.raises(ValueError, match="invalid axis"):
        publish_truth(tmp_path / "reversed", truth)


@pytest.mark.parametrize(("tx", "rx"), [(0, 2**32), (2**32, 3)])
def test_packed_link_cannot_hide_overflowing_endpoint(tmp_path, tx, rx):
    truth = fixture()
    truth.fields["links/tx_id"][1] = tx
    truth.fields["links/rx_id"][1] = rx
    truth.fields["links/link_id"][1] = ((tx << 32) | rx) % 2**64
    with pytest.raises(ValueError, match="packed link"):
        publish_truth(tmp_path / "bad-link", truth)


def test_grid_and_physical_phase():
    fc, df = 3.5e9, 30e3
    for k in (1, 5, 6, 48):
        target = sample_grid(fc, k, df, "centered_fft").frequencies_hz
        old = sample_grid(fc, k, df, "legacy_symmetric").frequencies_hz
        assert target[k // 2] == fc
        np.testing.assert_array_equal(old - target, df / 2 if k % 2 == 0 else 0)
        if k % 2 == 0:
            with pytest.raises(ValueError, match="unmatched"):
                frequency_indices(old, target)
    offsets = np.arange(-3, 3) * df
    tau = 30 / 299792458
    expected = np.exp(-2j * np.pi * tau * offsets)
    actual = sample_cir(
        np.array([1, np.nan]), np.array([tau, -1]), np.array([True, False]), offsets
    )
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    assert np.angle(actual[4] / actual[3]) < 0
    for value in (0, 1, -1):
        actual = sample_cir(
            np.array([1, value]), np.array([tau, tau]), np.ones(2, bool), offsets, tile_paths=1
        )
        np.testing.assert_allclose(actual, (1 + value) * expected, atol=2e-7)
    assert np.all(sample_cir(np.empty(0), np.empty(0), np.empty(0, bool), offsets) == 0)


@pytest.mark.parametrize(
    "bad",
    [
        {"phy": {}},
        {"impairments": []},
        {"products": ["obs"]},
        {"rt": {"normalize_delays": True}},
        {"rt": {"normalize_cfr": True}},
        {"rt": {"specular_refelction": True}},
        {"snapshots": 2},
        {"ue": {"polarization": "VH"}},
    ],
)
def test_reject_invalid_simulation_request(bad):
    with pytest.raises(ValidationError):
        TruthSpec(input={}, grid={"carrier_hz": 3e9, "count": 48, "spacing_hz": 30e3}, **bad)


def test_observation_inputs_and_power_calibration():
    with pytest.raises(ValidationError):
        srs(impairments=[{"kind": "awgn", "snr_db": 10}] * 2)
    with pytest.raises(ValidationError):
        srs(rt={})
    with pytest.raises(ValueError, match="scheduled"):
        pilot_grid(srs(srs={"slot_number": 2}), 1)
    resource, tx, _ = pilot_grid(srs(tx_power_dbm=10), 2)
    expected = np.broadcast_to(resource.resource_mask, tx.shape)
    np.testing.assert_allclose(abs(tx) ** 2, expected * 10, rtol=1e-5)


def test_awgn_is_invariant_to_chunking_and_order():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((12, 2, 14, 256)).astype(np.complex64)
    before = x.copy()
    op = GridAWGN(10, 5, 7)
    active = np.zeros((14, 256), bool)
    active[::2, ::2] = True
    scene = np.repeat("fixture", 12)
    links = np.tile(np.arange(4), 3)
    snap = np.repeat(np.arange(3), 4)
    all_rx = op.apply(x, active, scene, links, snap)
    for select in (np.array([3, 8, 11, 4]), np.arange(12)[::-1]):
        np.testing.assert_array_equal(
            all_rx[select], op.apply(x[select], active, scene[select], links[select], snap[select])
        )
    np.testing.assert_array_equal(x, before)
    np.testing.assert_allclose(
        np.mean(abs(all_rx - x) ** 2) / np.mean(abs(x[:, :, active]) ** 2), 0.1, rtol=0.03
    )
    assert not np.array_equal(all_rx, GridAWGN(10, 5, 8).apply(x, active, scene, links, snap))


@pytest.mark.parametrize(
    "mutation", ["leak", "axis", "wrong_mask", "bad_power", "infinite", "duplicate"]
)
def test_malformed_truth_never_published(tmp_path, mutation):
    data = fixture()
    f = data.fields
    if mutation == "leak":
        f["observation/cfr_est"] = f["channel/cfr"]
    if mutation == "axis":
        f["axes/frequencies_hz"][2] = f["axes/frequencies_hz"][1]
    if mutation == "wrong_mask":
        f["quality/nonzero"][0, 1] = True
    if mutation == "bad_power":
        f["quality/mean_cfr_power_db"][0, 0] = 42
    if mutation == "infinite":
        f["channel/cfr"][0, 0, 0, 0, 1] = np.inf
    if mutation == "duplicate":
        f["links/link_id"][1] = 0
    with pytest.raises(ValueError):
        publish_truth(tmp_path / "truth", data)
    assert not list(tmp_path.iterdir())


def test_refuse_missing_bins_and_wrong_direction(tmp_path):
    for i, (data, msg) in enumerate(
        [(fixture(legacy=True), "unmatched"), (fixture(direction="downlink"), "uplink")]
    ):
        t = publish_truth(tmp_path / str(i), data)
        with pytest.raises(ValueError, match=msg):
            observe(srs(), t.directory, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_identity_damage_and_invalid_estimates(tmp_path):
    t = publish_truth(tmp_path / "t", fixture())
    o = observe(srs(), t.directory, tmp_path / "o")
    result = evaluate(t.directory, o.directory, tmp_path / "score")
    assert result["metrics"]["measured"]["zero_reference"] == 1
    assert result["metrics"]["measured"]["scored"] == 1
    assert result["metrics"]["interpolated"]["nmse"] is None
    with h5py.File(o.directory / "obs.h5", "r+") as h:
        h["status/estimation_success"][0] = False
        h["status/failure_reason"][0] = "failed"
        with pytest.raises(ValueError, match="failed estimates"):
            validate_stage(h, OBS)
        h["estimates/cfr"][0] = np.nan
        validate_stage(h, OBS)
        h["channel/cfr"] = np.asarray([0])
        with pytest.raises(ValueError, match="mismatch"):
            validate_stage(h, OBS)
    with pytest.raises(ValueError, match="checksum"):
        open_obs(o.directory, t)
    with h5py.File(t.directory / "truth.h5", "r+") as h:
        h["extra"] = h5py.ExternalLink("external", "/secret")
        with pytest.raises(ValueError, match="external"):
            validate_stage(h, TRUTH)
    with pytest.raises(ValueError, match="checksum"):
        open_truth(t.directory)


def test_changed_recipe_and_unknown_schema(tmp_path):
    t = publish_truth(tmp_path / "t", fixture())
    p = t.directory / "manifest.json"
    record = json.loads(p.read_text())
    record["recipe"]["legacy"] = True
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="recipe"):
        open_truth(t.directory)
    record["schema_version"] = "unknown"
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="expected"):
        open_truth(t.directory)

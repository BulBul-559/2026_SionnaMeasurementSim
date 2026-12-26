"""Historical files are read-only sources, never publications."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.domain.constants import (
    FULL_CONTRACT_NAME,
    IQ_LINK_LIBRARY_CONTRACT_NAME,
    RT_LABELS_CONTRACT_NAME,
)
from sionna_measurement_sim.domain.results import create_phase1_minimal_result
from sionna_measurement_sim.io.hdf5_writer import write_measurement_result
from sionna_measurement_sim.io.legacy_view import (
    LegacyCapabilityError,
    open_legacy_obs,
    open_legacy_truth,
)


def _meta(h5, contract=FULL_CONTRACT_NAME, profile="full", version="2.3.0"):
    h5["meta/contract_name"] = contract
    h5["meta/schema_version"] = version
    if profile:
        h5["meta/output_profile"] = profile


def test_read_real_legacy_truth_without_migration(tmp_path: Path):
    path = tmp_path / "old.h5"
    result = create_phase1_minimal_result()
    write_measurement_result(path, result)
    before = path.read_bytes()
    view = open_legacy_truth(path)
    data = view.read("channel/cfr")
    assert not data.flags.writeable
    assert data.shape == (1, 1, *result.truth.cfr.shape[-3:])
    np.testing.assert_array_equal(data[0, 0], result.truth.cfr[0, 0])
    with pytest.raises(LegacyCapabilityError):
        view.read("meta/config_snapshot")
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_geometry_can_survive_cancellation_and_missing_detection(tmp_path):
    path = tmp_path / "cancelled.h5"
    with h5py.File(path, "w") as h5:
        _meta(h5)
        h5["channel/truth/cfr"] = np.zeros((1, 1, 1, 1, 2), np.complex64)
        h5["channel/truth/has_geometric_signal"] = [[False]]
        h5["channel/truth/geometric_path_count"] = [[2]]
        h5["observation/detection_available"] = False
        h5["observation/detection_success"] = [[[False]]]
        h5["observation/rssi_dbm"] = [[[-90.0]]]
    truth = open_legacy_truth(path)
    assert truth.read("quality/geometric_exists").item()
    assert not truth.read("quality/legacy_nonzero").item()
    assert "status/detection" not in open_legacy_obs(path).fields
    with h5py.File(path, "r+") as h5:
        del h5["channel/truth/geometric_path_count"]
        del h5["observation/detection_available"]
    assert "quality/geometric_exists" not in open_legacy_truth(path).fields
    assert not open_legacy_obs(path).read("status/detection").item()


def test_mixed_archive_separates_axes_and_reference_errors(tmp_path: Path):
    path = tmp_path / "mixed.h5"
    cfr = np.arange(8, dtype=np.complex64).reshape(2, 2, 1, 1, 2)
    with h5py.File(path, "w") as h5:
        _meta(h5)
        h5["channel/truth/cfr"] = cfr
        h5["channel/truth/cfr_snapshots"] = np.stack([cfr, cfr * 1j])
        h5["channel/truth/cir_coefficients"] = cfr[None]
        h5["channel/truth/cir_delays_s"] = np.zeros_like(cfr[None].real)
        h5["channel/truth/cir_valid"] = np.ones(cfr[None].shape, dtype=bool)
        h5["frequency/frequencies_hz"] = [1.0, 2.0]
        h5["shard/global_tx_indices"] = [10, 11]
        h5["shard/global_rx_indices"] = [3, 5]
        h5["receiver/estimator_type"] = "srs_ls"
        h5["observation/cfr_est"] = cfr[None] + 1
        h5["observation/estimation_success"] = np.ones((1, 2, 2), dtype=bool)
        h5["ranging/pdp_peak/range_error_m"] = [1.0]
        h5["ranging/pdp_peak/one_way_range_est_m"] = [10.0]
        h5["array/aoa_label_rad"] = [1.0]
        h5["evaluation/nmse_db"] = [1.0]
    truth = open_legacy_truth(path)
    obs = open_legacy_obs(path)
    assert truth.read("/channel/cfr").shape == (2, 4, 1, 1, 2)
    assert truth.read("channel/cir/valid").shape == (1, 4, 1, 1, 2)
    np.testing.assert_array_equal(truth.read("links/tx_id"), [10, 10, 11, 11])
    np.testing.assert_array_equal(truth.read("links/rx_id"), [3, 5, 3, 5])
    assert obs.read("estimates/cfr").shape == (4, 1, 1, 2)
    assert obs.read("estimates/pdp_peak/one_way_range_est_m")[0] == 10
    with pytest.raises(LegacyCapabilityError):
        truth.read("estimates/cfr")
    for field in (
        "channel/cfr", "array/aoa_label_rad", "evaluation/nmse_db",
        "estimates/pdp_peak/range_error_m", "../channel/truth/cfr",
    ):
        with pytest.raises(LegacyCapabilityError):
            obs.read(field)
    with h5py.File(path, "r+") as h5:
        h5["channel/truth/cfr_snapshots"][0] = cfr + 1
    with pytest.raises(ValueError, match="first snapshot"):
        truth.read("channel/cfr")


@pytest.mark.parametrize(
    "estimator,success", [("perfect", True), ("pusch_ls", True), ("ls", False)]
)
def test_old_perfect_or_unverified_estimate_is_not_a_measurement(tmp_path, estimator, success):
    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as h5:
        _meta(h5)
        h5["receiver/estimator_type"] = estimator
        h5["observation/cfr_est"] = np.ones((1, 1, 1, 1, 1, 2), dtype=np.complex64)
        h5["observation/estimation_success"] = [[[success]]]
        h5["iq/link/time_observed"] = np.zeros((1, 1, 1, 1, 2), dtype=np.complex64)
    view = open_legacy_obs(path)
    assert "signal/time_observed" in view.fields
    with pytest.raises(LegacyCapabilityError):
        view.read("estimates/cfr")


@pytest.mark.parametrize(
    "contract,version,profile",
    [
        ("sionna_cfr_scene_dataset", "0.2.0", ""),
        ("sionna_rt_label_scene_dataset", "0.1.0", ""),
        (RT_LABELS_CONTRACT_NAME, "2.3.0", "rt_labels_only"),
    ],
)
def test_legacy_scene_capabilities(tmp_path, contract, version, profile):
    path = tmp_path / "scene.h5"
    with h5py.File(path, "w") as h5:
        _meta(h5, contract, profile, version)
        if contract == "sionna_cfr_scene_dataset":
            h5["cfr"] = np.ones((3, 1, 1, 2), dtype=np.complex64)
            h5["frequency/frequencies_hz"] = [1.0, 2.0]
        else:
            h5["labels/link/first_path_delay_s"] = [1e-8]
    view = open_legacy_truth(path)
    if contract == "sionna_cfr_scene_dataset":
        assert view.read("channel/cfr").shape == (1, 3, 1, 1, 2)
    else:
        assert view.read("labels/first_path_delay_s")[0] == 1e-8
    with pytest.raises(LegacyCapabilityError):
        view.read("channel/cir/delays_s")
    with pytest.raises(LegacyCapabilityError):
        open_legacy_obs(path)


def test_legacy_iq_and_unknown_contract_version(tmp_path):
    path = tmp_path / "iq.h5"
    with h5py.File(path, "w") as h5:
        _meta(h5, IQ_LINK_LIBRARY_CONTRACT_NAME, "iq_link_library")
        h5["iq/link/time_clean"] = np.array([1j], dtype=np.complex64)
        h5["topology/tx_positions_m"] = [[1.0, 2.0, 3.0]]
    with pytest.raises(LegacyCapabilityError):
        open_legacy_truth(path)
    view = open_legacy_obs(path)
    assert view.read("signal/time_clean")[0] == 1j
    with pytest.raises(LegacyCapabilityError):
        view.read("devices/tx_positions_m")
    with h5py.File(path, "r+") as h5:
        h5["meta/schema_version"][()] = "3.0.0"
    with pytest.raises(LegacyCapabilityError, match="Unsupported"):
        open_legacy_obs(path)


def test_reject_alias_to_reference_field(tmp_path):
    path = tmp_path / "mixed.h5"
    with h5py.File(path, "w") as h5:
        _meta(h5)
        h5["channel/truth/cfr"] = [1j]
        h5["iq/link/time_clean"] = h5["channel/truth/cfr"]
    with pytest.raises(ValueError, match="Aliased"):
        open_legacy_obs(path)

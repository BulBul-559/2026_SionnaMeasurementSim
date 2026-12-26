"""Sparse OFDM ranging and reference-free detection regressions."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.domain.frequency import FrequencyGrid
from sionna_measurement_sim.io import hdf5_writer, schema_validator
from sionna_measurement_sim.ranging import (
    RangingConfig,
    RangingFrequencyAxis,
    read_4115sim_axis,
    run_ranging_observation,
    score_range_error,
)
from sionna_measurement_sim.ranging.estimators import estimate_pdp_peak, estimate_phase_slope


def _bins():
    bins = np.arange(-122, 123)
    return bins[np.abs(bins) > 1]


def _grid():
    return FrequencyGrid(2.412e9, 20e6, 2.412e9 + _bins() * 78_125)


def _response():
    # A four-bin gap straddling DC has a complete phase turn at this delay.
    h = np.exp(-2j * np.pi * _bins() * 78_125 * 3.2e-6)
    return h.reshape((1, 1, 1, 1, 1, -1)).astype(np.complex64)


@pytest.mark.parametrize("packed", [True, False])
def test_4115sim_raw_and_packed_bin_map(tmp_path, packed):
    bins = _bins() if packed else np.arange(-122, 123)
    with h5py.File(tmp_path / "metadata.h5", "w") as h5:
        group = h5.create_group("frequency")
        group["center_frequency_hz"] = 2.412e9
        group["subcarrier_spacing_hz"] = 78_125
        group["num_subcarriers"] = bins.size
        group["frequencies_hz"] = 2.412e9 + bins * 78_125
        if packed:
            group["bin_offsets"] = bins
        axis = read_4115sim_axis(h5)
        tones = 1j * np.arange(1, bins.size + 1)
        data = axis.to_fft_grid(tones)
        assert data.shape == (256,)
        np.testing.assert_array_equal(data[bins % 256], tones)
        assert np.count_nonzero(data) == bins.size
        group["center_frequency_hz"][...] = 3.5e9
        with pytest.raises(ValueError, match="2.4 GHz"):
            read_4115sim_axis(h5)
        group["center_frequency_hz"][...] = 2.412e9
        group["frequencies_hz"][1] += 1
        with pytest.raises(ValueError, match="physical bins"):
            read_4115sim_axis(h5)


@pytest.mark.parametrize("estimate", [estimate_pdp_peak, estimate_phase_slope])
def test_sparse_delay_does_not_depend_on_reference(estimate):
    grid, cfr = _grid(), _response()
    result = estimate(cfr, grid)
    assert result.detection_success.item()
    assert result.toa_est_s.item() == pytest.approx(3.2e-6, abs=1e-10)
    assert np.isnan(result.range_error_m.item())
    axis = RangingFrequencyAxis.from_grid(grid)
    assert axis.fft_size == 256
    np.testing.assert_array_equal(axis.bin_offsets, _bins())
    scored = estimate(cfr, axis, np.array([[1.0e-6]]))
    np.testing.assert_array_equal(result.toa_est_s, scored.toa_est_s)
    assert np.isfinite(scored.range_error_m.item())
    with pytest.raises(ValueError, match="frequency axis"):
        estimate(cfr[..., 1:], grid)
    with pytest.raises(ValueError, match="valid_mask"):
        estimate(cfr, grid, valid_mask=np.ones((1, 1), bool))


def test_off_lattice_spectrum_is_rejected_for_ifft():
    grid = _grid()
    frequencies = grid.frequencies_hz.copy()
    frequencies[-1] += 20.0
    bad = FrequencyGrid(grid.center_frequency_hz, grid.bandwidth_hz, frequencies)
    with pytest.raises(ValueError, match="integer FFT bins"):
        estimate_pdp_peak(_response(), bad)


def test_per_snapshot_scoring_and_missing_reference():
    estimates = np.ones((2, 1, 1), dtype=np.float32)
    errors = score_range_error(estimates, np.array([[[0.0]], [[np.nan]]]))
    assert errors[0].item() == 1.0 and np.isnan(errors[1].item())
    with pytest.raises(ValueError, match="first path delay"):
        score_range_error(estimates, np.zeros((2, 2)))


def test_ranging_status_and_scoring_masks_roundtrip(tmp_path):
    obs = SimpleNamespace(
        cfr_est=np.repeat(_response(), 3, axis=1),
        valid_mask=np.array([[[True], [False], [True]]]),
        estimation_success=np.array([[[True], [True], [False]]]),
    )
    result = run_ranging_observation(
        observation=obs, frequency=_grid(), config=RangingConfig(enabled=True),
    )
    for est in (result.pdp_peak, result.phase_slope):
        np.testing.assert_array_equal(est.detection_success.ravel(), [True, False, False])
        assert np.isnan(est.range_error_m).all()
    path = tmp_path / "measurement.h5"
    with h5py.File(path, "w") as h5:
        h5["observation/cfr_est"] = obs.cfr_est
        hdf5_writer._write_ranging(h5, SimpleNamespace(ranging=result))
    with h5py.File(path, "r+") as h5:
        schema_validator._validate_ranging(h5)
        h5["ranging/pdp_peak/range_error_valid"][0, 0, 0] = True
        with pytest.raises(schema_validator.SchemaValidationError, match="range_error_m"):
            schema_validator._validate_ranging(h5)
        h5["ranging/pdp_peak/range_error_m"][0, 0, 0] = 0.0
        del h5["ranging/pdp_peak/range_error_valid"]
        schema_validator._validate_ranging(h5)  # Older fully scored results still pass.

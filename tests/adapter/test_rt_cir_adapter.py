"""Verify CIR extraction from Sionna RT via adapter."""

from pathlib import Path

import numpy as np
import pytest

from sionna_measurement_sim.adapters.sionna_rt.rt_solver import (
    SionnaRTConfig,
    run_sionna_rt_truth,
)
from sionna_measurement_sim.domain.antenna import AntennaSpec
from sionna_measurement_sim.domain.frequency import FrequencyGrid
from sionna_measurement_sim.io.label_parser import load_topology_from_label


class TestCIRAdapter:
    def test_cir_shape_6d_4x4_mimo(self):
        topology = load_topology_from_label(
            Path("tests/fixtures/scenes/test/test5.json"), max_bs=2, max_ue=2,
        )
        antenna = AntennaSpec(
            tx_num_rows=2, tx_num_cols=2,
            rx_num_rows=2, rx_num_cols=2,
            tx_polarization="V", rx_polarization="V",
        )
        frequency = FrequencyGrid.from_center_bandwidth(3.5e9, 20e6, 8)
        result = run_sionna_rt_truth(
            topology, antenna, frequency,
            SionnaRTConfig(
                scene_file=Path("tests/fixtures/scenes/test/scene.xml"),
                seed=1, max_depth=1, specular_reflection=True,
                num_time_steps=1,
            ),
        )
        cir = result.cir_truth
        assert cir is not None
        # 6D: [snapshot, tx, rx, rx_ant, tx_ant, path]
        assert cir.coefficients.ndim == 6
        assert cir.coefficients.shape[0] == 1  # 1 snapshot
        assert cir.coefficients.shape[1] == 2  # tx
        assert cir.coefficients.shape[2] == 2  # rx
        assert cir.coefficients.shape[3] == 4  # rx_ant (2x2)
        assert cir.coefficients.shape[4] == 4  # tx_ant (2x2)
        assert cir.delays_s.shape == cir.coefficients.shape
        assert cir.valid.shape == cir.coefficients.shape
        assert np.all(np.isfinite(cir.delays_s))
        assert np.all(cir.delays_s >= 0)

    @pytest.mark.parametrize("normalize_delays", [False, True])
    @pytest.mark.parametrize(
        ("pattern", "side"), [("iso", 1), ("hw_dipole", 1), ("iso", 2)]
    )
    def test_cir_and_cfr_share_delay_reference(self, normalize_delays, pattern, side):
        topology = load_topology_from_label(
            Path("tests/fixtures/scenes/test/test5.json"), max_bs=1, max_ue=1,
        )
        frequency = FrequencyGrid.from_center_bandwidth(3.5e9, 20e6, 8)
        result = run_sionna_rt_truth(
            topology,
            AntennaSpec(
                tx_num_rows=side, tx_num_cols=side,
                rx_num_rows=side, rx_num_cols=side,
                tx_pattern=pattern, rx_pattern=pattern,
                tx_polarization="V", rx_polarization="V",
            ),
            frequency,
            SionnaRTConfig(
                scene_file=Path("tests/fixtures/scenes/test/scene.xml"),
                max_depth=1,
                specular_reflection=True,
                normalize_delays=normalize_delays,
            ),
        )
        cir = result.cir_truth
        assert cir is not None and result.truth is not None
        valid = cir.valid[0]
        absolute = result.path_table.tau_s[valid]
        assert absolute.size and absolute.min() > 0
        # One device pair shares a delay reference across all antenna pairs.
        expected = absolute - absolute.min() if normalize_delays else absolute
        np.testing.assert_allclose(cir.delays_s[0][valid], expected, atol=1e-13)

        assert np.any(np.abs(result.truth.cfr) > 0)
        offsets = frequency.frequencies_hz - frequency.center_frequency_hz
        phase = -2j * np.pi * cir.delays_s[0][..., None] * offsets
        reconstructed = (cir.coefficients[0][..., None] * np.exp(phase)).sum(axis=-2)
        np.testing.assert_allclose(reconstructed, result.truth.cfr, rtol=1e-5, atol=1e-9)

    def test_cir_dtype(self):
        topology = load_topology_from_label(
            Path("tests/fixtures/scenes/test/test5.json"), max_bs=1, max_ue=1,
        )
        antenna = AntennaSpec(
            tx_polarization="V", rx_polarization="V",
        )
        frequency = FrequencyGrid.from_center_bandwidth(3.5e9, 20e6, 8)
        result = run_sionna_rt_truth(
            topology, antenna, frequency,
            SionnaRTConfig(
                scene_file=Path("tests/fixtures/scenes/test/scene.xml"),
                seed=1, max_depth=0,
            ),
        )
        cir = result.cir_truth
        assert cir.coefficients.dtype == np.complex64
        assert cir.delays_s.dtype == np.float32
        assert cir.valid.dtype == np.bool_

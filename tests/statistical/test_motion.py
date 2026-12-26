"""Phase 6 statistical tests for Doppler and motion."""

import h5py
import numpy as np
import pytest


class TestStaticDoppler:
    def test_static_scene_yields_zero_doppler(self, rt_static_h5):
        """Without velocity, Sionna RT must not produce Doppler shifts."""
        with h5py.File(rt_static_h5, "r") as h5:
            doppler = h5["paths/samples/doppler_hz"][()]
            assert np.all(np.isfinite(doppler))
            assert float(np.max(np.abs(doppler))) < 1e-3


class TestMovingDoppler:
    def test_moving_tx_yields_nonzero_doppler(self, rt_moving_h5, legacy_rt_outputs):
        """Configured velocity must produce non-zero path Doppler."""
        with h5py.File(rt_moving_h5, "r") as h5:
            doppler = h5["paths/samples/doppler_hz"][()]
            assert np.any(np.abs(doppler) > 1e-6), (
                "Non-zero velocity must produce non-zero Doppler"
            )
            if legacy_rt_outputs is None:
                # The first UE approaches the BS at 1 m/s. Reflections can have either sign.
                los = h5["paths/samples/path_type"][()] == b"los"
                assert np.any(los)
                np.testing.assert_allclose(doppler[los], 3.5e9 / 299_792_458, rtol=1e-5)


class TestMotionTimestampMonotonic:
    def test_single_snapshot_ok(self):
        from sionna_measurement_sim.domain.motion import MotionSpec

        m = MotionSpec(
            snapshot_id=np.array([0], dtype=np.int64),
            timestamp_s=np.array([0.0], dtype=np.float64),
            sampling_frequency_hz=0.0,
            num_time_steps=1,
        )
        assert m.timestamp_s.shape == (1,)

    def test_multi_snapshot_monotonic(self):
        from sionna_measurement_sim.domain.motion import MotionSpec

        m = MotionSpec.doppler_synthetic(num_time_steps=20, sampling_frequency_hz=200.0)
        assert np.all(np.diff(m.timestamp_s) > 0)
        assert m.timestamp_s[-1] == pytest.approx(19 / 200.0)


class TestDopplerFieldPresence:
    def test_doppler_hz_field_exists_and_finite(self, rt_static_h5):
        with h5py.File(rt_static_h5, "r") as h5:
            doppler = h5["paths/samples/doppler_hz"]
            assert doppler is not None
            assert np.all(np.isfinite(doppler[()]))

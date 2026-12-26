"""Small CPU RT runs for tests that also support archived experiment outputs."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--legacy-rt-outputs",
        type=Path,
        metavar="DIR",
        help="Read historical phase*/e2e* directories under DIR instead of generating CPU samples.",
    )


@pytest.fixture(scope="session")
def legacy_rt_outputs(pytestconfig):
    return pytestconfig.getoption("--legacy-rt-outputs")


def _rt_config(tmp_path_factory, name, **kwargs):
    from sionna_measurement_sim.rt.truth_pipeline import RTTruthRunConfig

    scene = Path(__file__).parent / "fixtures/scenes/test"
    return RTTruthRunConfig(
        label_file=scene / "test5.json",
        scene_file=scene / "scene.xml",
        output_dir=tmp_path_factory.mktemp(name),
        device="cpu",
        max_bs=1,
        max_ue=1,
        max_depth=1,
        num_subcarriers=16,
        seed=1,
        **kwargs,
    )


@pytest.fixture(scope="session")
def rt_batch_dir(tmp_path_factory, legacy_rt_outputs):
    if legacy_rt_outputs is not None:
        return legacy_rt_outputs / "phase8_batch"

    from sionna_measurement_sim.app.batch_runner import run_batch_experiment
    from sionna_measurement_sim.domain.batch import BatchConfig

    config = _rt_config(
        tmp_path_factory,
        "batch",
        observation_snr_db=40.0,
        observation_seed=5,
        phy_standard="custom_ofdm",
        calibration_enabled=True,
    )
    result = run_batch_experiment(config, BatchConfig(enabled=True, total_batches=2))
    assert result.failed == 0, [entry.error_message for entry in result.entries]
    return config.output_dir


@pytest.fixture(scope="session")
def rt_calibration_dir(legacy_rt_outputs, rt_batch_dir):
    if legacy_rt_outputs is not None:
        return legacy_rt_outputs / "phase7_calibration"
    return rt_batch_dir / "batch_000"


@pytest.fixture(scope="session")
def rt_mimo_h5(tmp_path_factory, legacy_rt_outputs):
    if legacy_rt_outputs is not None:
        return legacy_rt_outputs / "e2e_4x4_final/results.h5"

    from sionna_measurement_sim.rt.truth_pipeline import run_rt_truth_pipeline

    config = _rt_config(
        tmp_path_factory,
        "mimo",
        synthetic_array=False,
        bs_num_rows=2,
        bs_num_cols=2,
        ue_num_rows=2,
        ue_num_cols=2,
    )
    return run_rt_truth_pipeline(config)


@pytest.fixture(scope="session")
def rt_static_h5(legacy_rt_outputs, rt_mimo_h5):
    if legacy_rt_outputs is not None:
        return legacy_rt_outputs / "phase3_paths/results.h5"
    return rt_mimo_h5


@pytest.fixture(scope="session")
def rt_moving_h5(tmp_path_factory, legacy_rt_outputs):
    if legacy_rt_outputs is not None:
        return legacy_rt_outputs / "e2e_doppler_test/results.h5"

    from sionna_measurement_sim.rt.truth_pipeline import run_rt_truth_pipeline

    # The first UE is directly below the first BS in test5.json.
    config = _rt_config(
        tmp_path_factory,
        "moving",
        center_frequency_hz=3.5e9,
        ue_velocity_mps=(0.0, 0.0, 1.0),
        num_time_steps=2,
        sampling_frequency_hz=200.0,
    )
    return run_rt_truth_pipeline(config)

"""CPU regression tests for R01/R07. No ray tracer or GPU is needed."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.app import cli
from sionna_measurement_sim.app.scene_index import _rt_run_config_from_measurement_config
from sionna_measurement_sim.config.loader import load_config
from sionna_measurement_sim.config.schema import CarrierConfig, PHYConfig
from sionna_measurement_sim.domain.link import LinkConfig
from sionna_measurement_sim.domain.observation import DiagnosticsReport
from sionna_measurement_sim.io import hdf5_writer, schema_validator
from sionna_measurement_sim.phy import nr_pusch_observation as pusch
from sionna_measurement_sim.phy.nr_srs_observation import run_nr_srs_observation


def _inject_failure(*args, **kwargs):
    raise RuntimeError("test receiver failure")


def _run(mode, policy):
    phy = PHYConfig(
        num_prb=4, num_antenna_ports=1, num_layers=1, snr_db=30.0,
        mimo_mode="mu_mimo" if mode == "mu" else "su_mimo",
        receiver_failure_policy=policy, perfect_csi=False,
    )
    if mode == "batch":
        object.__setattr__(phy, "nr_pusch_batch_size", 2)
    shape = (1, 1 if mode == "su" else 2, 1, 2 if mode == "mu" else 1, 1, 1)
    a = np.ones(shape, np.complex64)
    if mode == "mu":
        a[0, :, 0, :, 0, 0] = [[1, 0.5], [0.5, 1]]
    return pusch.run_nr_pusch_observation(
        a, np.zeros(shape, np.float32), LinkConfig(), phy, CarrierConfig(),
    )


def _write_receiver(h5, result):
    out = SimpleNamespace(
        observation=result["observation"], evaluation=result["evaluation"],
        waveform=result["waveform_spec"], waveform_extras=result["waveform_grids"],
    )
    hdf5_writer._write_observation(h5, out)
    hdf5_writer._write_evaluation(h5, out)
    hdf5_writer._write_waveform(h5, out)


@pytest.mark.parametrize("mode", ["su", "batch", "mu"])
@pytest.mark.parametrize("stage", ["ls", "decoder"])
@pytest.mark.parametrize("policy", ["mark_invalid", "fail_fast"])
def test_receiver_failures(mode, stage, policy, monkeypatch, tmp_path):
    if stage == "ls":
        monkeypatch.setattr(pusch, "_build_pusch_ls_estimator", lambda tx: _inject_failure)
    else:
        monkeypatch.setattr("sionna.phy.nr.PUSCHReceiver", lambda **kwargs: _inject_failure)
    if policy == "fail_fast":
        with pytest.raises(RuntimeError, match="test receiver failure"):
            _run(mode, policy)
        return

    result = _run(mode, policy)
    if mode == "batch":
        assert result["batching_stats"]["effective_batch_size"] == 2
        assert not result["batching_stats"]["num_batch_fallbacks"]
    obs, ev = result["observation"], result["evaluation"]
    assert not obs.valid_mask.any()
    assert not obs.detection_success.any()
    assert not obs.detection_available
    assert np.all(obs.estimation_success == (stage == "decoder"))
    assert np.all(obs.decode_completed == (stage == "ls"))
    if stage == "ls":
        assert np.all(obs.cfr_est == 0)
        assert not np.allclose(obs.cfr_est, result["cfr_clean_ref"])
    assert not ev.metric_valid_mask.any()
    for metric in (ev.nmse_db, ev.nmse_db_total, ev.correlation, ev.amplitude_error_db,
                   ev.phase_error_rad, ev.ber, ev.bler):
        assert np.isnan(metric).all()
    assert ev.num_blocks == ev.num_bits == 0
    diagnostics = DiagnosticsReport.from_evaluation(ev, obs)
    assert diagnostics.worst_link_index is None
    assert diagnostics.median_nmse_db is None
    assert diagnostics.num_failed_links == obs.valid_mask.size
    json.dumps(diagnostics.to_summary_dict(), allow_nan=False)

    path = tmp_path / "receiver.h5"
    with h5py.File(path, "w") as h5:
        _write_receiver(h5, result)
    with h5py.File(path, "r+") as h5:
        schema_validator._validate_receiver_values(h5)
        schema_validator._validate_bler_contract(h5)
        assert "evaluation/detection_rate" not in h5
        assert np.all(h5["observation/failure_code"][()] == (1 if stage == "ls" else 2))
        if stage == "ls":
            h5["observation/cfr_est"][...] = result["cfr_clean_ref"]
            with pytest.raises(schema_validator.SchemaValidationError, match="zero-filled"):
                schema_validator._validate_receiver_values(h5)
        else:
            h5["evaluation/nmse_db"][...] = 0.0
            with pytest.raises(schema_validator.SchemaValidationError, match="metric mask"):
                schema_validator._validate_receiver_values(h5)


def _runtime_configs(template, enabled):
    cfg = load_config(template)
    cfg.impairments.awgn.enabled = enabled
    if cfg.phy.standard == "nr_pusch":
        cfg.phy.ebno_db = 6.0
        cfg.phy.num_layers = cfg.phy.num_antenna_ports = 1
    with (
        patch("sionna_measurement_sim.config.loader.load_config_or_exit", return_value=cfg),
        patch("sionna_measurement_sim.rt.truth_pipeline.run_rt_truth_pipeline") as run,
        patch.object(cli, "_write_output_run_config"),
    ):
        cli.main(["--config", template, "run-full"])
    return run.call_args.args[0], _rt_run_config_from_measurement_config(cfg)


@pytest.mark.parametrize("enabled", [True, False])
def test_awgn_and_ebno_from_both_entrypoints(enabled, tmp_path):
    configs = _runtime_configs("config/defaults/nr_pusch_mvp.yaml", enabled)
    variances = []
    for cfg in configs:
        assert cfg.ebno_db == 6.0
        cfg = replace(cfg, device="cpu")
        a = np.ones((1, 1, 1, 1, 1, 1), np.complex64)
        result = pusch.run_nr_pusch_observation(
            a, np.zeros(a.shape, np.float32), cfg.link_config, cfg, cfg,
        )
        grids = result["waveform_grids"]
        meta = json.loads(result["impairments"].awgn_config)
        assert meta["enabled"] == enabled
        assert meta["noise_mode"] == ("ebno" if enabled else "disabled")
        variances.append(grids["noise_variance"])
        if enabled:
            assert meta["ebno_db"] == 6.0
            assert np.all(grids["noise_variance"] > 0)
        else:
            assert np.all(grids["noise_variance"] == 0)
            assert np.isnan(result["observation"].snr_db).all()
            np.testing.assert_array_equal(grids["rx_grid_clean"], grids["rx_grid"])
        with h5py.File(tmp_path / "noisy.h5", "w") as h5:
            _write_receiver(h5, result)
            schema_validator._validate_receiver_values(h5)
            schema_validator._validate_bler_contract(h5)
    np.testing.assert_array_equal(*variances)


def test_formal_srs_without_awgn_including_multiuser():
    configs = _runtime_configs("config/tasks/nr_srs_64prb_formal.yaml", False)
    for cfg in configs:
        cfg.srs_config.multiuser.enabled = True
        h = np.ones((2, 1, 1, 2, 768), np.complex64)
        result = run_nr_srs_observation(h, cfg.link_config, cfg, cfg)
        grids = result["waveform_grids"]
        assert not np.any(grids["noise_variance"])
        assert not np.any(result["multiuser"].noise_variance)
        assert not json.loads(result["impairments"].awgn_config)["enabled"]
        # Other impairments in this recipe must still be applied.
        assert not np.allclose(grids["rx_grid_clean"], grids["rx_grid"])
        quiet = replace(cfg, impairment_config=replace(
            cfg.impairment_config, cfo_hz=None, sfo_ppm=None,
            timing_offset_samples=None, phase_offset_rad=None,
        ))
        quiet_result = run_nr_srs_observation(h, quiet.link_config, quiet, quiet)
        grids = quiet_result["waveform_grids"]
        np.testing.assert_array_equal(grids["rx_grid"], grids["rx_grid_clean"])
        mu = quiet_result["multiuser"]
        np.testing.assert_array_equal(mu.rx_grid_shared, mu.rx_grid_clean_shared)


def test_channel_metrics_exclude_invalid_links_and_do_not_cancel_phase():
    ref = np.ones((1, 1, 2, 1, 1, 2), np.complex64)
    est = ref * (2 * np.exp(1j * np.deg2rad([179.0, -179.0])))
    valid = np.array([[[True, False]]])
    mask, nmse, gain, phase, corr = pusch._channel_metrics(ref, est, valid)
    np.testing.assert_array_equal(mask, valid)
    np.testing.assert_allclose(nmse[mask], 10 * np.log10(np.mean(abs(est - ref) ** 2)), rtol=1e-6)
    np.testing.assert_allclose(gain[mask], 20 * np.log10(2), rtol=1e-6)
    np.testing.assert_allclose(phase[mask], np.deg2rad(179.0), rtol=1e-6)
    np.testing.assert_allclose(corr[mask], np.cos(np.deg2rad(1.0)), rtol=1e-6)
    assert np.isnan(corr[~mask]).all()


def test_partial_failure_does_not_bias_metrics(monkeypatch):
    real_builder = pusch._build_pusch_ls_estimator

    def build(tx):
        regular = real_builder(tx)
        estimators = iter((_inject_failure, regular))
        return lambda *args: next(estimators)(*args)

    monkeypatch.setattr(pusch, "_build_pusch_ls_estimator", build)
    result = _run("two_links", "mark_invalid")
    obs, ev = result["observation"], result["evaluation"]
    np.testing.assert_array_equal(obs.valid_mask.ravel(), [False, True])
    assert ev.estimation_failure_rate == 0.5
    assert ev.num_blocks == 1
    assert np.isnan(ev.nmse_db[0, 0, 0])
    report = DiagnosticsReport.from_evaluation(ev, obs)
    assert report.worst_link_index == (0, 1, 0)
    assert report.median_nmse_db == float(ev.nmse_db[0, 1, 0])


def test_legacy_h5_still_requires_finite_metrics(tmp_path):
    with h5py.File(tmp_path / "legacy.h5", "w") as h5:
        h5["observation/cfr_est"] = np.ones((1,) * 6, np.complex64)
        h5["observation/snr_db"] = np.ones((1,) * 3)
        h5["evaluation/nmse_db"] = np.zeros((1,) * 3)
        schema_validator._validate_receiver_values(h5)
        h5["evaluation/nmse_db"][...] = np.nan
        with pytest.raises(schema_validator.SchemaValidationError, match="finite"):
            schema_validator._validate_receiver_values(h5)

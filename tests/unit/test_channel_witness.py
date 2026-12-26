"""Analytic V3 publications, no ray tracer, channel sampler or generated data needed."""

import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.stage_contract import PRODUCTS
from sionna_measurement_sim.io.stage_store import publish_truth
from sionna_measurement_sim.postprocess.channel_witness import (
    WitnessLimits,
    channel_witness,
    main,
)


def _analytic() -> TruthData:
    # fc*tau = 1/4 turn, so raw +j maps to baseband +1. The t=1/8 s
    # snapshot adds 1/4 turn of Doppler. Link 2 cancels at every frequency.
    shape = (2, 2, 1, 2)  # links, rx elements, tx elements, path slots
    raw = np.ones(shape, complex) * 1j
    raw[1, ..., 1] = -1j
    raw[0, ..., 1] = 999  # deliberately nonzero padding
    valid = np.ones(shape, bool)
    valid[0, ..., 1] = False
    delays = np.full(shape, 2.5e-9)
    delays[~valid] = -1
    b = np.stack([raw / 1j, raw])
    cfr = np.zeros((2, 2, 2, 1, 3), dtype=complex)
    s, c = np.sin(np.pi / 8), np.cos(np.pi / 8)
    cfr[0, 0] = [c + 1j * s, 1, c - 1j * s]
    cfr[1, 0] = cfr[0, 0] * 1j
    fields = {
        "links/link_id": np.array([1, 2]),
        "links/tx_id": np.array([0, 0]),
        "links/rx_id": np.array([1, 2]),
        "links/scene_id": np.array(["room", "room"]),
        "links/direction": np.asarray("downlink"),
        "scene/coordinate_system": np.asarray("xyz"),
        "scene/map_id": np.asarray("room"),
        "axes/frequencies_hz": np.array([75e6, 100e6, 125e6]),
        "axes/time_s": np.array([0, 0.125]),
        "axes/carrier_hz": np.asarray(100e6),
        "axes/bandwidth_hz": np.asarray(75e6),
        "axes/delay_reference": np.asarray("absolute"),
        "quality/geometric_exists": np.ones(2, bool),
        "quality/los_exists": np.ones(2, bool),
        "quality/nlos_exists": np.array([False, True]),
        "quality/path_count": np.array([1, 2]),
        "quality/incoherent_path_power_db": 10 * np.log10([1, 2]),
        "quality/finite": np.ones((2, 2), bool),
        "quality/nonzero": np.array([[True, False]] * 2),
        "quality/mean_cfr_power_db": np.array([[0.0, -np.inf]] * 2),
        "channel/cfr": cfr,
        "channel/cir/coefficients": b,
        "channel/cir/delays_s": np.stack([delays, delays]),
        "channel/cir/valid": np.stack([valid, valid]),
        "paths/a": raw,
        "paths/tau_s": delays,
        "paths/doppler_hz": np.full(shape, 2.0),
        "paths/valid": valid,
        "paths/path_type": np.where(valid, "los", "invalid"),
        "paths/path_depth": np.zeros(shape, np.int32),
        "paths/vertices_m": np.zeros((*shape, 1, 3)),
    }
    for field in ("theta_t_rad", "theta_r_rad", "phi_t_rad", "phi_r_rad"):
        fields["paths/" + field] = np.zeros(shape)
    for field in ("interaction_type", "object_id", "primitive_id"):
        fields["paths/" + field] = np.zeros((*shape, 1), np.uint32)
    for role in ("tx", "rx"):
        fields[f"devices/{role}_array_shape"] = np.array([2 if role == "rx" else 1, 1])
        fields[f"devices/{role}_spacing_lambda"] = np.array([0.5, 0.5])
        fields[f"devices/{role}_polarization"] = np.asarray("V")
        fields[f"devices/{role}_pattern"] = np.asarray("iso")
        fields[f"devices/{role}_velocity_mps"] = np.zeros(3)
        fields[f"devices/{role}_positions_m"] = np.zeros((2, 3))
        fields[f"devices/{role}_orientation_rad"] = np.zeros((2, 3))
    recipe = {
        "spec": {"rt": {"engine": "sionna_rt"}},
        "versions": {"sionna_rt": "2.0.1"},
        "coefficient_reference": "baseband_including_carrier_phase",
        "gain_normalization": "none",
        "time_model": "frozen_geometry_doppler",
    }
    return TruthData(fields, recipe, ("cfr", "cir", "paths"))


def test_witness_handles_doppler_absolute_rf_and_exact_cancellation(tmp_path):
    ref = publish_truth(tmp_path / "T", _analytic())
    report = channel_witness(ref.directory, WitnessLimits(1e-13, 1e-14, 1e-13))
    assert report["status"] == "passed"
    assert report["manifest_sha256"] == ref.manifest_sha256
    for name in ("cir", "paths"):
        check = report[name]
        assert check["relative_l2"]["count"] == 1
        assert check["relative_l2"]["p99"] < 1e-13
        assert check["zero_snapshot_max_abs"]["count"] == 2
        assert check["zero_snapshot_max_abs"]["max"] == 0
        assert check["per_link"][1]["relative_l2"] is None
    json.dumps(report, allow_nan=False)


def test_cir_corruption_does_not_modify_raw_path_control(tmp_path):
    data = _analytic()
    data.fields["channel/cir/coefficients"][1, 0, 1, 0, 0] *= -1
    data.fields["channel/cir/coefficients"][1, 1, 0, 0, 0] += 0.25
    ref = publish_truth(tmp_path / "T", data)
    report = channel_witness(ref.directory, WitnessLimits(1e-9, 1e-12, 1e-9))
    assert report["status"] == "failed"
    assert report["cir"]["failed_link_indices"] == [0, 1]
    assert report["cir"]["worst_index"][:4] == [1, 0, 1, 0]
    assert report["cir"]["relative_l2"]["max"] == pytest.approx(1.0)
    assert report["cir"]["zero_snapshot_max_abs"]["max"] == pytest.approx(0.25)
    assert report["paths"]["status"] == "passed"


def test_raw_path_phase_error_and_unknown_reference_fail_gate(tmp_path):
    data = _analytic()
    data.fields["paths/a"] *= -1
    ref = publish_truth(tmp_path / "bad-phase", data)
    limits = WitnessLimits(1e-9, 1e-12, 1e-9)
    report = channel_witness(ref.directory, limits)
    assert report["cir"]["status"] == "passed"
    assert report["paths"]["relative_l2"]["max"] == pytest.approx(2.0)
    assert report["status"] == "failed"
    data.recipe["versions"]["sionna_rt"] = "unknown"
    ref = publish_truth(tmp_path / "unknown", data)
    report = channel_witness(ref.directory, limits)
    assert report["paths"]["status"] == "unverified"
    assert report["status"] == "failed"


def test_cli_reads_one_verified_truth_and_never_imports_rt(tmp_path, capsys):
    data = _analytic()
    for key in PRODUCTS["paths"]:
        del data.fields[key]
    ref = publish_truth(tmp_path / "T", TruthData(data.fields, data.recipe, ("cir", "cfr")))
    before = {p.name: p.read_bytes() for p in ref.directory.iterdir()}
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import runpy,sys\n"
            "try: runpy.run_module('sionna_measurement_sim.postprocess.channel_witness', "
            "run_name='__main__')\n"
            "finally: assert not {'sionna.rt','torch','mitsuba','drjit'}.intersection(sys.modules)",
            str(ref.directory),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    measured = json.loads(result.stdout)
    assert measured["status"] == "measured"
    assert measured["paths"]["status"] == "unavailable"
    assert {p.name: p.read_bytes() for p in ref.directory.iterdir()} == before
    assert (
        main([str(ref.directory), "--cir-rtol", "1e-8", "--zero-atol", "0", "--paths-rtol", "1e-5"])
        == 1
    )
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    with h5py.File(ref.directory / "truth.h5", "r+") as h5:
        h5["channel/cfr"][0, 0, 0, 0, 1] = 42
    assert main([str(ref.directory)]) == 2
    assert "checksum" in json.loads(capsys.readouterr().out)["error"]


def test_required_products_and_limits(tmp_path):
    data = _analytic()
    fields = {k: v for k, v in data.fields.items() if k not in PRODUCTS["cir"]}
    ref = publish_truth(tmp_path / "T", TruthData(fields, data.recipe, ("cfr", "paths")))
    with pytest.raises(ValueError, match="both cir and cfr"):
        channel_witness(ref.directory)
    for value in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            WitnessLimits(value, 0)
    with pytest.raises(ValueError, match="both"):
        WitnessLimits(1e-9)

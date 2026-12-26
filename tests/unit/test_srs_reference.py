"""CPU checks against the frozen external SRS grid, never a MATLAB dependency."""

import json

import h5py
import numpy as np
import pytest
from test_stage_contract import fixture

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.benchmark import srs_reference as ref
from sionna_measurement_sim.io.stage_store import publish_truth

_CASES = json.loads(ref.REFERENCE.read_bytes())["cases"]


def test_report_keeps_raw_pilot_mismatch_distinct_from_phase_and_geometry(capsys):
    assert ref.main(["--require-sequence", "nr_zc"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["reference_sha256"] == (
        "001fa7ddcc7c6e9f651afc782bd2b2bb5f769156f7080a69648518d83fad62bd"
    )
    assert report["release"] == "2025a" and report["toolbox_version"] == "25.1"
    assert report["sequence_matches"] == {"zc_like": False, "nr_zc": False, "nr_short": True}
    assert ref.main(["--require-sequence", "nr_short"]) == 0
    assert len(report["cases"]) == 5
    for case in report["cases"].values():
        for mode, comparison in case.items():
            assert comparison["indices_equal"]
            assert comparison["cyclic_factor_max_abs"] <= 2e-5
            assert comparison["power_max_relative"] <= 1e-6
            if mode == "nr_short":
                assert comparison["sequence_matches"]
                assert comparison["base_max_abs"] < 1e-7
                assert comparison["pilot_max_abs"] < 1e-7
                assert comparison["pilot_nmse"] < 1e-14
                continue
            assert not comparison["sequence_matches"]
            assert comparison["base_max_abs"] > 1
            assert comparison["pilot_max_abs"] > 1
    # M=24, group 0. First MATLAB chip is not the subset's unity chip.
    np.testing.assert_allclose(_CASES[0]["rows"][0][2:4], [2**-0.5, -(2**-0.5)], atol=1e-14)
    assert report["cases"]["comb2_default"]["nr_zc"]["pilot_nmse"] == pytest.approx(
        2.155499, abs=2e-5
    )


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
@pytest.mark.parametrize("mode", ["zc_like", "nr_short"])
def test_v3_physical_frequency_and_noiseless_dual_port_recovery(tmp_path, case, mode):
    spec = ref.sounding(case, mode)
    truth = fixture()
    f = truth.fields
    n = 12 * spec.num_prb
    # Independent centered 30 kHz grid. Link 0 has two unity responses, link 1 zero.
    f["axes/bandwidth_hz"] = n * 30_000
    f["axes/frequencies_hz"] = 3.5e9 + np.arange(-n // 2, n // 2) * 30_000
    f["devices/tx_array_shape"] = [1, 2]
    f["channel/cfr"] = np.zeros((1, 2, 1, 2, n), np.complex64)
    f["channel/cfr"][0, 0] = 1
    t = publish_truth(tmp_path / "T", truth)
    o = observe(spec, t.directory, tmp_path / "O")
    rows = np.asarray(case["rows"])
    k, sym = rows[:, :2].astype(int).T
    with h5py.File(o.directory / "obs.h5", "r") as h:
        np.testing.assert_array_equal(h["resources/symbol_index"][:], sym)
        np.testing.assert_array_equal(h["resources/subcarrier_index"][:], k)
        bins = k - n // 2
        np.testing.assert_array_equal(h["resources/fft_bin"][:][k], bins)
        np.testing.assert_array_equal(h["axes/frequencies_hz"][:][k], 3.5e9 + bins * 30_000)
        np.testing.assert_allclose(h["resources/power_scale"][:] ** 2, 10, rtol=1e-6)
        measured = np.zeros((2, n), bool)
        measured[:, k] = True
        np.testing.assert_array_equal(h["resources/measured"][:], measured)
        estimates = h["estimates/cfr"][:]
        np.testing.assert_allclose(estimates[0, 0][measured], 1, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(estimates[1, 0][measured], 0)
        assert np.isnan(estimates[:, 0, ~measured]).all()


def test_only_representable_phases_are_compared():
    assert ref._shifts(2, 2) == [3, 9]
    assert ref._shifts(4, 1) == [1, 7]
    with pytest.raises(ValueError, match="not representable"):
        ref._shifts(2, 1)


@pytest.mark.parametrize("error", ["indices", "cyclic factor", "per-port RE power"])
def test_gate_rejects_wrong_hop_or_changed_port(monkeypatch, error):
    original = ref.pilot_grid

    def defective(spec, ports):
        plan, grid, scale = original(spec, ports)
        if ports == 2:
            if error == "indices":
                plan.re_subcarrier_indices[-1] -= 48
            elif error == "cyclic factor":
                # Preserve unit pilot power and match TX phase to the corrupted pilot.
                plan.pilot_symbols[1, 13] *= -1
                grid[1, 13] *= -1
            else:
                grid[0, 12] *= 0.5
        return plan, grid, scale

    monkeypatch.setattr(ref, "pilot_grid", defective)
    with pytest.raises(ValueError, match=error):
        ref._compare(_CASES[3], "nr_zc")

"""Independent MATLAB waveform, analytic phase, noise and replay checks."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec, WifiSpec, parse_observation
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.phy.grid_effects import GridAWGN
from sionna_measurement_sim.phy.he_ltf import (
    ACTIVE_BINS,
    SPACING_HZ,
    estimate_he_ltf,
    field_iq,
    he_frame,
    training_tones,
)
from sionna_measurement_sim.phy.time_channel import ofdm_demodulate


def test_matlab_vector():
    reference = json.loads(Path("tests/fixtures/wifi_he_su_20mhz_4x_ltf.json").read_text())

    def complex_values(key):
        x = np.asarray(reference[key])
        return x[..., 0] + 1j * x[..., 1]

    np.testing.assert_array_equal(ACTIVE_BINS, reference["bin_offsets"])
    np.testing.assert_array_equal(training_tones(), np.ravel(reference["pilots"]))
    field = field_iq()
    np.testing.assert_allclose(field, complex_values("iq"), atol=2e-14, rtol=0)
    fft = np.fft.fftshift(np.fft.fft(field[64:]))
    np.testing.assert_allclose(fft, complex_values("fft_centered"), atol=5e-13, rtol=0)
    np.testing.assert_allclose(np.mean(abs(field[64:]) ** 2), 1, atol=1e-14)
    tones = fft[np.array(ACTIVE_BINS) + 128] / reference["fft_scale"]
    for name, gain in (("ls_flat", 1), ("ls_complex", -0.3 + 0.7j)):
        y = (tones * gain)[None, None, None, :]
        ls = estimate_he_ltf(y, training_tones())
        np.testing.assert_allclose(ls.ravel(), complex_values(name), atol=2e-14, rtol=0)


def test_phase_and_noise_variance():
    frame = he_frame(0)
    h = np.exp(-2j * np.pi * SPACING_HZ * np.array(ACTIVE_BINS) * 100e-9)
    n = 128
    clean = np.repeat(frame.transmit * h, n, axis=0)
    estimate = frame.receive(clean, np.zeros(n)).estimate
    np.testing.assert_allclose(estimate[0, 0, 0], h, atol=1e-13)
    assert not np.allclose(estimate[0, 0, 0], h[::-1])
    noisy = GridAWGN(20, 7, 1).apply(
        clean, frame.active, np.repeat("a", n), np.arange(n), np.zeros(n)
    )
    obs = frame.receive(noisy, np.ones(n)).estimate
    assert np.mean(abs(obs - h) ** 2) == pytest.approx(0.01, rel=0.025)


def test_wifi_grid_and_iq(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def recipe(name):
        return yaml.safe_load(Path("config/stages", name + ".yaml").read_text())

    parent = simulate(TruthSpec.model_validate(recipe("truth-wifi")), tmp_path / "t")
    before = checksum(parent.directory / "truth.h5")
    for key in ("wifi-he", "wifi-iq"):
        spec = parse_observation(recipe(key))
        obs = observe(spec, parent.directory, tmp_path / key)
        result = evaluate(parent.directory, obs.directory, tmp_path / (key + "-score"))
        assert result["failed"] == 0
        m = result["metrics"]["measured"]
        assert m["resource_count"] == 242 and m["scored"] == 2
        with h5py.File(obs.directory / "obs.h5") as o:
            np.testing.assert_array_equal(o["resources/fft_bin"][:], ACTIVE_BINS)
            assert o["resources/measured"][:].all()
            if key == "wifi-he":
                assert m["nmse"] < 1e-12
                assert "signal/rx_iq" not in o
            else:
                s = o["sampling"]
                assert s["cp_sufficient"][:].all()
                base = ofdm_demodulate(
                    o["signal/rx_iq"][:],
                    512,
                    s["cp_length"][:],
                    symbols=1,
                    first_sample=s["first_sample"][()],
                    window_offset=s["window_offset"][()],
                )
                np.testing.assert_allclose(
                    base[..., np.array(ACTIVE_BINS) + 256] / np.sqrt(2),
                    o["signal/rx_grid"][:],
                    atol=1e-14,
                    rtol=0,
                )
                assert 0 < m["nmse"] < 0.2
    assert before == checksum(parent.directory / "truth.h5")
    with pytest.raises(ValueError, match="HE-LTF"):
        WifiSpec(protocol="wifi_he_su", iq={"fft_size": 242, "cp_length": 64})
    wrong = recipe("truth-wifi")
    wrong["grid"]["carrier_hz"] = 3.5e9
    t2 = simulate(TruthSpec.model_validate(wrong), tmp_path / "other")
    with pytest.raises(ValueError, match="channels"):
        observe(parse_observation(recipe("wifi-he")), t2.directory, tmp_path / "wrong")

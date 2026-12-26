"""CPU-only noise reference checks on synthetic links, without a ray tracer."""

import json
from dataclasses import replace

import h5py
import numpy as np
import pytest
from test_stage_alignment import _rows, _truth

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.noise import noise_contract
from sionna_measurement_sim.io.stage_store import open_obs, publish_obs, publish_truth
from sionna_measurement_sim.phy.receive_chain import (
    apply_effects,
    dmrs_noise_variance,
    receiver_variance,
)
from sionna_measurement_sim.postprocess.observation_qa import build_observation_qa

_THERMAL = dict(kind="thermal_noise", temperature_k=145.0, noise_figure_db=10 * np.log10(2))
_AWGN = dict(kind="awgn", snr_db=13)
_DENSITY = 1.380649e-23 * (145 + 290) * 1000


def _spec(protocol="nr_srs", *effects, iq=False, **kwargs):
    wifi = protocol == "wifi_he_su"
    raw = {} if wifi else {"num_prb": 4, "spacing_hz": 30000}
    if protocol.endswith("_joint"):
        raw["groups"] = [[9, 6]]
    if iq:
        raw["iq"] = {
            "fft_size": 256 if wifi else 64,
            "cp_length": 64 if wifi else 16,
            "oversampling": 2,
            "half_width": 4,
        }
    return parse_observation(
        {**raw, "protocol": protocol, "impairments": list(effects), "save_rx": True, **kwargs}
    )


def _source(tmp_path, protocol, *, delay_s=0.0):
    """Two snapshots. Distinct, orthogonal links share a single BS in joint mode."""
    joint = protocol.endswith("_joint")
    nr = 2 if protocol == "nr_pusch_joint" else 1
    data = _truth(rx_ports=nr)
    f = data.fields
    rows = [0, 2] if joint else [0]
    for name, value in list(f.items()):
        if name.startswith("quality/"):
            f[name] = value[:, rows] if value.ndim == 2 else value[rows]
        elif name.startswith("links/") and name != "links/direction":
            f[name] = value[rows]
        elif name.endswith(("_positions_m", "_orientation_rad")):
            f[name] = value[rows]
    if protocol == "wifi_he_su":
        f["axes/carrier_hz"] = 2412e6
        f["axes/frequencies_hz"] = 2412e6 + 78125 * np.arange(-128, 128)
        f["axes/bandwidth_hz"] = 20e6
    gain = np.eye(2) if nr == 2 else np.ones((len(rows), 1))
    a = np.array([2e-5, 4e-5])[:, None, None] * gain
    a = a.astype(np.complex64)[..., None, None]
    f["channel/cir/coefficients"] = a
    f["channel/cir/delays_s"] = np.full(a.shape, delay_s)
    f["channel/cir/valid"] = np.ones(a.shape, bool)
    offsets = f["axes/frequencies_hz"] - f["axes/carrier_hz"]
    f["channel/cfr"] = (a * np.exp(-2j * np.pi * delay_s * offsets)).astype(np.complex64)
    f["quality/mean_cfr_power_db"] = 10 * np.log10(
        np.mean(np.abs(a.astype(np.complex128)) ** 2, axis=(2, 3, 4))
    )
    return publish_truth(tmp_path / "T", replace(data, products=("cfr", "cir")))


def _recipe(ref):
    return json.loads((ref.directory / "manifest.json").read_bytes())["recipe"]


@pytest.mark.parametrize(("protocol", "factor"), [("nr_srs", 1), ("wifi_he_su", 256)])
def test_thermal_noise_on_silent_and_strong_links_and_power_scaling(protocol, factor):
    spec = _spec(protocol, _THERMAL)
    variance = _DENSITY * spec.spacing_hz * factor
    contract = noise_contract(spec)
    assert contract["source"] == "unused"
    assert contract["physical_bin_mw"] == pytest.approx(
        _DENSITY * spec.spacing_hz, rel=1e-12, abs=0
    )
    assert contract["system_temperature_k"] == pytest.approx(435)
    x = np.zeros((64, 2, 8, 64), np.complex128)
    args = {}, None, np.ones((8, 64), bool), ["a"] * 64, np.arange(64), np.zeros(64, int)
    y, _, v, ops = apply_effects(spec, x, *args)
    assert ops == ["rx_grid_thermal_noise_v1"]
    np.testing.assert_allclose(v, variance, rtol=1e-12, atol=0)
    assert np.mean(np.abs(y) ** 2) == pytest.approx(variance, rel=0.02, abs=0)
    assert np.mean(y.real**2) == pytest.approx(variance / 2, rel=0.03, abs=0)
    assert abs(np.mean(y[:, 0] * y[:, 1].conj())) < variance * 0.03
    strong, _, levels, _ = apply_effects(spec, x + 1, *args)
    np.testing.assert_array_equal(levels, v)
    np.testing.assert_allclose(strong - 1, y, atol=2e-16)
    strong32 = np.full(x.shape, 32 + 32j, np.complex64)
    promoted = apply_effects(spec, strong32, *args)[0]
    assert promoted.dtype == np.complex128
    np.testing.assert_allclose(promoted - strong32, y, atol=6e-15)
    # Preserve the existing relative-SNR convention on an exactly silent link.
    assert not apply_effects(_spec(protocol, _AWGN), x, *args)[0].any()


@pytest.mark.parametrize(
    "bad",
    [
        [_THERMAL, _THERMAL],
        [_AWGN, _THERMAL],
        [_THERMAL, _AWGN],
        [dict(_THERMAL, temperature_k=0)],
        [dict(_THERMAL, noise_figure_db=-1)],
        [dict(_THERMAL, snr_db=10)],
    ],
)
def test_unphysical_or_ambiguous_noise_is_rejected(bad):
    with pytest.raises(ValueError):
        _spec("nr_srs", *bad)


def test_calibration_and_dmrs_eligibility_reject_hidden_inputs():
    clock = {"kind": "clock", "ppm": 0, "delay_samples": 0.5}
    for effect in (_AWGN, _THERMAL):
        spec = _spec("nr_pusch", effect, clock, iq=True)
        with pytest.raises(ValueError, match="DMRS"):
            noise_contract(spec)
        off = noise_contract(_spec("nr_pusch", effect, clock, receiver_noise="none", iq=True))
        assert off["source"] == "none" and off["post_noise_effects"] == ["clock"]
        rx = np.ones((2, 1, 14, 48), np.complex128)
        assert not receiver_variance(rx, None, off).any()
        with pytest.raises(ValueError, match="undeclared"):
            receiver_variance(rx, None, off, injected=np.ones(2))
    post = _spec("nr_pusch", clock, _THERMAL, iq=True)
    assert noise_contract(post)["source"] == "thermal_calibration"
    with pytest.raises(ValueError):
        _spec("nr_srs", _THERMAL, receiver_noise="injected")


@pytest.mark.parametrize("users", [1, 2])
def test_repeated_dmrs_estimator_static_frequency_selective_and_joint(users):
    rng = np.random.default_rng(141)
    pilots = np.zeros((users, 4, 48), np.complex64)
    for user in range(users):
        pilots[user, 0, user::2] = 1j
        pilots[user, 3, user::2] = -1
    channel = rng.standard_normal((2, users, 48)) + 1j
    grid = np.einsum("ruf,usf->rsf", channel, pilots)[None]
    assert not dmrs_noise_variance(grid, pilots).any()
    z = rng.normal(size=(512, 2, 4, 48, 2)) * np.sqrt(0.125)
    y = grid + z[..., 0] + 1j * z[..., 1]
    estimated = dmrs_noise_variance(y, pilots)
    assert estimated.mean() == pytest.approx(0.25, rel=0.02)
    np.testing.assert_array_equal(
        estimated[[20, 3, 20]], dmrs_noise_variance(y[[20, 3, 20]], pilots)
    )
    with pytest.raises(ValueError, match="two pilots"):
        dmrs_noise_variance(y[:, :, :-1], pilots[:, :-1])
    with pytest.raises(ValueError, match="disjoint"):
        dmrs_noise_variance(y, np.repeat(pilots[:1], 2, axis=0))


@pytest.mark.parametrize(
    "protocol", ["nr_srs", "nr_srs_joint", "nr_pusch", "nr_pusch_joint", "wifi_he_su"]
)
def test_absolute_noise_direct_iq_replay_and_blocks(tmp_path, protocol):
    truth = _source(tmp_path, protocol)
    spec = _spec(protocol, _THERMAL, iq=True)
    clean = observe(_spec(protocol, iq=True), truth.directory, tmp_path / "clean")
    direct = observe(spec, truth.directory, tmp_path / "direct")
    split = observe(spec, truth.directory, tmp_path / "split", block_frames=1)
    replay = observe(
        spec, truth.directory, tmp_path / "replay", replay=clean.directory, block_frames=1
    )
    assert direct.obs_id == split.obs_id
    factor = 256 if protocol.startswith("wifi") else 1
    expected = _DENSITY * spec.spacing_hz * factor
    assert _recipe(direct)["operators"] == ["rx_iq_thermal_noise_v2"]
    with h5py.File(direct.directory / "obs.h5") as h:
        np.testing.assert_allclose(h["status/noise_variance"][:], expected, rtol=1e-12, atol=0)
        with h5py.File(clean.directory / "obs.h5") as c:
            w = h["signal/rx_iq"][:] - c["signal/rx_iq"][:]
            assert np.mean(np.abs(w) ** 2) == pytest.approx(2 * expected, rel=0.12, abs=0)
        if protocol.startswith("nr_pusch"):
            assert _recipe(direct)["receiver_noise"]["source"] == "thermal_calibration"
            np.testing.assert_array_equal(
                h["status/receiver_noise_variance"][:], h["status/noise_variance"][:]
            )
        else:
            assert "status/receiver_noise_variance" not in h
        for ref in (split, replay):
            with h5py.File(ref.directory / "obs.h5") as other:
                for group in ("signal", "estimates", "status"):
                    for k in h[group]:
                        name = f"{group}/{k}"
                        np.testing.assert_array_equal(h[name][:], other[name][:], err_msg=name)
    if protocol == "nr_srs":
        build_observation_qa([direct.directory], tmp_path / "QA", block_frames=1)
        assert "热噪声" in (tmp_path / "QA/index.html").read_text()


@pytest.mark.parametrize("protocol", ["nr_pusch", "nr_pusch_joint"])
def test_separate_prior_solver_floor_and_replay_with_legacy_clean(tmp_path, monkeypatch, protocol):
    truth = _source(tmp_path, protocol)
    with monkeypatch.context() as m:
        m.setattr("sionna_measurement_sim.app.observe.publish_obs", lambda path, data: data)
        data = observe(_spec(protocol), truth.directory, tmp_path / "fixture")
    # Recreate the old clean V3 representation. It had no configurable prior.
    del data.recipe["receiver_noise"]
    del data.recipe["spec"]["receiver_noise"]
    del data.fields["status/receiver_noise_variance"]
    clean = publish_obs(tmp_path / "legacy", data)
    assert open_obs(clean.directory, truth) == clean
    report = build_observation_qa([clean.directory], tmp_path / "legacy_qa", block_frames=1)
    assert "receiver_noise" not in report["groups"][0]["configuration"]["spec"]
    with h5py.File(clean.directory / "obs.h5") as h:
        assert (h["status/noise_variance"][:] == 0).all()
        assert (h["status/decoder_n0"][:] > 0).all()
    rx = None
    for choice, source in (
        ("auto", "dmrs_difference"),
        ("dmrs", "dmrs_difference"),
        ("none", "none"),
        ("injected", "simulation_injected"),
    ):
        request = _spec(protocol, _AWGN, receiver_noise=choice)
        ref = observe(
            request, truth.directory, tmp_path / choice, replay=clean.directory, block_frames=1
        )
        assert _recipe(ref)["receiver_noise"]["source"] == source
        with h5py.File(ref.directory / "obs.h5") as h:
            measured = h["signal/rx_grid"][:]
            if rx is None:
                rx = measured
            np.testing.assert_array_equal(measured, rx)
            injection = h["status/noise_variance"][:]
            prior = h["status/receiver_noise_variance"][:]
            solver = h["status/decoder_n0"][:]
            assert np.all(injection > 0) and (solver >= prior).all()
            if choice == "injected":
                np.testing.assert_array_equal(injection, prior)
            elif choice == "none":
                assert not prior.any() and (solver > 0).all()
            else:
                expected = dmrs_noise_variance(rx, h["resources/pilots"][:])
                np.testing.assert_array_equal(prior, expected)
                assert not np.array_equal(prior, injection)
        if choice == "auto":
            direct = observe(
                request,
                truth.directory,
                tmp_path / "direct",
                work_dir=tmp_path / "checkpoint",
                block_frames=1,
            )
            restored = observe(
                request,
                truth.directory,
                tmp_path / "restored",
                work_dir=tmp_path / "checkpoint",
                block_frames=1,
            )
            for other in (direct, restored):
                with h5py.File(other.directory / "obs.h5") as h:
                    np.testing.assert_array_equal(h["signal/rx_grid"][:], rx)
                    np.testing.assert_array_equal(h["status/receiver_noise_variance"][:], prior)


@pytest.mark.parametrize("broken", ["source", "prior", "injection", "missing", "shape"])
def test_prior_and_injection_cannot_be_relabeled(tmp_path, monkeypatch, broken):
    truth = _source(tmp_path, "nr_pusch")
    with monkeypatch.context() as m:
        m.setattr("sionna_measurement_sim.app.observe.publish_obs", lambda path, data: data)
        data = observe(_spec("nr_pusch", _THERMAL), truth.directory, tmp_path / "fixture")
    field = "status/receiver_noise_variance"
    if broken == "source":
        data.recipe["receiver_noise"]["source"] = "none"
    elif broken == "prior":
        data.fields[field] = np.zeros(2)
    elif broken == "injection":
        data.fields["status/noise_variance"] = np.zeros(2)
    elif broken == "shape":
        data.fields[field] = data.fields[field][:, None]
    else:
        del data.fields[field]
    with pytest.raises(ValueError, match="noise|status"):
        publish_obs(tmp_path / "bad", data)
    assert not (tmp_path / "bad").exists()


def test_insufficient_cp_rejects_dmrs_instead_of_using_injected_noise(tmp_path):
    fs = 2 * 64 * 30000
    truth = _source(tmp_path, "nr_pusch", delay_s=0.5 / fs)
    spec = _spec("nr_pusch", _AWGN, iq=True)
    short_cp = spec.model_copy(update={"iq": spec.iq.model_copy(update={"cp_length": 0})})
    with pytest.raises(ValueError, match="sufficient CP"):
        observe(short_cp, truth.directory, tmp_path / "unavailable")
    assert not (tmp_path / "unavailable").exists()
    no_prior = short_cp.model_copy(update={"receiver_noise": "none"})
    out = observe(no_prior, truth.directory, tmp_path / "off")
    with h5py.File(out.directory / "obs.h5") as h:
        assert not h["sampling/cp_sufficient"][:].all()
        assert not h["status/receiver_noise_variance"][:].any()
        assert (h["status/noise_variance"][:] > 0).all()


def test_selected_joint_frame_keeps_one_physical_noise_prior(tmp_path, monkeypatch):
    truth = _source(tmp_path, "nr_pusch_joint")
    request = _spec("nr_pusch_joint", _AWGN)
    with monkeypatch.context() as m:
        m.setattr("sionna_measurement_sim.app.observe.publish_obs", lambda path, data: data)
        data = observe(request, truth.directory, tmp_path / "fixture")
    crop = _rows(data, [1])
    crop.recipe["selected_observation_ids"] = [1]
    obs = publish_obs(tmp_path / "selected", crop)
    with h5py.File(obs.directory / "obs.h5") as h:
        assert h["members/link_id"].shape == (1, 2)
        for name in ("noise_variance", "receiver_noise_variance", "decoder_n0"):
            key = "status/" + name
            assert h[key].shape == (1,)
            np.testing.assert_array_equal(h[key][:], data.fields[key][[1]])

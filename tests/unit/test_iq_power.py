"""Physical power checks against V3 waveform synthesis, without RT or a GPU."""

import numpy as np
import pytest

from sionna_measurement_sim.config.stages import ThermalNoise, parse_observation
from sionna_measurement_sim.domain.iq_power import clip_amplitude
from sionna_measurement_sim.domain.noise import thermal_levels
from sionna_measurement_sim.phy.he_ltf import ACTIVE_BINS, field_iq, he_frame
from sionna_measurement_sim.phy.iq_effects import IQEffectStream
from sionna_measurement_sim.phy.receive_chain import convolve

_NR = ("nr_srs", "nr_srs_joint", "nr_pusch", "nr_pusch_joint")


def _samples(spec, tx, bins):
    b = np.ones((1, 1, tx.shape[1], 1), complex)
    cir = b, np.zeros(b.shape), np.ones(b.shape, bool)
    _, signal = convolve(spec, tx, cir, np.asarray(bins))
    assert signal["first_sample"] == 0
    return signal["rx_samples"]


@pytest.mark.parametrize("protocol", _NR)
@pytest.mark.parametrize("n, factor", [(64, 1), (96, 2), (256, 4)])
def test_nr_two_unit_tones_share_one_receiver_peak_limit(protocol, n, factor):
    # One mW per tone. Joint versions place them on separate transmitters.
    joint = protocol.endswith("_joint")
    spec = parse_observation(
        dict(
            protocol=protocol,
            num_prb=4,
            spacing_hz=30000,
            iq=dict(fft_size=n, cp_length=0, oversampling=factor),
            **({"groups": [[8, 3]]} if joint else {}),
        )
    )
    tx = (np.eye(2) if joint else np.ones((1, 2)))[None, :, None, :]
    phase = (3 - 4j) / 5
    samples = _samples(spec, tx * phase, [-1, 1])
    rate = n * factor * spec.spacing_hz
    physical = 2 * np.cos(2 * np.pi * np.arange(n * factor) / (n * factor))
    np.testing.assert_allclose(np.sqrt(n) * samples[0, 0], phase * physical, atol=2e-14)
    assert n * np.mean(abs(samples) ** 2) == pytest.approx(2)
    amp = clip_amplitude(protocol, n, 0)
    stream = IQEffectStream(kind="clip", amplitude=amp, first_sample=0, sample_rate_hz=rate)
    clipped = np.concatenate(
        [stream.apply(samples[..., :7]), stream.apply(samples[..., 7:])], axis=-1
    )
    np.testing.assert_allclose(
        np.sqrt(n) * clipped[0, 0], phase * np.clip(physical, -1, 1), atol=2e-14
    )


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_he_physical_voltage_matches_full_ltf(factor):
    spec = parse_observation(
        dict(protocol="wifi_he_su", iq=dict(fft_size=256, cp_length=64, oversampling=factor))
    )
    raw = _samples(spec, he_frame(0).transmit, ACTIVE_BINS)[0, 0]
    np.testing.assert_allclose(raw[::factor], field_iq(), atol=2e-14)
    assert np.mean(abs(raw[64 * factor :]) ** 2) == pytest.approx(1)
    amp = clip_amplitude(spec.protocol, 256, 0)
    assert amp == 1 and np.max(abs(raw)) > amp


@pytest.mark.parametrize(
    "protocol,n,df", [("nr_srs", 64, 30000), ("nr_pusch", 512, 15000), ("wifi_he_su", 256, 78125)]
)
@pytest.mark.parametrize("factor", [1, 2, 4])
def test_thermal_noise_total_bandwidth_gives_equivalent_rms_amplitude(protocol, n, df, factor):
    # Match the *mean* white noise power to the clip level, not its random peaks.
    levels = thermal_levels(ThermalNoise(kind="thermal_noise"), df, protocol)
    sample_rate = n * factor * df
    total_mw = 1.380649e-23 * 290 * 1000 * sample_rate
    amp = clip_amplitude(protocol, n, 10 * np.log10(total_mw))
    assert amp**2 == pytest.approx(factor * levels["thermal_grid_variance"], rel=1e-12, abs=0)


@pytest.mark.parametrize("protocol,n,scale", [("nr_pusch", 65536, 256), ("wifi_he_su", 256, 1)])
@pytest.mark.parametrize("dbm", [-200, -21.5, 200])
def test_power_range(protocol, n, scale, dbm):
    a = clip_amplitude(protocol, np.int64(n), np.float64(dbm))
    assert a * scale == pytest.approx(10 ** (dbm / 20), rel=1e-14, abs=0)


@pytest.mark.parametrize("bad", [True, "0", np.nan, np.inf, -np.inf, -200.1, 200.1])
def test_invalid_power(bad):
    with pytest.raises(ValueError, match="peak_power_dbm"):
        clip_amplitude("nr_srs", 64, bad)


@pytest.mark.parametrize("bad", [False, 1.5, 0, -1, 65537])
def test_invalid_base_fft(bad):
    with pytest.raises(ValueError, match="fft_size"):
        clip_amplitude("nr_srs", bad, 0)


def test_unsupported_grid_and_oversampled_he_size():
    with pytest.raises(ValueError, match="protocol"):
        clip_amplitude("nr_custom", 64, 0)
    with pytest.raises(ValueError, match="256"):
        clip_amplitude("wifi_he_su", 512, 0)

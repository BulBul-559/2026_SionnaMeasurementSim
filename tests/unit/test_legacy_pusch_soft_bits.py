"""Legacy NR PUSCH must not turn singular decoder inputs into a valid all-zero TB."""

import numpy as np
import pytest
import torch

from sionna_measurement_sim.config.schema import CarrierConfig, PHYConfig
from sionna_measurement_sim.domain.link import LinkConfig
from sionna_measurement_sim.phy.impairments import ImpairmentConfig
from sionna_measurement_sim.phy.nr_pusch_observation import _decode_pusch, run_nr_pusch_observation


def _noiseless(channels, *, perfect=False, policy="mark_invalid", joint=False):
    # One zero-delay path. In MU mode the columns are distinct single-antenna UEs.
    h = np.asarray(channels, dtype=np.complex64)
    layers = 1 if joint else h.shape[-1]
    phy = PHYConfig(
        num_prb=4,
        num_layers=layers,
        num_antenna_ports=layers,
        perfect_csi=perfect,
        receiver_failure_policy=policy,
        mimo_mode="mu_mimo" if joint else "su_mimo",
        su_mimo_link_batch_size=len(h),
    )
    object.__setattr__(
        phy, "impairment_config", ImpairmentConfig(random_seed=61, awgn_enabled=False)
    )
    gains = h[0].T[None, :, None, :, None, None] if joint else h[None, :, None, :, :, None]
    return run_nr_pusch_observation(
        gains, np.zeros(gains.shape, np.float32), LinkConfig(), phy, CarrierConfig()
    )


@pytest.mark.parametrize("perfect", [False, True])
@pytest.mark.parametrize("layers", [1, 2])
def test_noiseless_legacy_decodes_original_bits_without_adding_noise(perfect, layers):
    result = _noiseless([np.eye(layers)], perfect=perfect, policy="fail_fast")
    ev = result["evaluation"]
    assert ev.num_blocks == 1 and ev.num_bits > 0
    assert ev.ber == ev.bler == 0
    grids = result["waveform_grids"]
    np.testing.assert_array_equal(grids["noise_variance"], 0)
    np.testing.assert_array_equal(grids["rx_grid"], grids["rx_grid_clean"])
    np.testing.assert_allclose(result["cfr_est"], result["cfr_clean_ref"], atol=1e-6)


@pytest.mark.parametrize("perfect", [False, True])
def test_erasure_cannot_pass_crc_or_drop_other_su_records(perfect):
    eye = np.eye(2)
    erased = np.diag([1, 0])
    result = _noiseless([eye, erased, eye * 1e-9], perfect=perfect)
    assert result["batching_stats"]["effective_batch_size"] == 3
    assert result["batching_stats"]["num_batch_fallbacks"] == 0
    obs, ev = result["observation"], result["evaluation"]
    assert obs.estimation_success.all()
    np.testing.assert_array_equal(obs.decode_completed.ravel(), [True, False, True])
    np.testing.assert_array_equal(obs.valid_mask, obs.decode_completed)
    assert np.isnan(ev.nmse_db.ravel()[1])
    assert ev.num_blocks == 2 and ev.ber == ev.bler == 0
    # Verify that the original gain was retained by the exported estimate.
    np.testing.assert_allclose(obs.cfr_est, result["cfr_clean_ref"], rtol=1e-5, atol=1e-14)


def test_empty_grid_and_erased_layer_are_separate_from_crc_failures():
    for channel in (np.zeros((1, 1)), np.diag([1, 0])):
        result = _noiseless([channel])
        assert not result["observation"].decode_completed.any()
        ev = result["evaluation"]
        assert ev.num_bits == ev.num_blocks == 0
        assert np.isnan(ev.ber) and np.isnan(ev.bler)
    with pytest.raises(FloatingPointError, match="soft information"):
        _noiseless([np.diag([1, 0])], policy="fail_fast")


def test_blocked_link_is_unavailable_even_under_fail_fast():
    result = _noiseless([np.eye(1), np.zeros((1, 1))], policy="fail_fast")
    np.testing.assert_array_equal(result["observation"].decode_completed.ravel(), [True, False])
    assert result["evaluation"].num_blocks == 1
    assert result["ber"] == result["bler"] == 0


def test_joint_mu_erasure_does_not_fabricate_member_crcs():
    clean = _noiseless([np.eye(2)], joint=True)
    assert clean["evaluation"].num_blocks == 2
    assert clean["ber"] == clean["bler"] == 0
    lost = _noiseless([np.diag([1, 0])], joint=True)
    assert not lost["observation"].decode_completed.any()
    assert lost["evaluation"].num_blocks == 0


@pytest.mark.parametrize("bad", ["bits", "crc_shape", "crc_type"])
def test_legacy_decoder_contract(bad):
    def invalid(y, no):
        bits = torch.full((1, 1, 16), 2 if bad == "bits" else 0)
        crc = torch.ones((1, 2) if bad == "crc_shape" else (1, 1), dtype=torch.bool)
        return bits, crc.float() if bad == "crc_type" else crc

    with pytest.raises(ValueError, match="decoder result"):
        _decode_pusch(
            torch.ones((1, 1, 1, 14, 48), dtype=torch.complex64),
            torch.tensor(0.0),
            invalid,
            None,
            (1, 1, 16),
        )

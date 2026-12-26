"""Independent CPU PUSCH TX, receive and optional bit scoring."""

from dataclasses import replace

import numpy as np
import pytest

from sionna_measurement_sim.phy import pusch_receiver as nr


@pytest.mark.parametrize(
    "config",
    [
        nr.PUSCHConfig(),
        nr.PUSCHConfig(tx_power_dbm=23.0, dmrs_config_type=2),
        nr.PUSCHConfig(num_cdm_groups_without_data=1, dmrs_additional_position=0),
    ],
)
def test_static_slot_noiseless_is_bit_exact(config):
    tx, ref = nr.generate_tx(3, config, seed=100)
    assert tx.shape == (3, 1, 14, 48) and tx.dtype == np.complex64
    assert ref.pilots.shape == (1, 14, 48) and ref.pilots.dtype == np.complex64
    mask = np.abs(ref.pilots[0]) > 0
    expected = ref.pilots[0, mask] * ref.tx_scale * ref.dmrs_scale
    np.testing.assert_allclose(abs(ref.pilots[0, mask]), 1, atol=1e-7)
    np.testing.assert_allclose(tx[0, 0, mask], expected, rtol=1e-6)
    np.testing.assert_array_equal(ref.measured, mask.any(axis=0))
    np.testing.assert_array_equal(tx[0, 0] != 0, ref.active)
    assert np.all(ref.measured.astype(int) + ref.interpolated + ref.extrapolated == 1)

    h = np.array([1, 0.3 + 0.8j, 1e-9j], dtype=np.complex64).reshape(-1, 1, 1, 1)
    result = nr.receive(tx * h, ref, 0.0)
    assert np.all(result.valid_mask & result.crc_ok)
    assert np.all(result.failure_code == 0)
    assert np.all(result.decoder_n0 > 0)  # solver only, no samples added
    np.testing.assert_allclose(result.cfr_est / h, 1, atol=2e-6)
    np.testing.assert_array_equal(result.decoded_bits, nr.payload_bits(3, config, seed=100))


def test_public_reference_independent_of_payload_and_noisy_decoder(monkeypatch):
    config = nr.PUSCHConfig()
    tx, ref = nr.generate_tx(2, config, seed=[4, 5])
    other, public = nr.generate_tx(2, config, seed=[7, 8])
    assert not np.array_equal(tx, other)
    assert "seed" not in vars(ref) and "bits" not in vars(ref)
    for key in vars(ref):
        np.testing.assert_array_equal(getattr(ref, key), getattr(public, key))
    bits = nr.payload_bits(2, config, seed=[4, 5])
    noise = np.array([0, 1.0e-3])
    rng = np.random.default_rng(9)
    draw = rng.normal(size=tx.shape) + 1j * rng.normal(size=tx.shape)
    rx = tx + draw * np.sqrt(noise[:, None, None, None] / 2)
    monkeypatch.setattr(nr, "draw_bits", lambda *args: pytest.fail("payload access"))
    result = nr.receive(rx.astype(np.complex64), public, noise)
    assert result.crc_ok.all()
    assert result.decoder_n0[1] == pytest.approx(noise[1])
    np.testing.assert_array_equal(result.decoded_bits, bits)
    assert np.any(abs(result.cfr_est[1] - 1) > 0.001)
    mask = abs(ref.pilots[0]) > 0
    for k in np.flatnonzero(ref.measured):
        y = rx[1, 0, mask[:, k], k]
        x = tx[1, 0, mask[:, k], k]
        assert result.cfr_est[1, 0, 0, k] == pytest.approx(np.mean(y / x), abs=1e-6)


def test_rebatch_and_reorder_by_stable_seed():
    config = nr.PUSCHConfig()
    seeds = [2**70, 9, 1, 7, 9]
    tx, ref = nr.generate_tx(len(seeds), config, seed=seeds)
    full = nr.receive(tx, ref, 0)
    for order in ([3, 2, 4], [0, 1]):
        keys = [seeds[i] for i in order]
        part, ref_part = nr.generate_tx(len(order), config, seed=keys)
        np.testing.assert_array_equal(tx[order], part)
        np.testing.assert_array_equal(
            nr.payload_bits(len(order), config, seed=keys), full.decoded_bits[order]
        )
        out = nr.receive(part, ref_part, 0)
        np.testing.assert_array_equal(full.decoded_bits[order], out.decoded_bits)
        np.testing.assert_array_equal(full.cfr_est[order], out.cfr_est)
    with pytest.raises(ValueError, match="per record"):
        nr.payload_bits(2, config, seed=[1])


def _fail(*args, **kwargs):
    raise RuntimeError("injected")


@pytest.mark.parametrize("stage", ["ls", "decoder"])
def test_exception_is_local_and_never_recovers_csi_from_truth(stage, monkeypatch):
    config = nr.PUSCHConfig()
    tx, ref = nr.generate_tx(2, config, seed=8)
    if stage == "ls":
        monkeypatch.setattr(nr._StaticDMRS, "estimate", _fail)
    else:
        monkeypatch.setattr(nr, "_decoder", lambda *args: _fail)
    result = nr.receive(tx, ref, 0)
    assert not result.valid_mask.any()
    assert not result.decode_completed.any()
    assert not result.crc_ok.any()
    assert np.all(result.decoded_bits == 255)
    if stage == "ls":
        assert not result.estimation_success.any()
        assert np.isnan(result.cfr_est).all()
        assert np.all(result.failure_code == 1)
    else:
        assert result.estimation_success.all()
        np.testing.assert_allclose(result.cfr_est, 1, atol=1e-6)
        assert np.all(result.failure_code == 2)


def test_unusable_pilots_do_not_reuse_previous_record():
    tx, ref = nr.generate_tx(4, nr.PUSCHConfig(), seed=0)
    tx[1, 0, np.abs(ref.pilots[0]) > 0] = 0
    tx[2, 0, 0, 0] = np.nan
    result = nr.receive(tx, ref, 0)
    np.testing.assert_array_equal(result.failure_code, [0, 1, 1, 0])
    assert np.isnan(result.cfr_est[[1, 2]]).all()
    assert np.all(result.decoded_bits[[1, 2]] == 255)


def test_bad_grid_reference_and_noise_refused():
    tx, ref = nr.generate_tx(2, nr.PUSCHConfig(), seed=11)
    with pytest.raises(ValueError, match="grid"):
        nr.receive(tx[:, :, :, :-1], ref, 0)
    with pytest.raises(ValueError, match="reference"):
        nr.receive(tx, replace(ref, dmrs_scale=99), 0)
    for invalid in (-1, [np.nan, 0], [1, 2, 3]):
        with pytest.raises(ValueError, match="n0"):
            nr.receive(tx, ref, invalid)


def test_crc_failure_does_not_discard_ls(monkeypatch):
    import torch

    tx, ref = nr.generate_tx(1, nr.PUSCHConfig(), seed=17)

    def bad_crc(y, no):
        return torch.zeros((1, 1, ref.tb_size)), torch.tensor([[False]])

    monkeypatch.setattr(nr, "_decoder", lambda *args: bad_crc)
    result = nr.receive(tx, ref, 0.0)
    assert result.estimation_success.item()
    assert result.decode_completed.item()
    assert not result.crc_ok.item()
    assert result.failure_code.item() == 3
    np.testing.assert_allclose(result.cfr_est, 1.0, atol=1e-6)

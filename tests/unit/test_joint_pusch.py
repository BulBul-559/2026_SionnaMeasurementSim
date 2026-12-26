"""CPU integration tests for two independent PUSCH payloads in a shared slot."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from sionna_measurement_sim.domain.payload import draw_bits
from sionna_measurement_sim.phy import joint_pusch as joint
from sionna_measurement_sim.phy.pusch_receiver import PUSCHConfig

_SEEDS = np.array([[2**63 + 11, 12], [13, 14], [15, 16], [17, 18]], np.uint64)
_H = np.array([[1 + 0.2j, 0.25 - 0.3j], [0.15 + 0.27j, 0.9 + 0.4j]])


@pytest.fixture(scope="module")
def slot():
    return joint.generate_tx(len(_SEEDS), PUSCHConfig(tx_power_dbm=-5), seed=_SEEDS)


def _payload(ref):
    return np.stack([draw_bits(len(_SEEDS), ref.tb_size, _SEEDS[:, u]) for u in range(2)], axis=1)


def test_joint_public_dmrs_and_reordering(slot):
    tx, ref = slot
    assert tx.shape == (4, 2, 14, 48) and tx.dtype == np.complex64
    assert ref.pilots.shape == (2, 14, 48)
    assert ref.dmrs_ports == (0, 2) and ref.rnti == (1, 2)
    assert ref.active.shape == (14, 48) and ref.active.all()
    assert not ({"bits", "seed", "tx", "cfr", "payload"} & vars(ref).keys())
    assert ref.measured.shape == ref.interpolated.shape == ref.extrapolated.shape == (2, 48)
    for user in range(2):
        mask = ref.pilots[user] != 0
        np.testing.assert_array_equal(np.flatnonzero(mask.any(axis=1)), [2, 11])
        np.testing.assert_array_equal(np.flatnonzero(ref.measured[user]), np.arange(user, 48, 2))
        assert np.all(tx[:, 1 - user, mask] == 0)
        expected = ref.pilots[user, mask] * np.sqrt(2) * 10 ** (-5 / 20)
        np.testing.assert_allclose(tx[:, user, mask], np.tile(expected, (4, 1)), atol=1e-7)
        np.testing.assert_array_equal(
            np.flatnonzero(ref.extrapolated[user]), [47 if not user else 0]
        )
    assert np.all(ref.measured.astype(int) + ref.interpolated + ref.extrapolated == 1)
    selection = [3, 0]
    permuted, _ = joint.generate_tx(2, ref.config, seed=_SEEDS[selection].tolist())
    np.testing.assert_array_equal(permuted, tx[selection])


def test_joint_ls_and_independent_crc_per_user(slot):
    tx, ref = slot
    # Corrupt only UE 1 on the second frame, keeping both sets of pilots intact.
    changed = tx.copy()
    data = ~np.any(ref.pilots != 0, axis=(0, 2))
    rng = np.random.default_rng(109)
    shape = changed[1, 1, data].shape
    changed[1, 1, data] = (
        ref.tx_scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * 0.7
    )
    changed[2, 1, ref.pilots[1] != 0] = 0
    rx = np.einsum("ru,fusk->frsk", _H, changed)
    rx[3] = tx[3]  # Exact zero cross-gains are valid in the next frame.
    result = joint.receive(rx, ref, np.array([0.0, 0.0, 0.0, 1e-4]))
    assert result.cfr_est.shape == (4, 2, 2, 48)
    assert result.decoded_bits.shape == (4, 2, ref.tb_size)
    np.testing.assert_allclose(
        result.cfr_est[:2], np.broadcast_to(_H[..., None], (2, 2, 2, 48)), atol=2e-7
    )
    np.testing.assert_allclose(
        result.cfr_est[3], np.broadcast_to(np.eye(2)[..., None], (2, 2, 48)), atol=2e-7
    )
    assert np.all(np.isnan(result.cfr_est[2, :, 1]))
    assert np.all(np.isfinite(result.cfr_est[2, :, 0]))
    np.testing.assert_array_equal(result.estimation_success, [[1, 1], [1, 1], [1, 0], [1, 1]])
    np.testing.assert_array_equal(result.decode_completed, [[1, 1], [1, 1], [0, 0], [1, 1]])
    np.testing.assert_array_equal(result.valid_mask, result.decode_completed)
    np.testing.assert_array_equal(result.crc_ok, [[1, 1], [1, 0], [0, 0], [1, 1]])
    np.testing.assert_array_equal(result.failure_code, [[0, 0], [0, 3], [2, 1], [0, 0]])
    assert result.decoder_n0.shape == (4,)
    assert result.decoder_n0[0] > 0 and np.isnan(result.decoder_n0[2])
    assert result.decoder_n0[3] == 1e-4
    expected = _payload(ref)
    passed = result.crc_ok
    np.testing.assert_array_equal(result.decoded_bits[passed], expected[passed])
    assert np.any(result.decoded_bits[1, 1] != expected[1, 1])
    assert np.all(result.decoded_bits[2] == 255)


def test_joint_frequency_interpolation_and_decoder_fault(slot, monkeypatch):
    tx, ref = slot
    bins = np.arange(48)
    h = _H[..., None] * (1 + bins * 0.01j)
    rx = np.einsum("ruk,fusk->frsk", h, tx)
    rx[0] = 0
    rx[1, 0, 0, 0] = np.nan  # Damaged data RE. Both sets of pilots remain intact.

    def broken(*_):
        raise RuntimeError("injected receiver failure")

    monkeypatch.setattr(joint, "_decoder", lambda *_: broken)
    result = joint.receive(rx, ref, np.zeros(len(tx)))
    assert not result.decode_completed.any() and not result.crc_ok.any()
    assert (result.decoded_bits == 255).all()
    np.testing.assert_array_equal(result.failure_code, [[1, 1], [2, 2], [2, 2], [2, 2]])
    assert np.isnan(result.cfr_est[0]).all()
    # Edge extrapolation holds the nearest pilot tone constant.
    h[:, 0, -1] = h[:, 0, -2]
    h[:, 1, 0] = h[:, 1, 1]
    np.testing.assert_allclose(result.cfr_est[1:], np.broadcast_to(h, (3, 2, 2, 48)), atol=2e-7)


def test_joint_bad_decoder_bits_isolate_one_member(slot, monkeypatch):
    tx, ref = slot
    bits = torch.zeros((1, 2, ref.tb_size))
    bits[0, 0, 5] = torch.nan
    status = torch.ones((1, 2), dtype=torch.bool)
    monkeypatch.setattr(joint, "_decoder", lambda *_: lambda *_: (bits, status))
    result = joint.receive(tx[:1], ref, np.zeros(1))
    np.testing.assert_array_equal(result.failure_code, [[2, 0]])
    np.testing.assert_array_equal(result.crc_ok, [[False, True]])
    assert np.all(result.decoded_bits[0, 0] == 255)
    assert np.all(result.decoded_bits[0, 1] == 0)


def test_joint_contract_rejects_bad_layout_seeds_rx_and_noise(slot):
    tx, ref = slot
    for seed in (1, [1, 2], [[2, -1]], [[1.5, 2]]):
        with pytest.raises(ValueError, match="seed"):
            joint.generate_tx(1, ref.config, seed=seed)
    with pytest.raises(ValueError, match="CDM"):
        joint.generate_tx(1, PUSCHConfig(num_cdm_groups_without_data=1), seed=[[1, 2]])
    with pytest.raises(ValueError, match="reference"):
        joint.receive(tx, replace(ref, pilots=ref.pilots[::-1]), np.zeros(4))
    for rx in (tx.real, tx[:, :1], tx[:, :, :12], tx[:0]):
        with pytest.raises(ValueError, match="complex RX"):
            joint.receive(rx, ref, np.zeros(4))
    for noise in (np.zeros((4, 2)), 0, [-1] * 4, [np.nan] * 4, [1j] * 4):
        with pytest.raises(ValueError, match="variance"):
            joint.receive(tx, ref, noise)

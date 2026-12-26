"""One transport block per UE, one effective channel per layer."""

from dataclasses import replace

import numpy as np
import pytest

from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.payload import draw_bits
from sionna_measurement_sim.domain.precoding import effective_channel, validate_precoder
from sionna_measurement_sim.phy.mimo_pusch import generate_tx, receive
from sionna_measurement_sim.phy.pusch_receiver import PUSCHConfig
from sionna_measurement_sim.phy.receive_chain import dmrs_noise_variance


@pytest.mark.parametrize(
    ("ports", "layers", "tpmi"),
    [(2, 1, 0), (2, 2, 0), (2, 2, 2), (4, 1, 27), (4, 2, 21), (4, 3, 6), (4, 4, 4)],
)
def test_independent_flat_channel(ports, layers, tpmi):
    order = tuple(reversed(range(ports)))
    tx, ref = generate_tx(
        1,
        PUSCHConfig(tx_power_dbm=7),
        seed=54,
        tx_ports=ports,
        layers=layers,
        tpmi=tpmi,
        port_order=order,
    )
    assert tx.shape == (1, ports, 14, 48)
    assert np.linalg.norm(ref.precoder) == pytest.approx(1)
    sent = np.einsum("tl,lsf->tsf", ref.precoder, ref.pilots) * ref.tx_scale * ref.dmrs_scale
    active = np.any(ref.pilots != 0, axis=0)
    np.testing.assert_allclose(tx[0][:, active], sent[:, active], atol=6e-7)
    h = (np.eye(ports) + 0.15j * np.roll(np.eye(ports), 1, axis=1)) * 1e-5
    rx = np.einsum("rt,ntsf->nrsf", h, tx)
    power = dmrs_noise_variance(rx, ref.noise_pilots)
    np.testing.assert_allclose(power, 0, atol=1e-22)
    result = receive(rx, ref, power)
    assert result.estimation_success.all() and result.crc_ok.all()
    np.testing.assert_array_equal(result.decoded_bits, draw_bits(1, ref.tb_size, 54))
    expected = np.repeat((h @ ref.precoder)[..., None], 48, axis=-1)
    np.testing.assert_allclose(result.cfr_est[0], expected, rtol=5e-6, atol=1e-11)
    assert np.all(np.sum([ref.measured, ref.interpolated, ref.extrapolated], axis=0) == 1)


@pytest.mark.parametrize(
    ("tx", "layers", "tpmi", "order"),
    [
        (2, 2, 3, None),
        (4, 2, 22, None),
        (4, 4, 5, None),
        (2, 3, 0, None),
        (4, 1, 0, [1, 0, 0, 3]),
        (2, 2, 1, [False, 1]),
        (2, 2, 1, [1]),
    ],
)
def test_reject_unknown_codebooks_and_ambiguous_permutations(tx, layers, tpmi, order):
    with pytest.raises(ValueError):
        parse_observation(
            dict(
                protocol="nr_pusch_mimo",
                tx_ports=tx,
                layers=layers,
                tpmi=tpmi,
                port_order=order,
                num_prb=4,
            )
        )


def test_erase_dmrs_and_reject_mutated_precoder():
    tx, ref = generate_tx(2, PUSCHConfig(), seed=12, tx_ports=2, layers=2, tpmi=1)
    tx[1][:, np.any(ref.pilots != 0, axis=0)] = 0
    r = receive(tx, ref, 0)
    assert r.estimation_success.tolist() == [True, False]
    assert np.isnan(r.cfr_est[1]).all() and (r.decoded_bits[1] == 255).all()
    with pytest.raises(ValueError, match="reference"):
        receive(tx, replace(ref, precoder=-ref.precoder), 0)
    with pytest.raises(ValueError, match="rx"):
        receive(tx[:, :1], ref, 0)
    with pytest.raises(ValueError, match="axes"):
        effective_channel(tx, ref.precoder)
    with pytest.raises(ValueError, match="precoder"):
        validate_precoder(np.full((2, 2), 0.5 + 0j), 2)


def test_weak_rank_is_diagnostic_only_and_noise_remains_in_rx_units():
    tx, ref = generate_tx(1, PUSCHConfig(), seed=19, tx_ports=4, layers=3, tpmi=0)
    rx = np.repeat(tx.sum(axis=1, keepdims=True), 4, axis=1)
    result = receive(rx, ref, 0)
    assert result.estimation_success.all()
    assert np.linalg.matrix_rank(result.cfr_est[0, :, :, 0]) == 1
    rng = np.random.default_rng(81)
    shape = (512, *rx.shape[1:])
    y = rx + 0.1 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    assert dmrs_noise_variance(y, ref.noise_pilots).mean() == pytest.approx(0.02, rel=0.02)

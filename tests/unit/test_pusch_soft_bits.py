"""Silence and nonfinite detector inputs must not become a passing all-zero CRC."""

import numpy as np
import pytest
import torch

from sionna_measurement_sim.phy.mimo_pusch import generate_tx, receive
from sionna_measurement_sim.phy.pusch_receiver import PUSCHConfig, _check_llrs


@pytest.mark.parametrize("layers", [2, 3, 4])
def test_erased_layers_do_not_pass_crc(layers):
    tx, ref = generate_tx(2, PUSCHConfig(), seed=61, tx_ports=4, layers=layers, tpmi=0)
    tx[0, 1:] = 0
    result = receive(tx, ref, 0)
    assert result.estimation_success.tolist() == [True, True]
    assert result.failure_code.tolist() == [2, 0]
    assert result.crc_ok.tolist() == result.decode_completed.tolist() == [False, True]
    assert (result.decoded_bits[0] == 255).all()
    assert np.all(np.isfinite(result.cfr_est))


@pytest.mark.parametrize("value", [0.0, float("inf"), float("nan")])
def test_guard_checks_every_member(value):
    llr = torch.ones((1, 2, 12))
    llr[0, 1, :] = value
    with pytest.raises(FloatingPointError):
        _check_llrs(None, (llr,))


def test_power_cannot_silently_underflow():
    with pytest.raises(ValueError, match="tx_power"):
        generate_tx(1, PUSCHConfig(tx_power_dbm=-1e4), seed=1, tx_ports=2, layers=2, tpmi=0)

"""Time-spreading needs every active port on the same tones throughout the code."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_nr_srs_observation import _phy_config

from sionna_measurement_sim.config.schema import SRSConfig
from sionna_measurement_sim.config.stages import ObservationSpec
from sionna_measurement_sim.domain.link import LinkConfig
from sionna_measurement_sim.phy import nr_srs_resources
from sionna_measurement_sim.phy.impairments import ImpairmentConfig
from sionna_measurement_sim.phy.nr_srs_observation import run_nr_srs_observation
from sionna_measurement_sim.phy.srs_receiver import pilot_grid

_ERROR = "time codes require fixed antenna and frequency assignments"
_HOP = {"enabled": True, "frequency_offsets_prb": [0, 4]}


def _legacy(ports, settings):
    phy = _phy_config(
        num_prb=8,
        srs_config=SRSConfig.model_validate(settings),
        impairment_config=ImpairmentConfig(random_seed=1, awgn_enabled=False),
    )
    truth = np.ones((1, 1, 1, ports, 96), np.complex64)
    result = run_nr_srs_observation(truth, LinkConfig(), phy, SimpleNamespace(num_subcarriers=96))
    return result["observation"].cfr_est


def _v3(ports, settings):
    spec = ObservationSpec(protocol="nr_srs", num_prb=8, spacing_hz=30000, srs=settings)
    return pilot_grid(spec, ports)


@pytest.mark.parametrize("run", [_legacy, _v3])
@pytest.mark.parametrize(
    "changes",
    [
        {"hopping": _HOP},
        {"hopping": {"enabled": True, "bandwidth_num_prb": [4, 2]}},
        {"ports": {"mapping": "antenna_switching", "port_tx_ant_map": [[0, 1], [1, 0]]}},
    ],
)
def test_time_codes_reject_partial_or_reassigned_symbols_before_synthesis(
    monkeypatch, run, changes
):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid allocation reached pilot generation")

    monkeypatch.setattr(nr_srs_resources, "_build_pilot_symbols", forbidden)
    with pytest.raises(ValueError, match=_ERROR):
        run(2, dict(cyclic_shift_multiplexing="time", bwp_num_prb=4, **changes))


@pytest.mark.parametrize(
    ("ports", "offsets"),
    [(1, [0, 4]), (2, [0, 0])],
)
def test_no_interference_on_one_port_or_stationary_schedule(ports, offsets):
    settings = dict(
        cyclic_shift_multiplexing="time",
        bwp_num_prb=4,
        hopping={"enabled": True, "frequency_offsets_prb": offsets},
    )
    np.testing.assert_allclose(_legacy(ports, settings), 1, atol=2e-6)
    with pytest.raises(ValueError, match=_ERROR):
        _v3(ports, settings)


def test_cyclic_shifts_still_allow_hopping():
    settings = dict(cyclic_shift_multiplexing="cyclic_shift", bwp_num_prb=4, hopping=_HOP)
    np.testing.assert_allclose(_legacy(2, settings), 1, atol=2e-6)
    plan, _, _ = _v3(2, settings)
    assert plan.prb_start_per_symbol.tolist() == [0, 4]

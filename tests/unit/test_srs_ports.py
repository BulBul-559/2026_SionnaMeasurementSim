"""Offline SRS checks use a noiseless physical channel independent of the estimator."""

import numpy as np
import pytest

from sionna_measurement_sim.config.stages import ObservationSpec
from sionna_measurement_sim.phy import nr_srs_resources
from sionna_measurement_sim.phy.offline_grid import srs_frame
from sionna_measurement_sim.phy.srs_receiver import pilot_grid


def _spec(prbs=1, comb=4, **kwargs):
    return ObservationSpec(
        protocol="nr_srs",
        num_prb=prbs,
        spacing_hz=30_000,
        interpolation="none",
        srs={"comb_size": comb, **kwargs},
    )


def _estimate(frame, channel):
    # The receive grid sums over physical antennas. Only score measured tones.
    rx = np.einsum("tsf,tf->sf", frame.transmit[0], channel)[None, None]
    result = frame.receive(rx, np.zeros(1))
    assert result.success.tolist() == [True]
    measured = result.masks["measured"]
    assert measured.any()
    assert np.isnan(result.estimate[0, 0][~measured]).all()
    return result.estimate[0, 0][measured], channel[measured]


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, [0, 4]),
        ({"comb_offset": 3, "cyclic_shift_indices": [1, 5]}, [1, 5]),
        ({"cyclic_shift_multiplexing": "time", "cyclic_shift_indices": [0, 6]}, [0, 6]),
        ({"prbs": 2}, [0, 6]),
        ({"prbs": 2, "hopping": {"enabled": True, "bandwidth_num_prb": [2, 1]}}, [0, 4]),
    ],
)
def test_short_comb_recovers_both_unit_channels(settings, expected):
    spec = _spec(**settings)
    plan, _, _ = pilot_grid(spec, 2)
    assert plan.cyclic_shift_indices.tolist() == expected
    frame = srs_frame(spec, 2)
    got, truth = _estimate(frame, np.ones((2, 12 * spec.num_prb), np.complex64))
    np.testing.assert_allclose(got, truth, atol=2e-6)


@pytest.mark.parametrize(
    ("antennas", "settings", "message"),
    [
        (4, {}, "symbol 12 with 3 REs"),
        (2, {"cyclic_shift_indices": [0, 6]}, "symbol 12 with 3 REs"),
        (
            2,
            {
                "prbs": 2,
                "cyclic_shift_indices": [0, 6],
                "hopping": {"enabled": True, "bandwidth_num_prb": [2, 1]},
            },
            "symbol 13 with 3 REs",
        ),
        (2, {"ports": {"port_tx_ant_map": [[0, 1], [1, 0]]}}, "antenna_switching"),
        (2, {"ports": {"port_tx_ant_map": [[0, -1], [1, 1]]}}, "antenna_switching"),
        (2, {"ports": {"port_tx_ant_map": [[1, 1], [1, 1]]}}, "distinct antenna"),
        (2, {"ports": {"port_tx_ant_map": [[0], [1]]}}, "shape"),
        (2, {"ports": {"port_tx_ant_map": [[2, 2]]}}, "missing TX antenna"),
        (
            2,
            {"ports": {"mapping": "antenna_switching", "port_tx_ant_map": [[0, -1], [1, -1]]}},
            "symbol 13 needs an active port",
        ),
    ],
)
def test_configuration_error_precedes_pilot_synthesis(monkeypatch, antennas, settings, message):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid plan reached pilot generation")

    monkeypatch.setattr(nr_srs_resources, "_build_pilot_symbols", forbidden)
    with pytest.raises(ValueError, match=message):
        srs_frame(_spec(**settings), antennas)


@pytest.mark.parametrize(
    ("mapping", "table"),
    [
        ("one_to_one", [[1, 1], [0, 0]]),
        ("one_to_one", [[1, 1]]),
        ("antenna_switching", [[1, 0], [0, 1]]),
    ],
)
def test_explicit_mapping_controls_transmit_grid_and_physical_cfr(mapping, table):
    spec = _spec(ports={"mapping": mapping, "port_tx_ant_map": table})
    frame = srs_frame(spec, 2)
    assert frame.port_map.tolist() == table
    for port, row in enumerate(table):
        for symbol, antenna in enumerate(row, start=12):
            np.testing.assert_allclose(
                frame.transmit[0, antenna, symbol], frame.pilots[port, symbol] * frame.scale[port]
            )
    if len(table) == 1:
        assert not frame.transmit[0, 0].any()
    channel = np.broadcast_to(np.array([1 + 2j, 2 - 1j])[:, None], (2, 12))
    got, truth = _estimate(frame, channel)
    np.testing.assert_allclose(got, truth, atol=2e-6)


def test_idle_ports_do_not_constrain_active_shifts_or_truncate_delays():
    spec = _spec(
        ports={"mapping": "antenna_switching", "port_tx_ant_map": [[0, -1], [-1, 1]]},
        cyclic_shift_indices=[0, 6],
    )
    frame = srs_frame(spec, 2)
    channel = np.exp(-2j * np.pi * np.arange(12) * np.array([[1], [2]]) / 12)
    got, truth = _estimate(frame, channel)
    np.testing.assert_allclose(got, truth, atol=2e-6)


def test_equal_width_symbols_have_independent_active_port_windows():
    spec = _spec(
        prbs=4,
        comb=2,
        ports={"mapping": "antenna_switching", "port_tx_ant_map": [[0, 2], [1, -1]]},
    )
    frame = srs_frame(spec, 3)
    # At M=24 and delta=6 the first symbol keeps bins 0..5. The second
    # symbol sounds only TX 2 and must keep bin 7 despite having the same M.
    channel = np.exp(-2j * np.pi * np.arange(48) * np.array([[5], [0], [7]]) / 48)
    got, truth = _estimate(frame, channel)
    np.testing.assert_allclose(got, truth, atol=1e-5)


@pytest.mark.parametrize("source", [0, 1])
@pytest.mark.parametrize(
    ("tap", "retained", "leaked"), [(5, 1, 0), (6, 0, 0), (7, 0, 0), (12, 0, 1)]
)
def test_cyclic_delay_window_limits_are_explicit(source, tap, retained, leaked):
    # M=24, shifts 0 and 6. The receiver keeps 0..5. A path delayed by
    # 12 bins is indistinguishable from the other port at delay zero.
    frame = srs_frame(_spec(prbs=4, comb=2), 2)
    channel = np.zeros((2, 48), dtype=np.complex64)
    channel[source] = np.exp(-2j * np.pi * np.arange(48) * tap / 48)
    got, _ = _estimate(frame, channel)
    response = got.reshape(2, 24)
    np.testing.assert_allclose(response[source], retained * channel[source, ::2], atol=1e-5)
    np.testing.assert_allclose(response[1 - source], leaked, atol=1e-5)


def test_explicit_shifts_only_need_alignment_for_simultaneous_ports():
    # There are three tones and four ports, but only two sound at once.
    spec = _spec(
        ports={
            "mapping": "antenna_switching",
            "port_tx_ant_map": [[0, -1], [1, -1], [-1, 2], [-1, 3]],
        },
        cyclic_shift_indices=[0, 4, 1, 5],
    )
    frame = srs_frame(spec, 4)
    channel = np.broadcast_to(np.arange(1, 5)[:, None], (4, 12))
    got, truth = _estimate(frame, channel)
    np.testing.assert_allclose(got, truth, atol=3e-6)

"""Boundaries of the opt-in NR type 1 short-sequence generator and receiver."""

import json

import numpy as np
import pytest

from sionna_measurement_sim.benchmark import srs_reference as ref
from sionna_measurement_sim.config.stages import ObservationSpec
from sionna_measurement_sim.phy.nr_srs_short import short_base
from sionna_measurement_sim.phy.offline_grid import srs_frame
from sionna_measurement_sim.phy.srs_receiver import pilot_grid

_CASES = json.loads(ref.REFERENCE.read_bytes())["cases"]


def _spec(prbs=4, **settings):
    return ObservationSpec(
        protocol="nr_srs",
        spacing_hz=30_000,
        num_prb=prbs,
        srs={"sequence_type": "nr_short", **settings},
    )


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_receive_actual_matlab_pilots_without_python_transmitter(case):
    spec = ref.sounding(case, "nr_short")
    frame = srs_frame(spec, 2)
    rows = np.asarray(case["rows"])
    k, sym = rows[:, :2].astype(int).T
    matlab = rows[:, 4::2] + 1j * rows[:, 5::2]
    channel = np.array([0.3 + 0.4j, -0.7j])
    received = np.zeros((1, 1, 14, spec.num_prb * 12), complex)
    received[0, 0, sym, k] = np.sqrt(10) * (matlab @ channel)
    decoded = frame.receive(received, np.zeros(1))
    assert decoded.success.tolist() == [True]
    for port in range(2):
        np.testing.assert_allclose(
            decoded.estimate[0, 0, port, k], channel[port], atol=1e-6, rtol=0
        )


@pytest.mark.parametrize(("comb", "length", "period"), [(2, 24, 8), (4, 12, 12)])
def test_all_groups_and_nonzero_wrapped_native_shifts(comb, length, period):
    table = np.stack([short_base(length, u) for u in range(30)])
    assert table.shape == (30, length)
    assert len(np.unique(table, axis=0)) == 30
    np.testing.assert_allclose(table**4, -1, rtol=0, atol=1e-14)
    for seq_id in (0, 29, 30, 65535):
        spec = _spec(
            comb_size=comb, sequence_id=seq_id, slot_number=3, slot_offset=3, start_symbol=4
        )
        plan, _, _ = pilot_grid(spec, 2)
        np.testing.assert_array_equal(plan.sequence_group_indices, [seq_id % 30] * 2)
        np.testing.assert_array_equal(plan.sequence_indices, [0, 0])
        np.testing.assert_array_equal(plan.zc_root_indices, [-1, -1])
        np.testing.assert_array_equal(plan.cyclic_shift_indices, [0, period // 2])
        for symbol in (4, 5):
            np.testing.assert_allclose(
                plan.pilot_symbols[0, symbol, ::comb], table[seq_id % 30], atol=1e-7
            )

    shifts = [period - 1, period // 2 - 1]
    plan, _, _ = pilot_grid(_spec(comb_size=comb, cyclic_shift_indices=shifts), 2)
    for port, shift in enumerate(shifts):
        expected = table[0] * np.exp(2j * np.pi * np.arange(length) * shift / period)
        np.testing.assert_allclose(plan.pilot_symbols[port, 12, ::comb], expected, atol=1e-7)


def test_comb2_delay_window_uses_eight_shifts():
    # At M=24 the two ports differ by 4/8 cycles, so 6 taps are retained.
    # The old 4/12 interpretation would incorrectly drop tap 5.
    frame = srs_frame(_spec(), 2)
    h = np.exp(-2j * np.pi * np.arange(48) * 5 / 48)
    rx = frame.transmit[:, :1] * h
    result = frame.receive(rx, np.zeros(1))
    np.testing.assert_allclose(result.estimate[0, 0, 0, ::2], h[::2], atol=1e-6)
    np.testing.assert_allclose(result.estimate[0, 0, 1, ::2], 0, atol=1e-6)


@pytest.mark.parametrize(
    ("settings", "ports", "reason"),
    [
        ({"prbs": 2}, 1, "4 PRB"),
        ({"prbs": 8}, 2, "4 PRB"),
        ({"hopping": {"enabled": True, "bandwidth_num_prb": [4, 2]}}, 2, "4 PRB"),
        ({"comb_size": 1}, 1, "comb"),
        ({"sequence_id": 65_536}, 1, "sequence_id"),
        ({"group_hopping": "enabled"}, 1, "hopping"),
        ({"sequence_hopping": "enabled"}, 1, "hopping"),
        ({"cyclic_shift_multiplexing": "time"}, 2, "cyclic shift"),
        ({"ports": {"mapping": "antenna_switching"}}, 1, "fixed ports"),
        ({"cyclic_shift_indices": [0, 6]}, 2, "half a period"),
        ({"cyclic_shift_indices": [0, 4]}, 1, "per port"),
        ({"cyclic_shift_indices": [8]}, 1, "per port"),
        ({"num_srs_symbols": 3, "start_symbol": 10}, 2, "14-symbol slot"),
        ({}, 4, "one or two"),
    ],
)
def test_unsupported_cases_never_fall_back_to_project_sequence(settings, ports, reason):
    with pytest.raises(ValueError, match=reason):
        pilot_grid(_spec(**settings), ports)

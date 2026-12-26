"""Analytic pre-FIR TX references, static IQ synthesis and stream recovery."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.phy.iq_checkpoint import IQStream
from sionna_measurement_sim.phy.iq_grid import synthesize_iq
from sionna_measurement_sim.phy.time_channel import ImpulseResponse
from sionna_measurement_sim.phy.tx_effects import apply_tx_effects


def _chain(tx, *effects):
    return {"tx_id": tx, "effects": list(effects)}


def _cfg():
    return dict(
        stream_id="scene1/users13+42",
        clock_id="slot8",
        device_id="bs1",
        first_sample=0,
        tx_ids=np.array([[13, 42]]),
        tx_effects=[
            _chain(42, dict(kind="cfo", hz=-2)),
            _chain(13, dict(kind="cfo", hz=3, phase_rad=0.3), dict(kind="clip", amplitude=0.65)),
        ],
    )


def test_per_device_mapping_multiple_ports_records_and_order():
    ids = np.array([[3, 8, 3], [8, 3, 8]])
    # I/Q imbalance is not interchangeable with CFO.
    chains = [
        _chain(
            3,
            dict(kind="cfo", hz=2),
            dict(kind="iq_imbalance", gain_db=20 * np.log10(2), phase_rad=0.25),
        ),
        _chain(99, dict(kind="clip", amplitude=0.3)),
    ]
    x = np.arange(24).reshape(2, 3, 4) + 1j
    original = x.copy()
    opts = dict(first_sample=-2, sample_rate_hz=16, tx_ids=ids, tx_effects=chains)
    got = apply_tx_effects(x, **opts)
    rotated = x[ids == 3] * np.exp(2j * np.pi * np.arange(-2, 2) / 8)
    expected = x.copy()
    expected[ids == 3] = rotated.real + 2j * np.exp(0.25j) * rotated.imag
    np.testing.assert_allclose(got, expected, atol=2e-14, rtol=1e-14)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(got[ids == 8], x[ids == 8])
    assert got.dtype == np.complex128 and not np.shares_memory(x, got)
    # Changing local slot numbers does not switch oscillator ownership.
    opts.update(tx_ids=ids[::-1, ::-1], tx_effects=chains[::-1])
    permuted = apply_tx_effects(x[::-1, ::-1], **opts)
    np.testing.assert_array_equal(permuted[::-1, ::-1], got)


def test_cp_inclusive_tx_clock_before_convolution_and_sum():
    # A DC tone yields known constant samples including CP. No OFDM helper in reference.
    grid = np.array([[[[1 + 1j], [2j]], [[-0.75], [0.25 - 1j]]]]) * np.sqrt(8)
    raw = np.repeat(grid[..., 0] / np.sqrt(8), (10, 9), axis=-1)
    n = np.arange(19)
    a = raw[0, 0] * np.exp(1j * (2 * np.pi * 3 * n / 80 + 0.3))
    a *= 0.65 / np.abs(a)
    b = raw[0, 1] * np.exp(-2j * np.pi * 2 * n / 80)
    h = np.zeros((1, 1, 2, 3), complex)
    h[0, 0, 0, 1], h[0, 0, 1, 2] = 1 + 0.2j, 0.7 - 0.5j
    expected = np.convolve(a, h[0, 0, 0]) + np.convolve(b, h[0, 0, 1])
    cfg = _cfg()
    _, info = synthesize_iq(
        grid,
        h[..., 1:].sum(axis=-1, keepdims=True),
        np.array([1.0, 2.0]).reshape(1, 1, 2, 1) / 80,
        np.ones((1, 1, 2, 1), bool),
        fft_size=8,
        bin_indices=[0],
        spacing_hz=10,
        cp_length=(2, 1),
        half_width=4,
        tx_ids=cfg["tx_ids"],
        tx_effects=cfg["tx_effects"],
    )
    np.testing.assert_allclose(info["rx_samples"][0, 0], expected, atol=2e-14, rtol=0)
    channel = ImpulseResponse(h, 80)
    stream = IQStream(channel, **cfg)
    out = [stream.push(raw[..., i:j], first_sample=i) for i, j in [(0, 1), (1, 8), (8, 19)]]
    out.append(stream.finish())
    got = np.concatenate([block.samples for block in out], axis=-1)
    np.testing.assert_allclose(got, info["rx_samples"], atol=2e-14, rtol=0)


def test_rx_clipping_occurs_only_after_user_sum():
    h = ImpulseResponse(np.ones((1, 1, 2, 1)), 100)
    cfg = _cfg()
    cfg.update(
        tx_effects=[_chain(13, dict(kind="clip", amplitude=1.0))],
        effects=[dict(kind="clip", amplitude=0.6)],
    )
    stream = IQStream(h, **cfg)
    got = stream.push(np.array([[[3, 3], [-0.75, 0.4]]]), first_sample=0)
    # clip(clip(3,1) - .75,.6) = .25, while clipping only after summing gives .6.
    np.testing.assert_allclose(got.samples, [[[0.25, 0.6]]])


def test_checkpoint_preserves_signed_tx_clock_and_rx_history(tmp_path):
    h = np.array([[[[0.5, 0, 1, 0, 0.2], [0, 0.5j, 0.8, 0.6, 0]]]])
    ch = ImpulseResponse(h, 80, first_lag=-2)
    cfg = _cfg()
    cfg.update(
        first_sample=-7,
        effects=[dict(kind="cfo", hz=4), dict(kind="clock", ppm=0, delay_samples=-1)],
    )
    x = np.full((1, 2, 9), 1 + 1j)
    original = deepcopy(cfg)
    stream = IQStream(ch, **cfg)
    # Caller mutations after construction must not change processing or its pinned identity.
    cfg["tx_ids"][:] = 0
    cfg["tx_effects"][0]["effects"][0]["hz"] = 0
    part = stream.push(x[..., :2], first_sample=-7)
    root = tmp_path / "checkpoint"
    pin = stream.save(root)
    saved = json.loads((root / "state.json").read_bytes())
    assert saved["schema"] == "sionna_static_iq_stream_v2"
    assert saved["config"]["tx_ids"] == [[13, 42]]
    assert [p["sample"] for p in saved["next_tx_cfo_phase"]] == [-5, -5]
    assert saved["next_cfo_phase"][0]["sample"] == -7
    assert saved["next_output_sample"] == -8
    # Changing order of whole chains is harmless, while changing port order is not.
    original["tx_effects"].reverse()
    resumed = IQStream.restore(root, ch, checkpoint_id=pin, expected_next_sample=-5, **original)
    with pytest.raises(ValueError, match="shape"):
        resumed.push(x[:, :1], first_sample=-5)
    rest = resumed.push(x[..., 2:], first_sample=-5)
    tail = resumed.finish()
    actual = np.concatenate([b.samples[0, 0] for b in (part, rest, tail)])
    tx = np.arange(-7, 2)
    a = (1 + 1j) / np.sqrt(2) * 0.65 * np.exp(1j * (2 * np.pi * 3 * tx / 80 + 0.3))
    b = (1 + 1j) * np.exp(-2j * np.pi * 2 * tx / 80)
    mixed = np.convolve(a, h[0, 0, 0]) + np.convolve(b, h[0, 0, 1])
    rotated = mixed * np.exp(2j * np.pi * 4 * np.arange(-9, 4) / 80)
    np.testing.assert_allclose(actual, np.r_[rotated[1:], 0], atol=2e-14, rtol=0)

    def restore(**updates):
        IQStream.restore(
            root, ch, checkpoint_id=pin, expected_next_sample=-5, **(original | updates)
        )

    with pytest.raises(ValueError, match="identity"):
        restore(tx_ids=[[42, 13]])
    with pytest.raises(ValueError, match="identity"):
        restore(tx_effects=cfg["tx_effects"])
    with pytest.raises(ValueError, match="identity"):
        restore(tx_ids=None, tx_effects=())
    saved["next_tx_cfo_phase"][0]["rad"] += 0.25
    (root / "state.json").write_text(json.dumps(saved))
    pin = checksum(root / "state.json")
    with pytest.raises(ValueError, match="phase"):
        restore()


@pytest.mark.parametrize(
    "chains",
    [
        [_chain(13, dict(kind="cfo", hz=1))] * 2,
        [_chain(-1, dict(kind="clip", amplitude=2))],
        [_chain(True, dict(kind="clip", amplitude=2))],
        [_chain(2**63, dict(kind="clip", amplitude=2))],
        [_chain(12.0, dict(kind="clip", amplitude=2))],
        [_chain(99, dict(kind="clip", amplitude=0))],
        [_chain(99, dict(kind="cfo", hz=np.nan))],
        [_chain(99, dict(kind="iq_imbalance", gain_db=1))],
        [_chain(99, dict(kind="iq_imbalance", gain_db=1e8, phase_rad=0))],
        [_chain(99, dict(kind="clock", ppm=3))],
        [_chain(99, dict(kind="clock_sinc"))],
        [_chain(99, dict(kind="clip_power", peak_power_dbm=20))],
        [_chain(99, dict(kind="awgn", snr_db=10))],
        [_chain(99, dict(kind="cfo", hz=3, extra=1))],
        [_chain(99)],
    ],
)
def test_bad_or_unsupported_transmitter_chains_rejected_even_if_not_in_block(chains):
    with pytest.raises(ValueError):
        apply_tx_effects(
            np.ones((1, 1, 1)),
            first_sample=0,
            sample_rate_hz=100,
            tx_ids=np.array([[13]]),
            tx_effects=chains,
        )


@pytest.mark.parametrize("ids", [None, [13], [[False]], [[13.5]], [[-3]], [[2**63]]])
def test_invalid_tx_mapping(ids):
    with pytest.raises(ValueError, match="tx_ids"):
        apply_tx_effects(
            np.ones((1, 1, 1)),
            first_sample=0,
            sample_rate_hz=100,
            tx_ids=ids,
            tx_effects=_cfg()["tx_effects"],
        )


def test_mixed_boolean_cannot_be_promoted_into_a_real_ue_id():
    with pytest.raises(ValueError, match="tx_ids"):
        apply_tx_effects(
            np.ones((1, 2, 3)),
            first_sample=0,
            sample_rate_hz=100,
            tx_ids=[[True, 42]],
            tx_effects=_cfg()["tx_effects"],
        )

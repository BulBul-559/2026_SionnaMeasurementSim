"""CPU reference, genuine process boundaries and corrupt checkpoint controls."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from sionna_measurement_sim.phy import iq_checkpoint as checkpoint
from sionna_measurement_sim.phy.iq_checkpoint import IQStream
from sionna_measurement_sim.phy.iq_effects import apply_iq_effect
from sionna_measurement_sim.phy.time_channel import ImpulseResponse, convolve_block


def _setup():
    rng = np.random.default_rng(117)
    x = rng.normal(size=(1, 2, 23)) + 1j * rng.normal(size=(1, 2, 23))
    taps = rng.normal(size=(1, 2, 2, 9)) + 1j * rng.normal(size=(1, 2, 2, 9))
    channel = ImpulseResponse(taps, 4096.0, -3)
    config = dict(
        stream_id=hashlib.sha256(x.tobytes()).hexdigest(),
        device_id="rx2",
        clock_id="run7/common",
        first_sample=-7,
        effects=[
            dict(kind="cfo", hz=133.5, phase_rad=0.3),
            dict(kind="clock", ppm=250000, delay_samples=1.0),
            dict(kind="cfo", hz=-27, phase_rad=-0.2),
            dict(kind="iq_imbalance", gain_db=1.0, phase_rad=0.1),
            dict(kind="clip", amplitude=6.5),
        ],
    )
    return x, channel, config


_WORKER = """
import json,os,sys
from pathlib import Path
import numpy as np
from sionna_measurement_sim.phy.iq_checkpoint import IQStream
from sionna_measurement_sim.phy.time_channel import ImpulseResponse
root=Path(sys.argv[1])
stage=int(sys.argv[2])
receipt=sys.argv[3]
lo,hi=((0,2),(2,3),(3,23))[stage]
channel=ImpulseResponse(np.load(root/"taps.npy",allow_pickle=False),4096.,-3)
config=json.loads((root/"config.json").read_text())
first=config["first_sample"]+lo
if stage:
    stream=IQStream.restore(root/f"state{stage-1}",channel,expected_next_sample=first,
        checkpoint_id=receipt,**config)
else:
    stream=IQStream(channel,**config)
x=np.load(root/"tx.npy",mmap_mode="r",allow_pickle=False)[...,lo:hi]
y=stream.push(x,first_sample=first)
out=y.samples
if stage==2:
    last=stream.finish()
    assert last.first_sample==y.first_sample+out.shape[-1]
    out=np.concatenate((out,last.samples),axis=-1)
    receipt=None
else:
    receipt=stream.save(root/f"state{stage}")
np.save(root/f"part{stage}.npy",out,allow_pickle=False)
print(json.dumps(dict(pid=os.getpid(),first=y.first_sample,receipt=receipt)))
"""


def _independent_reference(x, channel):
    # Full linear convolution per TX and RX, absolute phase and explicit zero extension.
    taps = channel.taps[0]
    y = np.stack([sum(np.convolve(x[0, u], h) for u, h in enumerate(row)) for row in taps])
    n = np.arange(y.shape[-1]) - 10
    y *= np.exp(1j * (2 * np.pi * 133.5 * n / 4096 + 0.3))
    z = np.stack([np.interp(n / 1.25 - 1, np.arange(n[0] - 1, n[-1] + 2), np.pad(a, 1)) for a in y])
    z *= np.exp(1j * (-2 * np.pi * 27 * n / 4096 - 0.2))
    z = z.real + 1j * 10 ** (1 / 20) * np.exp(0.1j) * z.imag
    return (z * 6.5 / np.maximum(6.5, abs(z)))[None]


def test_real_three_process_round_trip(tmp_path):
    x, channel, config = _setup()
    np.save(tmp_path / "tx.npy", x, allow_pickle=False)
    np.save(tmp_path / "taps.npy", channel.taps, allow_pickle=False)
    (tmp_path / "config.json").write_text(json.dumps(config))
    receipt = ""
    cursor = -10
    parts = []
    pids = set()
    for i in range(3):
        result = subprocess.run(
            [sys.executable, "-B", "-c", _WORKER, str(tmp_path), str(i), receipt],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            text=True,
            capture_output=True,
            timeout=60,
            check=True,
        )
        info = json.loads(result.stdout)
        pids.add(info["pid"])
        assert info["first"] == cursor
        receipt = info["receipt"]
        part = np.load(tmp_path / f"part{i}.npy", allow_pickle=False)
        cursor += part.shape[-1]
        parts.append(part)
    assert len(pids) == 3 and cursor == 21
    assert parts[0].shape[-1] < 2  # First chunk needs a future interpolation sample.
    actual = np.concatenate(parts, axis=-1)
    np.testing.assert_allclose(actual, _independent_reference(x, channel), rtol=0, atol=3e-13)
    state = json.loads((tmp_path / "state0" / "state.json").read_text())
    assert state["next_input_sample"] == -5
    assert state["next_output_sample"] == -9
    assert [p["sample"] for p in state["next_cfo_phase"]] == [-8, -9]
    assert np.load(tmp_path / "state0" / "tail.npy", allow_pickle=False).shape == (1, 2, 8)
    assert np.load(tmp_path / "state0" / "history.npy", allow_pickle=False).shape[-1] > 0


@pytest.mark.parametrize("ppm", [None, 0, -500_000, -17.5, 29, 500_000])
@pytest.mark.parametrize("length", [1, 9])
def test_complete_stream_matches_one_frame_across_negative_time(tmp_path, ppm, length):
    x, ch, cfg = _setup()
    channel = ImpulseResponse(ch.taps[..., :length], 4096.0, -min(length - 1, 3))
    if ppm is None:
        del cfg["effects"][1]
    else:
        cfg["effects"][1].update(ppm=ppm, delay_samples=-0.7)
    clean, tail = convolve_block(x, channel)
    expected = np.concatenate((clean, tail), axis=-1)
    first = cfg["first_sample"]
    for effect in cfg["effects"]:
        expected = apply_iq_effect(
            expected, first_sample=first + channel.first_lag, sample_rate_hz=4096.0, **effect
        )
    stream = IQStream(channel, **cfg)
    blocks = [stream.push(x[..., :1], first_sample=first)]
    receipt = stream.save(tmp_path / "checkpoint")
    stream = IQStream.restore(
        tmp_path / "checkpoint",
        channel,
        checkpoint_id=receipt,
        expected_next_sample=first + 1,
        **cfg,
    )
    blocks.extend(
        [
            stream.push(x[..., 1:2], first_sample=first + 1),
            stream.push(x[..., 2:], first_sample=first + 2),
            stream.finish(),
        ]
    )
    actual = np.concatenate([b.samples for b in blocks], axis=-1)
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=0)
    assert stream.next_output_sample == first + channel.first_lag + actual.shape[-1]
    with pytest.raises(ValueError, match="finished"):
        stream.finish()
    with pytest.raises(ValueError, match="finished"):
        stream.push(x, first_sample=first + 23)
    with pytest.raises(ValueError, match="active"):
        stream.save(tmp_path / "closed")


def test_config_identity_phase_and_clocks_are_pinned(tmp_path):
    x, ch, cfg = _setup()
    stream = IQStream(ch, **cfg)
    stream.push(x[..., :2], first_sample=-7)
    target = tmp_path / "checkpoint"
    receipt = stream.save(target)
    before = {f.name: f.read_bytes() for f in target.iterdir()}

    def restore(channel=ch, next_tick=-5, expected=receipt, **overrides):
        return IQStream.restore(
            target,
            channel,
            checkpoint_id=expected,
            expected_next_sample=next_tick,
            **(cfg | overrides),
        )

    for change in (
        {"stream_id": "other"},
        {"device_id": "other"},
        {"clock_id": "other"},
        {"first_sample": -8},
        {"effects": cfg["effects"][::-1]},
        {"effects": [dict(kind="cfo", hz=133.5, phase_rad=0.8)]},
    ):
        with pytest.raises(ValueError, match="configuration"):
            restore(**change)
    for changed in (
        ImpulseResponse(ch.taps, 4097.0, -3),
        ImpulseResponse(ch.taps, 4096.0, -2),
        ImpulseResponse(ch.taps * 1.001, 4096.0, -3),
    ):
        with pytest.raises(ValueError, match="configuration"):
            restore(channel=changed)
    with pytest.raises(ValueError, match="clock"):
        restore(next_tick=-4)
    with pytest.raises(ValueError, match="identity"):
        restore(expected="0" * 64)
    with pytest.raises(FileExistsError):
        stream.save(target)
    copy = restore()
    for bad in (-6, -4):
        with pytest.raises(ValueError, match="clock"):
            copy.push(x[..., 2:3], first_sample=bad)
    with pytest.raises(ValueError):
        copy.push(x[..., :1] * np.nan, first_sample=-5)
    np.testing.assert_array_equal(
        copy.push(x[..., 2:], first_sample=-5).samples,
        stream.push(x[..., 2:], first_sample=-5).samples,
    )
    assert before == {f.name: f.read_bytes() for f in target.iterdir()}


@pytest.mark.parametrize("damage", ["tail.npy", "history.npy", "state.json", "phase", "cursor"])
def test_corrupt_checkpoint_rejected(tmp_path, damage):
    x, ch, cfg = _setup()
    stream = IQStream(ch, **cfg)
    stream.push(x[..., :2], first_sample=-7)
    target = tmp_path / "checkpoint"
    receipt = stream.save(target)
    if damage in ("phase", "cursor"):
        meta = target / "state.json"
        state = json.loads(meta.read_text())
        if damage == "phase":
            state["next_cfo_phase"][0]["rad"] += 0.25
        else:
            state["next_output_sample"] += 1
        meta.write_text(json.dumps(state))
        # Even if the outer digest is regenerated, derived physical state must agree.
        receipt = hashlib.sha256(meta.read_bytes()).hexdigest()
    else:
        with (target / damage).open("ab") as f:
            f.write(b"unexpected")
    with pytest.raises(ValueError, match="checkpoint|clock"):
        IQStream.restore(target, ch, checkpoint_id=receipt, expected_next_sample=-5, **cfg)


def test_late_failure_never_publishes_partial_state(tmp_path, monkeypatch):
    x, ch, cfg = _setup()
    stream = IQStream(ch, **cfg)
    stream.push(x, first_sample=-7)

    def fail(*_):
        raise OSError("injected write failure")

    monkeypatch.setattr(checkpoint, "write_record", fail)
    with pytest.raises(OSError, match="injected"):
        stream.save(tmp_path / "checkpoint")
    assert not list(tmp_path.iterdir())


def test_invalid_effect_chains_and_empty_flush():
    _, ch, cfg = _setup()
    stream = IQStream(ch, **cfg)
    with pytest.raises(ValueError, match="empty"):
        stream.finish()
    for options in (
        [dict(kind="clock", ppm=1)] * 2,
        [dict(kind="clock", ppm=-1e6)],
        [dict(kind="clip", amplitude=-1)],
        [dict(kind="awgn", snr_db=1)],
    ):
        with pytest.raises(ValueError):
            IQStream(ch, **(cfg | {"effects": options}))

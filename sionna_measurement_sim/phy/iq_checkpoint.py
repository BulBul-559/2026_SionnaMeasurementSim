"""One deterministic receive stream, resumable at any transmit sample boundary.

The receiver clock may delay a block's output. Use IQBlock.first_sample and
concatenate all returned blocks, including exactly one final flush.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.stage_store import checksum, digest, publication, write_record
from sionna_measurement_sim.phy.iq_effects import (
    _SINC_BETA,
    _SINC_WIDTH,
    _cfo_phase,
    _clock_interpolate,
    _clock_sinc_interpolate,
    _clock_source,
    _validate,
    _value,
    apply_iq_effect,
)
from sionna_measurement_sim.phy.time_channel import ImpulseResponse, _integer, convolve_block
from sionna_measurement_sim.phy.tx_effects import _prepare_tx, apply_tx_effects

_SCHEMA = "sionna_static_iq_stream_v1"
_TX_SCHEMA = "sionna_static_iq_stream_v2"
_FILES = ("tail.npy", "history.npy")


@dataclass(frozen=True)
class IQBlock:
    """Signed receive clock and samples [record,rx,sample]. May have zero width."""

    first_sample: int
    samples: np.ndarray


def _effect(spec: dict) -> dict:
    if not isinstance(spec, dict) or not isinstance(spec.get("kind"), str):
        raise ValueError("each effect needs a kind")
    params = dict(spec)
    kind = params.pop("kind")
    values = _validate(kind, params)
    if kind == "clock" and values["ppm"] <= -1e6:
        raise ValueError("clock rate must stay positive")
    if kind == "clip" and values["amplitude"] <= 0:
        raise ValueError("clip amplitude must be positive")
    return {"kind": kind, **values}


def _read_array(directory, filename, sha, shape):
    raw = (directory / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"invalid checkpoint checksum: {filename}")
    with io.BytesIO(raw) as stream:
        values = np.load(stream, allow_pickle=False)
        if (
            not isinstance(values, np.ndarray)
            or stream.read(1)
            or values.dtype != np.complex128
            or values.shape != shape
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"invalid checkpoint state: {filename}")
        return values


class IQStream:
    """Optional per-UE TX effects, static MIMO FIR and deterministic receiver effects.

    first_sample is the TX stream origin. A single receiver clock applies to all
    records and RX ports. Identity includes the ordered source records and ports
    through the caller-supplied stream_id, and filters through the exact tap hash.
    """

    def __init__(
        self,
        channel: ImpulseResponse,
        *,
        stream_id: str,
        device_id: str,
        clock_id: str,
        first_sample: int,
        effects=(),
        tx_ids: np.ndarray | None = None,
        tx_effects=(),
    ):
        ids = {"stream_id": stream_id, "device_id": device_id, "clock_id": clock_id}
        if not all(isinstance(v, str) and v.strip() for v in ids.values()):
            raise ValueError("stream, device and clock identities are required")
        self._first = _integer(first_sample, "first_sample")
        self._origin = self._first + channel.first_lag
        self._rate = _value("sample_rate_hz", channel.sample_rate_hz)
        taps = channel.taps.copy(order="C")
        taps.flags.writeable = False
        self._channel = ImpulseResponse(taps, self._rate, channel.first_lag)
        self._tx_ids, self._tx_effects = _prepare_tx(
            tx_ids, tx_effects, (taps.shape[0], taps.shape[2])
        )
        self._effects = [_effect(x) for x in effects]
        clocks = [i for i, p in enumerate(self._effects) if p["kind"] in ("clock", "clock_sinc")]
        if len(clocks) > 1:
            raise ValueError("one receiver clock per stream")
        self._cut = clocks[0] if clocks else len(self._effects)
        self._clock = self._effects[self._cut] if clocks else None
        self._config = {
            **ids,
            "first_sample": self._first,
            "sample_rate_hz": self._rate,
            "first_lag": channel.first_lag,
            "shape": list(taps.shape),
            "tap_sha256": hashlib.sha256(taps.tobytes()).hexdigest(),
            "effects": self._effects,
        }
        # Retain v1 compatibility when no physical TX identity was supplied.
        self._schema = _SCHEMA if self._tx_ids is None else _TX_SCHEMA
        if self._tx_ids is not None:
            self._config.update(tx_ids=self._tx_ids.tolist(), tx_effects=self._tx_effects)
        self._sinc = self._clock is not None and self._clock["kind"] == "clock_sinc"
        if self._sinc:
            self._config["kernel"] = {
                "kind": "kaiser_sinc_v1",
                "half_width": _SINC_WIDTH,
                "beta": _SINC_BETA,
            }
        self._received = 0
        self._emitted = 0
        self._tail = np.zeros((*taps.shape[:2], taps.shape[-1] - 1), np.complex128)
        self._history = np.empty((*taps.shape[:2], 0), np.complex128)
        self._closed = False

    @property
    def next_input_sample(self) -> int:
        return self._first + self._received

    @property
    def next_output_sample(self) -> int:
        return self._origin + self._emitted

    def _source(self, local):
        p = self._clock
        return _clock_source(local, self._origin, p["ppm"], p["delay_samples"])

    def _boundary(self, count: int) -> tuple[int, int]:
        """First unavailable output and earliest source needed on the next push."""
        if self._clock is None:
            return count, count
        # For fractional sinc interpolation we must see floor(t) + W and
        # retain floor(t) - W + 1. The first unseen output can be integral:
        # conservatively retain its left neighbourhood for the following tick.
        # Integral fixed delays, like the linear clock, need no extra halo.
        halo = self._sinc and (
            self._clock["ppm"] != 0 or not self._clock["delay_samples"].is_integer()
        )
        lo, hi = 0, count
        while lo < hi:
            mid = (lo + hi) // 2
            t = self._source(mid)
            ready = t < count - _SINC_WIDTH if halo else t <= count - 1
            if ready:
                lo = mid + 1
            else:
                hi = mid
        left = math.floor(self._source(lo)) - (_SINC_WIDTH - 1 if halo else 0)
        return lo, min(count, max(0, left))

    def _apply(self, samples, first, effects):
        if samples.shape[-1]:
            for params in effects:
                samples = apply_iq_effect(
                    samples, first_sample=first, sample_rate_hz=self._rate, **params
                )
        if not np.isfinite(samples).all():
            raise ValueError("non-finite IQ state")
        return samples

    def _emit(self, clean, *, final):
        """Produce a result without committing any cursors on failure."""
        source = self._apply(clean, self._origin + self._received, self._effects[: self._cut])
        if self._clock is None:
            return IQBlock(self.next_output_sample, source), self._history
        stop = self._received + source.shape[-1]
        emit, trim = (stop, stop) if final else self._boundary(stop)
        begin = self._received - self._history.shape[-1]
        if emit < self._emitted or trim < begin:
            raise ValueError("non-monotone sample clock")
        buffered = np.concatenate((self._history, source), axis=-1)
        positions = self._source(np.arange(self._emitted, emit, dtype=np.float64))
        interpolate = _clock_sinc_interpolate if self._sinc else _clock_interpolate
        resampled = interpolate(buffered, positions, begin)
        output = self._apply(resampled, self.next_output_sample, self._effects[self._cut + 1 :])
        return IQBlock(self.next_output_sample, output), buffered[..., trim - begin :].copy()

    def push(self, samples: np.ndarray, *, first_sample: int) -> IQBlock:
        """Accept the next contiguous TX block. A failed push never advances state."""
        if self._closed:
            raise ValueError("stream already finished")
        if _integer(first_sample, "first_sample") != self.next_input_sample:
            raise ValueError("noncontiguous input sample clock")
        if self._tx_effects:
            samples = apply_tx_effects(
                samples,
                first_sample=self.next_input_sample,
                sample_rate_hz=self._rate,
                tx_ids=self._tx_ids,
                tx_effects=self._tx_effects,
            )
        clean, tail = convolve_block(samples, self._channel, self._tail)
        if not np.isfinite(tail).all():
            raise ValueError("non-finite FIR state")
        block, history = self._emit(clean, final=False)
        self._received += clean.shape[-1]
        self._emitted += block.samples.shape[-1]
        self._tail, self._history = tail, history
        return block

    def finish(self) -> IQBlock:
        """Emit the remaining FIR tail and zero-extended clock interpolation once."""
        if self._closed or not self._received:
            raise ValueError("stream empty or already finished")
        block, _ = self._emit(self._tail, final=True)
        self._emitted += block.samples.shape[-1]
        self._closed = True
        return block

    def _state(self) -> dict:
        # Absolute time is authoritative. Store the next phase as an independent
        # consistency check; never restart a free-running oscillator from zero.
        phases = []
        for i, effect in enumerate(self._effects):
            if effect["kind"] == "cfo":
                tick = self._origin + self._received if i < self._cut else self.next_output_sample
                phase = _cfo_phase(float(tick), self._rate, effect["hz"], effect["phase_rad"])
                phases.append({"effect": i, "sample": tick, "rad": float(phase)})
        state = {
            "schema": self._schema,
            "config": self._config,
            "next_input_sample": self.next_input_sample,
            "next_output_sample": self.next_output_sample,
            "history_first_sample": self._origin + self._received - self._history.shape[-1],
            "next_cfo_phase": phases,
        }
        if self._tx_ids is not None:
            # The next TX phase never includes the FIR lag or receiver resampling delay.
            tick = self.next_input_sample
            state["next_tx_cfo_phase"] = [
                {
                    "tx_id": item["tx_id"],
                    "effect": i,
                    "sample": tick,
                    "rad": float(_cfo_phase(float(tick), self._rate, op["hz"], op["phase_rad"])),
                }
                for item in self._tx_effects
                for i, op in enumerate(item["effects"])
                if op["kind"] == "cfo"
            ]
        return state

    def save(self, directory: Path) -> str:
        """Atomically publish a new immutable checkpoint. Keep the returned ID separately."""
        if self._closed or not self._received:
            raise ValueError("checkpoint requires an active nonempty stream")
        state = self._state()
        with publication(Path(directory)) as tmp:
            files = {}
            for name, array in zip(_FILES, (self._tail, self._history), strict=True):
                with (tmp / name).open("xb") as f:
                    np.save(f, array, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                files[name] = checksum(tmp / name)
            state["files"] = files
            write_record(tmp / "state.json", state)
            checkpoint_id = checksum(tmp / "state.json")
        return checkpoint_id

    @classmethod
    def restore(
        cls,
        directory: Path,
        channel: ImpulseResponse,
        *,
        checkpoint_id: str,
        expected_next_sample: int,
        **configuration,
    ) -> IQStream:
        """Load an exact, externally pinned checkpoint read-only, using fresh channel taps."""
        root = Path(directory)
        names = {"state.json", *_FILES}
        if (
            root.is_symlink()
            or {p.name for p in root.iterdir()} != names
            or any((root / k).is_symlink() or not (root / k).is_file() for k in names)
        ):
            raise ValueError("invalid checkpoint files")
        raw = (root / "state.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != checkpoint_id:
            raise ValueError("checkpoint identity mismatch")
        state = json.loads(raw)
        if not isinstance(state, dict):
            raise ValueError("invalid checkpoint metadata")
        stream = cls(channel, **configuration)
        if state.get("schema") != stream._schema or digest(stream._config) != digest(
            state.get("config")
        ):
            raise ValueError("checkpoint stream identity or configuration mismatch")
        if _integer(expected_next_sample, "expected_next_sample") != state.get("next_input_sample"):
            raise ValueError("wrong next input sample clock")
        count = int(expected_next_sample) - stream._first
        if count <= 0:
            raise ValueError("invalid input sample clock")
        emitted, trim = stream._boundary(count)
        files = state.pop("files", None)
        if not isinstance(files, dict) or set(files) != set(_FILES):
            raise ValueError("missing checkpoint payload")
        stream._tail = _read_array(root, _FILES[0], files[_FILES[0]], stream._tail.shape)
        stream._history = _read_array(
            root, _FILES[1], files[_FILES[1]], (*stream._tail.shape[:2], count - trim)
        )
        stream._received, stream._emitted = count, emitted
        if digest(state) != digest(stream._state()):
            raise ValueError("inconsistent clock, phase or checkpoint metadata")
        return stream

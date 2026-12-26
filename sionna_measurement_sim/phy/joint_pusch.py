"""Two single-layer UEs sharing one static full-slot, two-antenna BS reception.

CPU Sionna PHY uses one joint LMMSE detector and one TB/CRC per member.
The receiver accepts only the observed grid, public layout and noise variance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sionna_measurement_sim.domain.payload import draw_bits
from sionna_measurement_sim.phy.pusch_receiver import (
    PUSCHConfig,
    _decoder,
    _mapper,
    _public_config,
    _reference,
)

_PORTS = (0, 2)
_RNTI = (1, 2)


@dataclass(frozen=True)
class JointPUSCHReference:
    config: PUSCHConfig
    pilots: np.ndarray  # [user,symbol,bin], unit modulus where present
    dmrs_scale: float
    tx_scale: float
    tb_size: int
    active: np.ndarray  # [symbol,bin], union of the members' active REs
    measured: np.ndarray  # [user,bin]
    interpolated: np.ndarray
    extrapolated: np.ndarray
    dmrs_ports: tuple[int, int] = _PORTS
    rnti: tuple[int, int] = _RNTI


@dataclass(frozen=True)
class JointPUSCHReception:
    """Status is [frame,user]. A completed TB with bad CRC counts in BLER.

    Codes: 0 success, 1 no reliable LS, 2 failed/skipped joint decode, 3 bad CRC.
    Undecoded bits are 255. LS is independent of CRC and preserved on decoder failure.
    """

    cfr_est: np.ndarray  # [frame,rx_ant,user,bin]
    valid_mask: np.ndarray
    estimation_success: np.ndarray
    decode_completed: np.ndarray
    crc_ok: np.ndarray
    failure_code: np.ndarray
    decoded_bits: np.ndarray  # [frame,user,tb_bit]
    decoder_n0: np.ndarray  # [frame], solver regularization in received grid units


def _layout(config: PUSCHConfig):
    if not isinstance(config, PUSCHConfig):
        raise TypeError("expected PUSCHConfig")
    if (
        config.dmrs_config_type != 1
        or config.dmrs_length != 1
        or config.num_cdm_groups_without_data != 2
    ):
        raise ValueError("joint PUSCH requires single-symbol Type 1 DMRS and two CDM groups")
    configs = [_public_config(config) for _ in _PORTS]
    for i, nr in enumerate(configs):
        nr.dmrs.dmrs_port_set = [_PORTS[i]]
        nr.n_rnti = _RNTI[i]
    members = [_reference(config, nr) for nr in configs]
    pilots = np.concatenate([r.pilots for r in members], axis=0)
    if np.any((pilots[0] != 0) & (pilots[1] != 0)):
        raise ValueError("DMRS pilot locations overlap")
    return configs, JointPUSCHReference(
        config=config,
        pilots=pilots,
        dmrs_scale=members[0].dmrs_scale,
        tx_scale=members[0].tx_scale,
        tb_size=members[0].tb_size,
        active=members[0].active | members[1].active,
        measured=np.stack([r.measured for r in members]),
        interpolated=np.stack([r.interpolated for r in members]),
        extrapolated=np.stack([r.extrapolated for r in members]),
    )


@torch.inference_mode()
def generate_tx(
    record_count: int,
    config: PUSCHConfig,
    seed: np.ndarray,
) -> tuple[np.ndarray, JointPUSCHReference]:
    """Generate [frame,user,14,12*PRB] with a distinct supplied seed per member."""
    keys = np.asarray(seed, dtype=object)
    if (
        not isinstance(record_count, (int, np.integer))
        or isinstance(record_count, bool)
        or record_count < 1
        or keys.shape != (record_count, 2)
    ):
        raise ValueError("expected positive frame count and seeds [frame,user=2]")
    nr, public = _layout(config)
    bits = np.stack(
        [draw_bits(record_count, public.tb_size, keys[:, i]) for i in range(2)],
        axis=1,
    )
    tx = _mapper(nr)
    symbols = tx(torch.from_numpy(bits).float())[:, :, 0].cpu().numpy()
    return (symbols * public.tx_scale).astype(np.complex64), public


class _JointLS:
    """Static per-member LS and the corresponding estimation noise factor."""

    def __init__(self, public: JointPUSCHReference):
        self.filters = []
        self.channel = None
        bins = np.arange(public.pilots.shape[-1])
        variances = []
        for i, pilot in enumerate(public.pilots):
            tones = np.flatnonzero(public.measured[i])
            symbols = np.flatnonzero(np.any(pilot != 0, axis=-1))
            p = pilot[np.ix_(symbols, tones)].astype(np.complex128) * public.dmrs_scale
            energy = np.sum(np.abs(p) ** 2, axis=0)
            pos = np.searchsorted(tones, bins)
            left = np.maximum(pos - 1, 0)
            right = np.minimum(pos, tones.size - 1)
            w = np.clip((bins - tones[left]) / np.maximum(1, tones[right] - tones[left]), 0, 1)
            self.filters.append((symbols, tones, p.conj() / energy, left, right, w))
            variances.append((1 - w) ** 2 / energy[left] + w**2 / energy[right])
        self.variance = torch.from_numpy(np.asarray(variances, dtype=np.float32))

    def estimate(self, grid: np.ndarray) -> np.ndarray:
        self.channel = None
        # Only the member-specific pilot REs enter LS. A zero cross-antenna
        # coefficient is valid, e.g. on an identity spatial channel.
        result = []
        for symbols, tones, weights, left, right, w in self.filters:
            received = grid[:, symbols][:, :, tones]
            raw = np.sum(received * weights, axis=1)
            result.append((1 - w) * raw[:, left] + w * raw[:, right])
        return np.stack(result, axis=1)

    def __call__(self, y: torch.Tensor, no: torch.Tensor):
        if self.channel is None:
            raise RuntimeError("joint LS must precede the decoder")
        shape = (1, 1, 2, 2, 1, *y.shape[-2:])
        h = self.channel[None, None, :, :, None, None, :].expand(shape)
        variance = self.variance[None, None, None, :, None, None, :].expand(shape)
        return h, variance * no


@torch.inference_mode()
def receive(
    rx: np.ndarray,
    ref: JointPUSCHReference,
    n0: np.ndarray,
) -> JointPUSCHReception:
    """Estimate and jointly detect [frame,rx=2,14,K], one noise variance per frame."""
    if not isinstance(ref, JointPUSCHReference):
        raise TypeError("expected a public JointPUSCHReference")
    nr, public = _layout(ref.config)
    for key, value in vars(public).items():
        if not np.array_equal(value, getattr(ref, key)):
            raise ValueError(f"inconsistent public reference: {key}")
    y = np.asarray(rx)
    if y.ndim != 4 or not len(y) or y.shape[1:] != public.pilots.shape or not np.iscomplexobj(y):
        raise ValueError("expected complex RX [frame,rx=2,14,12*PRB]")
    frames = y.shape[0]
    noise = np.asarray(n0)
    if (
        noise.shape != (frames,)
        or noise.dtype.kind not in "fiu"
        or not np.all(np.isfinite(noise))
        or np.any(noise < 0)
    ):
        raise ValueError("n0 must contain one finite nonnegative variance per frame")

    estimator = _JointLS(public)
    decoder = _decoder(nr, estimator)
    h = np.full((frames, 2, 2, y.shape[-1]), complex(np.nan, np.nan), np.complex64)
    decoded = np.full((frames, 2, public.tb_size), 255, np.uint8)
    estimated = np.zeros((frames, 2), bool)
    completed = np.zeros_like(estimated)
    crc = np.zeros_like(estimated)
    codes = np.ones((frames, 2), np.uint8)
    decoder_n0 = np.full(frames, np.nan)
    for i, grid in enumerate(y):
        try:
            effective = estimator.estimate(grid)
            physical = (effective / public.tx_scale).astype(np.complex64)
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        for user in range(2):
            column = physical[:, user]
            if np.all(np.isfinite(column)) and np.any(column):
                estimated[i, user] = True
                h[i, :, user] = column
                codes[i, user] = 2
        # There is no reliable two-stream model if either pilot column failed.
        if not estimated[i].all() or not np.isfinite(grid).all():
            continue
        power = np.mean(np.abs(grid[:, public.active].astype(np.complex128)) ** 2)
        if not np.isfinite(power) or power <= 0:
            continue
        rms = np.sqrt(power)
        # Supply the same LS used above. Regularize only the FP32 solver.
        estimator.channel = torch.from_numpy((effective / rms).astype(np.complex64))
        normalized = torch.from_numpy((grid / rms).astype(np.complex64))[None, None]
        decoder_n0[i] = max(float(noise[i]), power * 1e-6)
        no = torch.tensor(decoder_n0[i] / power, dtype=torch.float32, device="cpu")
        try:
            bits, status = decoder(normalized, no)
            if (
                bits.shape != (1, 2, public.tb_size)
                or status.shape != (1, 2)
                or status.dtype != torch.bool
            ):
                raise ValueError("unexpected joint decoder output")
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        for user in range(2):
            tb = bits[0, user]
            if not torch.all((tb == 0) | (tb == 1)):
                continue
            decoded[i, user] = tb.cpu().numpy().astype(np.uint8)
            completed[i, user] = True
            crc[i, user] = bool(status[0, user].item())
            codes[i, user] = 0 if crc[i, user] else 3
    return JointPUSCHReception(
        cfr_est=h,
        valid_mask=estimated & completed,
        estimation_success=estimated,
        decode_completed=completed,
        crc_ok=crc,
        failure_code=codes,
        decoded_bits=decoded,
        decoder_n0=decoder_n0,
    )

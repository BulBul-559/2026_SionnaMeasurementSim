"""One aligned NR uplink TB. Receive-side processing sees only public resources and Y."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sionna_measurement_sim.domain.payload import Seed, draw_bits
from sionna_measurement_sim.domain.precoding import (
    pilot_ports,
    validate_codebook,
    validate_precoder,
)
from sionna_measurement_sim.phy.pusch_receiver import (
    PUSCHConfig,
    PUSCHReception,
    PUSCHReference,
    _decode_records,
    _mapper,
    _public_config,
)


@dataclass(frozen=True)
class MimoReference(PUSCHReference):
    tpmi: int
    port_order: tuple[int, ...]
    precoder: np.ndarray
    dmrs_ports: np.ndarray
    noise_pilots: np.ndarray


def _layout(config, ports, layers, tpmi, order):
    validate_codebook(ports, layers, tpmi, order)
    if not -200 <= config.tx_power_dbm <= 200:
        raise ValueError("tx_power_dbm outside supported range")
    order = tuple(range(ports)) if order is None else tuple(order)
    identifiers = pilot_ports(layers)
    nr = _public_config(
        config, ports=identifiers.tolist(), antennas=ports, precoding="codebook", tpmi=tpmi
    )
    # Some codebook entries leave ports silent. Fix the expected sum power per
    # UE across data RE, including such entries. Do not renormalize each payload.
    w = np.asarray(nr.precoding_matrix, dtype=np.complex128)[list(order)]
    gain = float(np.linalg.norm(w))
    if not 0 < gain < np.inf:
        raise ValueError("invalid NR matrix gain")
    w = validate_precoder(w / gain, layers)
    beta = float(nr.dmrs.beta)
    pilots = np.asarray(nr.dmrs_grid.transpose(0, 2, 1) / beta, np.complex64)
    measured = np.any(pilots != 0, axis=1)
    freq = np.arange(measured.shape[1])
    exterior = (freq < measured.argmax(1)[:, None]) | (
        freq >= len(freq) - measured[:, ::-1].argmax(1)[:, None]
    )
    # One representative for each occupied comb is sufficient to remove the
    # common pilot phase. Verify that the cover ratios do not change over time.
    unique = []
    for i, mask in enumerate(measured):
        first = next((j for j in unique if np.array_equal(mask, measured[j])), None)
        if first is None:
            unique.append(i)
        else:
            times = np.flatnonzero(np.any(pilots[first] != 0, axis=-1))
            ratios = pilots[i, times][:, mask] / pilots[first, times][:, mask]
            if not np.allclose(ratios, ratios[0]):
                raise ValueError("time-varying DMRS cover")
    ref = MimoReference(
        config,
        pilots,
        beta,
        float(10 ** (config.tx_power_dbm / 20)),
        int(nr.tb_size),
        ~nr.dmrs_mask.T | np.any(pilots != 0, axis=0),
        measured,
        ~(measured | exterior),
        exterior,
        tpmi,
        order,
        w,
        identifiers,
        pilots[unique],
    )
    return nr, ref, gain


@torch.inference_mode()
def generate_tx(
    records: int,
    config: PUSCHConfig,
    *,
    seed: Seed,
    tx_ports: int,
    layers: int,
    tpmi: int,
    port_order=None,
):
    nr, ref, gain = _layout(config, tx_ports, layers, tpmi, port_order)
    bits = draw_bits(records, ref.tb_size, seed)
    mapper = _mapper(nr)
    raw = mapper(torch.from_numpy(bits[:, None]).float())[:, 0].cpu().numpy()
    tx = (raw[:, list(ref.port_order)] * (ref.tx_scale / gain)).astype(np.complex64)
    if not np.all(np.isfinite(tx)):
        raise ValueError("nonfinite transmit power")
    return tx, ref


class _CodeDMRS:
    """Static LS per comb. Paired FD-OCC tones share one estimate and noise draw."""

    def __init__(self, ref):
        self.last = None
        self.layout = []
        variance = []
        for pilot, mask in zip(ref.pilots, ref.measured, strict=True):
            width = int(np.count_nonzero((ref.measured == mask).all(axis=1)))
            tones = np.flatnonzero(mask)
            f = np.arange(len(mask))
            p = pilot[:, tones].astype(np.complex128) * ref.dmrs_scale
            energy = (np.abs(p) ** 2).reshape(p.shape[0], -1, width).sum(axis=(0, 2))
            right = np.minimum(np.searchsorted(tones, f), len(tones) - 1)
            left = np.maximum(right - 1, 0)
            weight = np.clip((f - tones[left]) / np.maximum(1, tones[right] - tones[left]), 0, 1)
            left, right = left // width, right // width
            # Within an OCC pair both endpoints are the same estimate.
            weight[left == right] = 0
            variance.append((1 - weight) ** 2 / energy[left] + weight**2 / energy[right])
            self.layout.append((tones, p.conj(), energy, width, left, right, weight))
        self.variance = np.stack(variance)

    def estimate(self, y):
        self.last = None
        rx = y[0, 0].cpu().numpy()
        estimates = []
        for tones, p, energy, width, left, right, weight in self.layout:
            corr = (rx[..., tones] * p).sum(axis=1)
            h = corr.reshape(len(rx), -1, width).sum(axis=2) / energy
            estimates.append(h[:, left] * (1 - weight) + h[:, right] * weight)
        result = np.stack(estimates, axis=1)
        if not np.all(np.isfinite(result)) or not np.any(result):
            raise ValueError("no usable MIMO DMRS response")
        self.last = result
        return result

    def __call__(self, y, no):
        if self.last is None:
            raise RuntimeError("DMRS estimation must precede decoding")
        shape = (1, 1, len(self.last), 1, len(self.layout), *y.shape[-2:])
        h = torch.from_numpy(self.last.astype(np.complex64))[:, :, None, :]
        v = torch.from_numpy(self.variance.astype(np.float32))[:, None, :]
        return h[:, None].expand(shape), v.expand(shape) * no


@torch.inference_mode()
def receive(
    rx_grid: np.ndarray, reference: MimoReference, n0: float | np.ndarray
) -> PUSCHReception:
    nr, public, _ = _layout(
        reference.config,
        len(reference.port_order),
        len(reference.dmrs_ports),
        reference.tpmi,
        reference.port_order,
    )
    for field, value in vars(public).items():
        if not np.array_equal(value, getattr(reference, field)):
            raise ValueError(f"inconsistent public reference: {field}")
    rx = np.asarray(rx_grid)
    if (
        rx.ndim != 4
        or rx.shape[1] < len(public.pilots)
        or rx.shape[2:] != public.active.shape
        or not rx.shape[0]
        or not np.iscomplexobj(rx)
    ):
        raise ValueError("expected complex [record,rx>=layers,14,12*PRB] grid")
    return _decode_records(rx, public, n0, nr, _CodeDMRS(public))

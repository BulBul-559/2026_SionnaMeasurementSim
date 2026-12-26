"""CPU SISO PUSCH on a known slot. Only public NR parameters cross into receive()."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sionna_measurement_sim.domain.payload import Seed, draw_bits


@dataclass(frozen=True)
class PUSCHConfig:
    """One UE, one layer on port 0, normal CP, full slot and an aligned FFT grid."""

    num_prb: int = 4
    subcarrier_spacing_khz: int = 30
    mcs_index: int = 14
    mcs_table: int = 1
    dmrs_config_type: int = 1
    dmrs_length: int = 1
    dmrs_additional_position: int = 1
    num_cdm_groups_without_data: int = 2
    tx_power_dbm: float = 0.0


@dataclass(frozen=True)
class PUSCHReference:
    """Public pilots have unit modulus on transmitted DMRS and zero elsewhere.

    TX DMRS = pilots * dmrs_scale * tx_scale. Only the latter scale applies
    to data symbols. active excludes silent CDM resources. The last three
    masks describe the static channel estimate after averaging across time.
    """

    config: PUSCHConfig
    pilots: np.ndarray  # [1, symbol, subcarrier]
    dmrs_scale: float
    tx_scale: float  # sqrt(mW) per unit-power symbol
    tb_size: int
    active: np.ndarray  # [symbol, subcarrier]
    measured: np.ndarray  # [subcarrier]
    interpolated: np.ndarray
    extrapolated: np.ndarray


@dataclass(frozen=True)
class PUSCHReception:
    """Per-record results. CRC failure invalidates the decoded payload, not LS CSI.

    failure_code: 0 OK, 1 unusable input/LS, 2 decoder error, 3 CRC failure.
    decoded_bits uses 255 where decoding did not complete. decoder_n0 is
    numerical regularization in original grid units, never additional noise.
    """

    cfr_est: np.ndarray  # [record, rx_ant, layer, subcarrier], NaN on LS failure
    valid_mask: np.ndarray
    estimation_success: np.ndarray
    decode_completed: np.ndarray
    crc_ok: np.ndarray
    failure_code: np.ndarray
    decoded_bits: np.ndarray
    decoder_n0: np.ndarray


def _public_config(config: PUSCHConfig, *, ports=(0,), antennas=1, **precoding):
    from sionna.phy.nr import CarrierConfig, PUSCHDMRSConfig, TBConfig
    from sionna.phy.nr import PUSCHConfig as NRConfig

    if not isinstance(config, PUSCHConfig):
        raise TypeError("expected public PUSCHConfig")
    if not np.isfinite(config.tx_power_dbm):
        raise ValueError("tx_power_dbm must be finite")
    dmrs = PUSCHDMRSConfig(
        config_type=config.dmrs_config_type,
        length=config.dmrs_length,
        additional_position=config.dmrs_additional_position,
        num_cdm_groups_without_data=config.num_cdm_groups_without_data,
        dmrs_port_set=list(ports),
    )
    return NRConfig(
        carrier_config=CarrierConfig(
            n_size_grid=config.num_prb,
            subcarrier_spacing=config.subcarrier_spacing_khz,
        ),
        pusch_dmrs_config=dmrs,
        tb_config=TBConfig(mcs_index=config.mcs_index, mcs_table=config.mcs_table),
        num_layers=len(ports),
        num_antenna_ports=antennas,
        **precoding,
    )


def _reference(config: PUSCHConfig, nr) -> PUSCHReference:
    beta = float(nr.dmrs.beta)
    with np.errstate(over="ignore", under="ignore"):
        scale = np.float32(np.power(10.0, config.tx_power_dbm / 20.0))
    limits = np.finfo(np.float32)
    if not limits.tiny <= float(scale) <= float(limits.max) / max(2.0, beta):
        raise ValueError("tx_power_dbm cannot be represented on the complex64 grid")
    pilots = np.asarray(nr.dmrs_grid.transpose(0, 2, 1) / beta, np.complex64)
    mask = np.abs(pilots[0]) > 0
    measured = np.any(mask, axis=0)
    tones = np.flatnonzero(measured)
    if tones.size < 2:
        raise ValueError("at least two transmitted DMRS tones are required")
    freq = np.arange(measured.size)
    exterior = (freq < tones[0]) | (freq > tones[-1])
    return PUSCHReference(
        config=config,
        pilots=pilots,
        dmrs_scale=beta,
        tx_scale=float(scale),
        tb_size=int(nr.tb_size),
        active=~nr.dmrs_mask.T | mask,
        measured=measured,
        interpolated=~(measured | exterior),
        extrapolated=exterior,
    )


def payload_bits(records: int, config: PUSCHConfig, *, seed: Seed) -> np.ndarray:
    """Regenerate [record, bit] for scoring. Per-record seeds allow arbitrary reordering."""
    return draw_bits(records, int(_public_config(config).tb_size), seed)


@torch.inference_mode()
def generate_tx(
    records: int,
    config: PUSCHConfig,
    *,
    seed: Seed,
) -> tuple[np.ndarray, PUSCHReference]:
    """Generate [record, 1, 14, 12*PRB] complex64 TX symbols with a local RNG."""
    nr = _public_config(config)
    reference = _reference(config, nr)
    tx = _mapper(nr)
    data = draw_bits(records, reference.tb_size, seed)
    raw = tx(torch.from_numpy(data[:, None]).float())[:, 0].cpu().numpy()
    return (raw * reference.tx_scale).astype(np.complex64), reference


class _StaticDMRS:
    """Sionna estimator callback. Export the same LS result used for decoding."""

    def __init__(self, public: PUSCHReference):
        self.last = None
        pilots = public.pilots[0].astype(np.complex128) * public.dmrs_scale
        self.pilots = pilots.conj()
        self.tones = np.flatnonzero(public.measured)
        self.energy = np.sum(np.abs(pilots[:, self.tones]) ** 2, axis=0)
        bins = np.arange(pilots.shape[1])
        idx = np.searchsorted(self.tones, bins)
        self.right = np.minimum(idx, self.tones.size - 1)
        self.left = np.maximum(idx - 1, 0)
        span = self.tones[self.right] - self.tones[self.left]
        self.w = np.clip((bins - self.tones[self.left]) / np.maximum(1, span), 0, 1)
        self.variance = (1 - self.w) ** 2 / self.energy[self.left] + self.w**2 / self.energy[
            self.right
        ]

    def estimate(self, y: torch.Tensor) -> np.ndarray:
        """Perform DMRS estimation before decoding to keep LS on decoder failure."""
        self.last = None
        # Per-RE LS combined with pilot energy weights across repeated symbols.
        received = y[0, 0, 0].cpu().numpy()
        ls = (received * self.pilots).sum(axis=0)[self.tones] / self.energy
        h = (1 - self.w) * ls[self.left] + self.w * ls[self.right]
        if not np.all(np.isfinite(h)) or not np.any(h):
            raise ValueError("no usable DMRS response")
        self.last = h
        return h

    def __call__(self, y: torch.Tensor, no: torch.Tensor):
        if self.last is None:
            raise RuntimeError("DMRS estimation must precede decoding")
        shape = (1, 1, 1, 1, 1, y.shape[-2], y.shape[-1])
        channel = torch.from_numpy(self.last.astype(np.complex64)).expand(shape)
        variance = torch.from_numpy(self.variance.astype(np.float32)).expand(shape)
        return channel, variance * no


def _mapper(nr):
    from sionna.phy.nr import PUSCHTransmitter

    try:
        return PUSCHTransmitter(nr, return_bits=False, device="cpu", precision="single")
    except (ValueError, AssertionError) as error:
        example = nr[0] if isinstance(nr, list) else nr
        raise ValueError(
            f"unsupported PUSCH encoder: PRB={example.carrier.n_size_grid}, "
            f"layers={example.num_layers}, MCS={example.tb.mcs_index}: {error}"
        ) from error


def _check_llrs(module, inputs):
    # The detector can produce NaNs for a completely erased layer. LDPC may
    # then return all-zero bits with a valid CRC. Do not reject real zero TBs.
    llr = inputs[0]
    if not torch.isfinite(llr).all() or not torch.any(llr != 0, dim=-1).all():
        raise FloatingPointError("invalid or empty soft information before LDPC")


def _decoder(nr, estimator):
    from sionna.phy.nr import PUSCHReceiver, TBDecoder

    # Sionna's receiver constructor needs a resource mapper and TB encoder
    # description. This fresh instance has never generated a payload.
    layout = _mapper(nr)
    decoder = PUSCHReceiver(
        layout,
        channel_estimator=estimator,
        return_tb_crc_status=True,
        device="cpu",
        precision="single",
    )
    blocks = [m for m in decoder.modules() if isinstance(m, TBDecoder)]
    if len(blocks) != 1:
        raise RuntimeError("expected one PUSCH TB decoder for LLR validation")
    blocks[0].register_forward_pre_hook(_check_llrs)
    return decoder


@torch.inference_mode()
def receive(
    rx_grid: np.ndarray,
    reference: PUSCHReference,
    n0: float | np.ndarray,
) -> PUSCHReception:
    """Decode known-alignment SISO records using a scalar or per-record complex variance."""
    nr = _public_config(reference.config)
    public = _reference(reference.config, nr)
    for field in vars(public):
        if not np.array_equal(getattr(public, field), getattr(reference, field)):
            raise ValueError(f"inconsistent public reference: {field}")
    rx = np.asarray(rx_grid)
    if (
        rx.ndim != 4
        or rx.shape[1:] != public.pilots.shape
        or not rx.shape[0]
        or not np.iscomplexobj(rx)
    ):
        raise ValueError("expected complex RX grid with shape [record,1,14,12*PRB]")
    return _decode_records(rx, public, n0, nr, _StaticDMRS(public))


def _decode_records(rx, public, n0, nr, estimator) -> PUSCHReception:
    """One UE and one transport block, with one or more spatial layers."""
    count, nf = rx.shape[0], rx.shape[-1]
    noise = np.asarray(n0)
    if np.iscomplexobj(noise) or noise.shape not in ((), (count,)):
        raise ValueError("n0 must be a real scalar or per-record vector")
    noise = np.broadcast_to(noise.astype(np.float64), (count,))
    if not np.isfinite(noise).all() or np.any(noise < 0):
        raise ValueError("n0 must be finite and nonnegative")

    decoder = _decoder(nr, estimator)
    cfr = np.full((count, rx.shape[1], len(public.pilots), nf), np.nan + 1j * np.nan, np.complex64)
    decoded = np.full((count, public.tb_size), 255, np.uint8)
    codes = np.ones(count, np.uint8)
    crc = np.zeros(count, bool)
    estimated = np.zeros(count, bool)
    completed = np.zeros(count, bool)
    decoder_n0 = np.full(count, np.nan, np.float64)
    for i, grid in enumerate(rx):
        if not np.isfinite(grid).all():
            continue
        power = np.mean(np.abs(grid[:, public.active].astype(np.complex128)) ** 2)
        if not np.isfinite(power) or power <= 0:
            continue
        # N0=0 can make the FP32 LMMSE solve singular, even yielding all-zero
        # bits with a passing CRC. Normalize the grid and floor only the solver
        # input. No draw is made and no noise is added to the received samples.
        rms = np.sqrt(power)
        y = torch.from_numpy((grid / rms).astype(np.complex64))[None, None]
        decoder_n0[i] = max(noise[i], power * 1e-6)
        no = torch.tensor(decoder_n0[i] / power, dtype=torch.float32, device="cpu")
        try:
            h = estimator.estimate(y)
            physical = (h * (rms / public.tx_scale)).astype(np.complex64)
            if not np.isfinite(physical).all():
                continue
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        cfr[i] = physical
        estimated[i] = True
        try:
            bits, status = decoder(y, no)
            if (
                bits.shape != (1, 1, public.tb_size)
                or status.shape != (1, 1)
                or status.dtype != torch.bool
            ):
                raise ValueError("unexpected decoder shape")
            if not torch.all((bits == 0) | (bits == 1)):
                raise ValueError("invalid decoded bits")
        except (ValueError, RuntimeError, FloatingPointError):
            codes[i] = 2
        else:
            decoded[i] = bits[0, 0].cpu().numpy().astype(np.uint8)
            completed[i] = True
            crc[i] = bool(status.item())
            codes[i] = 0 if crc[i] else 3
    return PUSCHReception(
        cfr_est=cfr,
        valid_mask=estimated & completed,
        estimation_success=estimated,
        decode_completed=completed,
        crc_ok=crc,
        failure_code=codes,
        decoded_bits=decoded,
        decoder_n0=decoder_n0,
    )

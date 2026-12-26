"""Shared receiver-side operators for a first synthesis and a clean observation replay."""

from __future__ import annotations

import numpy as np

from sionna_measurement_sim.domain.noise import thermal_levels
from sionna_measurement_sim.phy.grid_effects import GridAWGN


def convolve(spec, tx, cir, bins, *, tx_ids=None, doppler_hz=None):
    from sionna_measurement_sim.phy.iq_grid import synthesize_iq

    if (getattr(spec, "channel_evolution", "snapshot") == "path_doppler") != (
        doppler_hz is not None
    ):
        raise ValueError("Doppler input disagrees with IQ channel model")
    o = spec.iq
    factor = o.oversampling
    n = o.fft_size * factor
    cp = np.asarray(o.cp_length) * factor
    # Preserve continuous waveform power with a unitary transform at a higher Fs.
    rx, info = synthesize_iq(
        tx * np.sqrt(factor),
        *cir,
        fft_size=n,
        bin_indices=bins,
        spacing_hz=spec.spacing_hz,
        cp_length=cp,
        half_width=o.half_width,
        window_offset=o.window_offset,
        doppler_hz=doppler_hz,
        tx_ids=tx_ids,
        tx_effects=[v.model_dump(mode="json") for v in getattr(spec, "tx_effects", ())],
    )
    info.update(fft_size=n, oversampling=factor)
    return rx / np.sqrt(factor), info


def demodulate_iq(iq, bins):
    from sionna_measurement_sim.phy.time_channel import ofdm_demodulate

    size = int(iq["fft_size"])
    cp = iq["cp_length"]
    out = ofdm_demodulate(
        iq["rx_samples"],
        size,
        cp,
        symbols=len(cp),
        first_sample=iq["first_sample"],
        window_offset=iq["window_offset"],
    )
    return out[..., bins + size // 2] / np.sqrt(iq["oversampling"])


def apply_effects(spec, rx, iq, bins, active, scenes, links, snapshots):
    """Return injection variance in grid units, before subsequent effects."""
    iq = dict(iq)
    operators = []
    n0 = np.zeros(len(rx), np.float64)
    bounds = iq.get("record_bounds")
    for effect in spec.impairments:
        if effect.kind in ("awgn", "thermal_noise"):
            slot = getattr(getattr(spec, "srs", None), "slot_number", 0)
            frame = slot if effect.frame_scope == "independent" else 0
            absolute = None
            if effect.kind == "thermal_noise":
                levels = thermal_levels(effect, spec.spacing_hz, spec.protocol)
                absolute = levels["thermal_grid_variance"]
            op = GridAWGN(
                getattr(effect, "snr_db", None),
                spec.seed,
                spec.trial_id,
                frame_id=frame,
                absolute_variance=absolute,
            )
            n0 = op.variance(rx, active, stable_records=(not iq or bounds is not None))
            if bounds is not None:
                iq["rx_samples"] = op.add_iq_noise(
                    iq["rx_samples"],
                    n0 * iq["oversampling"],
                    scenes,
                    links,
                    snapshots,
                    first_sample=iq["first_sample"],
                    record_bounds=bounds,
                )
                operators.append(op.stream(op.iq_version))
            elif iq:
                # Legacy clean captures preserve the old buffer-relative RNG.
                iq["rx_samples"] = op.add_noise(
                    iq["rx_samples"], n0 * iq["oversampling"], scenes, links, snapshots, domain="iq"
                )
                operators.append(op.stream("rx_iq_awgn_v1"))
            else:
                rx = op.add_noise(rx, n0, scenes, links, snapshots)
                operators.append(op.stream(op.version))
        elif iq:
            from sionna_measurement_sim.phy.iq_effects import apply_iq_effect

            if effect.kind == "clip_power":
                from sionna_measurement_sim.domain.iq_power import clip_amplitude

                # Translate physical power once. The lower-level effect operates
                # on raw complex samples and does not know the OFDM convention.
                options = {
                    "sample_rate_hz": iq["sample_rate_hz"],
                    "kind": "clip",
                    "amplitude": clip_amplitude(
                        spec.protocol, spec.iq.fft_size, effect.peak_power_dbm
                    ),
                }
            else:
                options = dict(sample_rate_hz=iq["sample_rate_hz"], **effect.model_dump())
            if effect.kind in ("clock", "clock_sinc") and bounds is not None:
                # The resampler zero-extends the individual recording, not the
                # common batch buffer. Avoid leaking interpolation into padding.
                samples = iq["rx_samples"]
                result = np.zeros_like(samples)
                for i, (start, stop) in enumerate(bounds - iq["first_sample"]):
                    part = np.s_[i : i + 1, :, start:stop]
                    result[part] = apply_iq_effect(
                        samples[part], first_sample=int(bounds[i, 0]), **options
                    )
                iq["rx_samples"] = result
            else:
                iq["rx_samples"] = apply_iq_effect(
                    iq["rx_samples"], first_sample=iq["first_sample"], **options
                )
            operators.append("rx_iq_" + effect.kind + "_v1")
        else:
            raise ValueError("this receiver impairment requires IQ samples")
        if iq:
            rx = demodulate_iq(iq, bins)
    return rx, iq, n0, operators


def dmrs_noise_variance(rx: np.ndarray, pilots: np.ndarray) -> np.ndarray:
    """Estimate complex receive-grid variance using two repeated DMRS per tone.

    The known pilot phase is removed separately at each time, retaining both
    signal and noise in RX units. With a static channel and equal pilot levels,
    the signal cancels and the independent noise difference has variance 2*N0.
    """
    if (
        rx.ndim != 4
        or pilots.ndim != 3
        or rx.shape[-2:] != pilots.shape[-2:]
        or not len(pilots)
        or not np.isfinite(pilots).all()
    ):
        raise ValueError("invalid receive grid or DMRS pilot layout")
    active = pilots != 0
    if (active.sum(axis=0) > 1).any() or not np.allclose(
        np.abs(pilots[active]), 1, atol=1e-6, rtol=0
    ):
        raise ValueError("DMRS differences require disjoint unit-modulus reference pilots")
    residuals = []
    for p, mask in zip(pilots, active, strict=True):
        symbols = np.flatnonzero(mask.any(axis=1))
        if len(symbols) != 2 or not np.array_equal(mask[symbols[0]], mask[symbols[1]]):
            raise ValueError("DMRS noise prior needs two pilots on the same tones per user")
        a, b = symbols
        tones = np.flatnonzero(mask[a])
        x = rx[:, :, a, tones].astype(np.complex128) * p[a, tones].conj()
        y = rx[:, :, b, tones].astype(np.complex128) * p[b, tones].conj()
        residuals.append(x - y)
    differences = np.ascontiguousarray(np.concatenate(residuals, axis=-1))
    variance = np.mean(np.abs(differences) ** 2, axis=(1, 2)) / 2
    if not np.isfinite(variance).all():
        raise ValueError("no finite DMRS noise estimate")
    return variance


def receiver_variance(rx, pilots, contract, *, injected=None):
    """Only an explicitly simulation-assisted receiver can access injection levels."""
    source = contract["source"]
    if source == "simulation_injected":
        if injected is None or np.shape(injected) != (len(rx),):
            raise ValueError("explicit simulation noise level required")
        return np.asarray(injected, dtype=np.float64)
    if injected is not None:
        raise ValueError("undeclared injection level passed to receiver")
    if source == "dmrs_difference":
        return dmrs_noise_variance(rx, pilots)
    if source == "thermal_calibration":
        return np.full(len(rx), contract["thermal_grid_variance"], dtype=np.float64)
    if source in ("none", "unused"):
        return np.zeros(len(rx), np.float64)
    raise ValueError("unknown receiver noise prior")

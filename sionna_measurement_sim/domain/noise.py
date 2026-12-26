"""Observation noise at the FFT bin and the public receiver's prior.

No propagation, PHY or file imports. This definition is shared by synthesis,
paired validation and standalone O-only QA.
"""

from __future__ import annotations

import math

import numpy as np

_BOLTZMANN = 1.380649e-23  # J/K
_T0 = 290.0  # standard source temperature defining receiver noise figure
_NOISE_KINDS = ("awgn", "thermal_noise")


def thermal_levels(effect, spacing_hz: float, protocol: str) -> dict:
    """Input-referred complex variance. HE uses mean useful-time power, NR per-RE."""
    temperature = effect.temperature_k + _T0 * math.expm1(
        effect.noise_figure_db * math.log(10) / 10
    )
    per_bin = _BOLTZMANN * 1000 * temperature * spacing_hz
    # HE uses a unitary 256-point FFT on physical samples. The NR grid uses
    # per-tone sqrt(mW) units. Oversampling is handled separately in the IQ path.
    factor = 256 if protocol == "wifi_he_su" else 1
    variance = factor * per_bin
    if not 0 < variance < math.inf:
        raise ValueError("thermal noise outside the representable power range")
    return {
        "reference_temperature_k": _T0,
        "system_temperature_k": temperature,
        "physical_bin_mw": per_bin,
        "grid_per_bin_mw_factor": factor,
        "thermal_grid_variance": variance,
    }


def noise_contract(spec) -> dict:
    """Declare injection separately from the scalar (if any) used for decoding."""
    kinds = [effect.kind for effect in spec.impairments]
    indices = [i for i, k in enumerate(kinds) if k in _NOISE_KINDS]
    if len(indices) > 1:
        raise ValueError("only one receive-noise injection is allowed")
    i = indices[0] if indices else None
    injection = kinds[i] if i is not None else "none"
    post = kinds[i + 1 :] if i is not None else []
    thermal = injection == "thermal_noise"
    policy = getattr(spec, "receiver_noise", "unused")
    if policy == "unused":
        source = "unused"
    elif policy == "injected":
        source = "simulation_injected"
    elif policy == "none" or (policy == "auto" and not indices):
        source = "none"
    elif policy == "auto" and thermal and all(k == "cfo" for k in post):
        # A deterministic phase rotation preserves circular white noise.
        source = "thermal_calibration"
    else:
        # Repeated DMRS must see the same effective, diagonal channel. Do
        # not interpret a changing phase or nonlinear distortion as AWGN.
        if (
            getattr(spec, "channel_evolution", "snapshot") == "path_doppler"
            or getattr(spec, "tx_effects", ())
            or any(k not in _NOISE_KINDS for k in kinds)
        ):
            raise ValueError(
                "no reliable scalar noise prior: DMRS differences require a static clean "
                "pilot channel; use receiver_noise=none or explicit simulation-only injected"
            )
        source = "dmrs_difference"
    result = {
        "version": 1,
        "policy": policy,
        "source": source,
        "injection": injection,
        "post_noise_effects": post,
        "reference": "receiver_input_thermal_per_bin"
        if thermal
        else "per_record_mean_active_RX_RE",
        "unit": "grid_complex_variance",
        "bin_bandwidth_hz": spec.spacing_hz,
    }
    if thermal:
        result.update(thermal_levels(spec.impairments[i], spec.spacing_hz, spec.protocol))
    return result


def validate_noise_recipe(spec, recipe: dict) -> dict | None:
    """Earlier V3 publications have neither the new prior nor a thermal model."""
    if "receiver_noise" not in recipe:
        if "receiver_noise" in recipe["spec"] or any(
            effect.kind == "thermal_noise" for effect in spec.impairments
        ):
            raise ValueError("missing receiver noise declaration")
        return None
    declared = noise_contract(spec)
    if (
        recipe["receiver_noise"] != declared
        or recipe.get("noise_reference") != declared["reference"]
    ):
        raise ValueError("receiver noise prior disagrees with recipe")
    return declared


def validate_noise_levels(contract, variance, prior):
    """Check the declared calibration on a block of frames. Never treat solver N0 as a prior."""
    needs_prior = contract is not None and contract["source"] != "unused"
    if (prior is not None) != needs_prior:
        raise ValueError("receiver noise prior field disagrees with declaration")
    if contract is None:
        return
    source = contract["source"]
    thermal = contract.get("thermal_grid_variance", 0.0)
    if contract["injection"] != "awgn" and not np.allclose(variance, thermal, rtol=1e-12, atol=0.0):
        raise ValueError("physical noise variance disagrees with injection")
    levels = {"thermal_calibration": thermal, "simulation_injected": variance, "none": 0.0}
    if source in levels and not np.allclose(prior, levels[source], rtol=1e-12, atol=0.0):
        raise ValueError("receiver noise prior disagrees with declared source")

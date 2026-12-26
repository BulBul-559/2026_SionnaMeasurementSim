"""Ordered deterministic transmitter effects on the signed TX sample clock."""

from __future__ import annotations

import numpy as np

from sionna_measurement_sim.phy.iq_effects import _validate, _value, apply_iq_effect

_MAX_ID = np.iinfo(np.int64).max


def _chain(effects) -> list[dict]:
    if not isinstance(effects, (tuple, list)) or not effects:
        raise ValueError("each transmitter needs a nonempty effects list")
    result = []
    for spec in effects:
        if not isinstance(spec, dict) or not isinstance(spec.get("kind"), str):
            raise ValueError("each TX effect needs a kind")
        params = dict(spec)
        kind = params.pop("kind")
        if kind not in {"cfo", "iq_imbalance", "clip"}:
            raise ValueError(f"unsupported TX effect: {kind}")
        values = _validate(kind, params)
        if kind == "clip" and values["amplitude"] <= 0:
            raise ValueError("clip amplitude must be positive")
        if kind == "iq_imbalance":
            with np.errstate(over="ignore", under="ignore"):
                gain = np.power(10.0, values["gain_db"] / 20.0)
            if not 0 < gain < np.inf:
                raise ValueError("TX IQ gain cannot be represented")
        result.append({"kind": kind, **values})
    return result


def _prepare_tx(tx_ids, tx_effects, shape) -> tuple[np.ndarray | None, list[dict]]:
    """Pin ordered port identities and normalize UE recipes independent of list order."""
    if not isinstance(tx_effects, (tuple, list)):
        raise ValueError("tx_effects must be a sequence")
    if tx_ids is None:
        if tx_effects:
            raise ValueError("TX effects require tx_ids")
        return None, []
    # NumPy silently promotes mixed lists such as [[True, 4]] to integer IDs.
    if not isinstance(tx_ids, np.ndarray) and any(
        isinstance(i, (bool, np.bool_)) for i in np.asarray(tx_ids, dtype=object).flat
    ):
        raise ValueError("tx_ids cannot contain booleans")
    ids = np.asarray(tx_ids)
    if (
        ids.shape != shape
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or int(ids.max()) > _MAX_ID
    ):
        raise ValueError("tx_ids must be non-negative int64 IDs with shape [record,tx]")
    ids = ids.astype(np.int64, copy=True)
    ids.flags.writeable = False
    chains = {}
    for item in tx_effects:
        if not isinstance(item, dict) or set(item) != {"tx_id", "effects"}:
            raise ValueError("expected one tx_id and effects list per transmitter")
        tx = item["tx_id"]
        if (
            isinstance(tx, bool)
            or not isinstance(tx, (int, np.integer))
            or not 0 <= int(tx) <= _MAX_ID
        ):
            raise ValueError("tx_id must be a non-negative int64 ID")
        tx = int(tx)
        if tx in chains:
            raise ValueError(f"duplicate TX effect chain for tx_id={tx}")
        # A configured UE may occur only in a different block. Validate it anyway.
        chains[tx] = _chain(item["effects"])
    return ids, [{"tx_id": tx, "effects": chains[tx]} for tx in sorted(chains)]


def apply_tx_effects(
    samples: np.ndarray,
    *,
    first_sample: int,
    sample_rate_hz: float,
    tx_ids: np.ndarray,
    tx_effects: list[dict] | tuple[dict, ...],
) -> np.ndarray:
    """Apply per-UE effects to an independent copy, after CP insertion and before FIR.

    Repeated physical IDs share parameters and the same phase clock. Each
    port's signal is processed separately, with no normalization or mixing.
    """
    if isinstance(first_sample, bool) or not isinstance(first_sample, (int, np.integer)):
        raise ValueError("first_sample must be an integer")
    rate = _value("sample_rate_hz", sample_rate_hz)
    if rate <= 0:
        raise ValueError("sample rate must be positive")
    source = np.asarray(samples)
    if source.ndim != 3 or min(source.shape) == 0 or source.dtype.kind not in "ciuf":
        raise ValueError("expected numeric nonempty TX [record,tx,sample]")
    output = source.astype(np.complex128, copy=True)
    if not np.isfinite(output).all():
        raise ValueError("non-finite TX samples")
    ids, chains = _prepare_tx(tx_ids, tx_effects, output.shape[:2])
    for item in chains:
        mask = ids == item["tx_id"]
        if not mask.any():
            continue
        block = output[mask][:, None, :]
        for effect in item["effects"]:
            block = apply_iq_effect(block, first_sample=first_sample, sample_rate_hz=rate, **effect)
        output[mask] = block[:, 0, :]
    if not np.isfinite(output).all():
        raise ValueError("non-finite TX effect output")
    return output

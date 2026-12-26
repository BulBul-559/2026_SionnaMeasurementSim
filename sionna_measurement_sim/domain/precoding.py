"""Single-UE codebook invariants shared by PHY, storage, scoring and training."""

from __future__ import annotations

import hashlib

import numpy as np


def validate_codebook(ports, layers, tpmi, order):
    counts = {(2, 1): 6, (2, 2): 3, (4, 1): 28, (4, 2): 22, (4, 3): 7, (4, 4): 5}
    if not all(type(x) is int for x in (ports, layers, tpmi)) or not 0 <= tpmi < counts.get(
        (ports, layers), 0
    ):
        raise ValueError("unsupported SU-MIMO ports, layers or TPMI")
    if order is not None and (
        not all(type(x) is int for x in order) or sorted(order) != list(range(ports))
    ):
        raise ValueError("port_order must permute the physical TX ports")


def pilot_ports(layers: int) -> np.ndarray:
    # Use disjoint combs for two layers. Additional layers share a comb by FD-OCC.
    return np.asarray([0, 2] if layers == 2 else range(layers), dtype=np.int32)


def validate_precoder(precoder, layers):
    w = np.asarray(precoder)
    if (
        w.ndim != 2
        or w.shape[0] not in (2, 4)
        or w.shape[1] != layers
        or not 1 <= layers <= w.shape[0]
        or w.dtype.kind != "c"
        or not np.all(np.isfinite(w))
        or not np.isclose(np.linalg.norm(w), 1, rtol=1e-6)
        or np.linalg.matrix_rank(w) != layers
    ):
        raise ValueError("invalid unit-power precoder")
    return w


def matrix_digest(precoder):
    return hashlib.sha256(np.asarray(precoder, dtype="<c16").tobytes()).hexdigest()


def effective_channel(cfr, precoder):
    """Apply the spatial map once, retaining arbitrary leading sample axes."""
    h, w = np.asarray(cfr), np.asarray(precoder)
    if h.ndim < 3 or h.dtype.kind != "c" or w.ndim != 2 or h.shape[-2] != w.shape[0]:
        raise ValueError("physical channel and precoder axes disagree")
    validate_precoder(w, w.shape[1])
    return np.einsum("...rtf,tl->...rlf", h, w, dtype=np.complex128)

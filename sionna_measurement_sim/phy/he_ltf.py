"""Known-timing HE SU 20 MHz, one stream, one 4x HE-LTF with 3.2 us GI.

Sign order is increasing active subcarrier number, 1 means +1, 0 means -1.
Derived with scripts/export_wifi_he_su_20mhz_4x_ltf.m (R2025a WLAN Toolbox).
This limited pilot model neither detects packets nor generates a payload.
"""

from __future__ import annotations

import numpy as np

from sionna_measurement_sim.phy.offline_grid import Frame, Reception

FFT_SIZE = 256
CP_LENGTH = 64
SPACING_HZ = 78125
ACTIVE_BINS = tuple(range(-122, -1)) + tuple(range(2, 123))
_SIGN_BITS = (
    "0010101110111001000001100001101011110100110111100100011110110"
    "0001001101000010100000011000001001110111010100000111000101110"
    "1010110111001001010111011100100000110000001010000101100100001"
    "10111111101100001001101000010100111100111110110001000101011"
)


def training_tones() -> np.ndarray:
    return np.fromiter((1.0 if bit == "1" else -1.0 for bit in _SIGN_BITS), np.float64).astype(
        np.complex128
    )


def field_iq() -> np.ndarray:
    """Time-domain HE-LTF, no windowing. Unit mean power before the guard interval."""
    grid = np.zeros(FFT_SIZE, np.complex128)
    grid[np.asarray(ACTIVE_BINS) + FFT_SIZE // 2] = training_tones()
    symbol = np.fft.ifft(np.fft.ifftshift(grid)) * FFT_SIZE / np.sqrt(len(ACTIVE_BINS))
    return np.concatenate([symbol[-CP_LENGTH:], symbol])


def estimate_he_ltf(rx: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Y/X on the 242 active training tones only. No label or validity input."""
    if rx.ndim != 4 or rx.shape[1:] != (1, 1, 242) or reference.shape != (242,):
        raise ValueError("expected SISO 20 MHz 4x HE-LTF")
    if not np.isfinite(reference).all() or (reference == 0).any():
        raise ValueError("invalid known HE-LTF")
    return rx / reference


def he_frame(tx_power_dbm: float) -> Frame:
    # Unitary centered IFFT with guards. Power is mean time-domain mW without GI.
    scale = np.sqrt(FFT_SIZE / len(ACTIVE_BINS)) * 10.0 ** (tx_power_dbm / 20.0)
    pilots = training_tones()
    reference = pilots * scale
    mask = np.ones((1, 242), bool)

    def receive(rx, n0):
        est = estimate_he_ltf(rx, reference)
        return Reception(
            est,
            {"measured": mask, "interpolated": ~mask, "extrapolated": ~mask},
            np.isfinite(est).all(axis=(1, 2, 3)),
            {},
        )

    return Frame(
        reference[None, None, None],
        pilots[None, None],
        mask,
        np.zeros((1, 1), np.int32),
        np.array([scale]),
        0,
        "he_su_20_4x_ltf_ls_v1",
        receive,
    )

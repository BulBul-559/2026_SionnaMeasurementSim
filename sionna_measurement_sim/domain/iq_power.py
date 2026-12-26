"""Physical peak-power limits for V3 complex baseband receiver samples."""

from math import sqrt
from numbers import Integral, Real

_NR = ("nr_srs", "nr_srs_joint", "nr_pusch", "nr_pusch_joint", "nr_pusch_mimo")


def clip_amplitude(protocol: str, fft_size: int, peak_power_dbm: float) -> float:
    """Return the radial IQ limit for one receive antenna, before any later effects.

    Supply the configured base FFT length, not the oversampled transform size.
    NR calibrates each grid tone in sqrt(mW). Its unitary IFFT divides the
    physical envelope by sqrt(fft_size). HE already uses sqrt(mW) in time.
    """
    if not isinstance(protocol, str) or protocol not in (*_NR, "wifi_he_su"):
        raise ValueError("unsupported IQ protocol")
    if (
        isinstance(fft_size, bool)
        or not isinstance(fft_size, Integral)
        or not 1 <= fft_size <= 65536
    ):
        raise ValueError("fft_size must be a base FFT integer in [1, 65536]")
    if protocol == "wifi_he_su" and fft_size != 256:
        raise ValueError("wifi_he_su requires base fft_size=256")
    if (
        isinstance(peak_power_dbm, bool)
        or not isinstance(peak_power_dbm, Real)
        or not -200 <= peak_power_dbm <= 200
    ):
        raise ValueError("peak_power_dbm must be finite and in [-200, 200]")
    peak_mw = 10.0 ** (float(peak_power_dbm) / 10.0)
    return sqrt(peak_mw / int(fft_size) if protocol in _NR else peak_mw)

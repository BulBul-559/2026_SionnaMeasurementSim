"""Reproducible complex noise on a receive grid, independent of propagation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridAWGN:
    """SNR is per link and snapshot, averaged over active REs and RX antennas."""

    snr_db: float | None
    seed: int
    trial_id: int
    frame_id: int = 0
    absolute_variance: float | None = None
    version = "rx_grid_awgn_v1"
    iq_version = "rx_iq_awgn_v2"

    def __post_init__(self):
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")

        if (self.snr_db is None) == (self.absolute_variance is None):
            raise ValueError("specify a relative SNR or a fixed variance")
        if self.absolute_variance is not None and not 0 < self.absolute_variance < np.inf:
            raise ValueError("invalid absolute noise variance")

    def stream(self, name: str) -> str:
        """Frame zero keeps the original draws. Other frames get a distinct namespace."""
        if self.absolute_variance is not None:
            name = name.replace("awgn", "thermal_noise")
        return name if not self.frame_id else f"{name}_frame_{self.frame_id}"

    def _key(self, name, scene, link, snapshot):
        base = f"{self.stream(name)}/{scene}/{int(link)}/{int(snapshot)}"
        return f"{base}/{self.trial_id}/{self.seed}"

    def variance(
        self, grid: np.ndarray, active: np.ndarray, *, stable_records: bool = True
    ) -> np.ndarray:
        if (
            grid.ndim != 4
            or active.dtype.kind != "b"
            or grid.shape[2:] != active.shape
            or not active.any()
        ):
            raise ValueError("invalid receive resource mask")
        if self.absolute_variance is not None:
            return np.full(len(grid), self.absolute_variance, dtype=np.float64)
        selected = grid[:, :, active].astype(np.complex128)
        if stable_records:
            # Boolean indexing changes strides with batch size. Reduce each
            # record in the same order, even for one-element batches.
            selected = np.ascontiguousarray(selected)
        power = np.mean(abs(selected) ** 2, axis=(1, 2))
        return power * 10.0 ** (-self.snr_db / 10)

    def apply(
        self,
        grid: np.ndarray,
        active: np.ndarray,
        scene_ids: np.ndarray,
        links: np.ndarray,
        snapshots: np.ndarray,
    ) -> np.ndarray:
        """Grid axes are record, rx_antenna, symbol, frequency. Paired SNRs share draws."""
        return self.add_noise(grid, self.variance(grid, active), scene_ids, links, snapshots)

    def add_iq_noise(
        self, samples, variance, scene_ids, links, snapshots, *, first_sample, record_bounds
    ):
        """AWGN v2 for complete records with a signed sample clock.

        Per antenna, use independent draws indexed 0,1,... and -1,-2,...
        Storage padding is not a physical sample and stays silent.
        """
        n = len(samples)
        bounds = np.asarray(record_bounds)
        if (
            samples.ndim != 3
            or bounds.shape != (n, 2)
            or bounds.dtype.kind != "i"
            or not (len(links) == len(snapshots) == len(scene_ids) == n)
        ):
            raise ValueError("expected one IQ clock and noise key per record")
        variance = np.asarray(variance)
        if variance.shape != (n,) or not np.isfinite(variance).all() or (variance < 0).any():
            raise ValueError("invalid IQ noise level")
        lo, hi = bounds.T
        if (
            np.any(lo < first_sample)
            or np.any(hi > first_sample + samples.shape[-1])
            or np.any(lo > 0)
            or np.any(hi <= 0)
        ):
            raise ValueError("invalid IQ record bounds")
        output = samples.copy()
        origin = -int(first_sample)
        for i, (scene, link, snapshot) in enumerate(zip(scene_ids, links, snapshots, strict=True)):
            key = self._key(self.iq_version, scene, link, snapshot)
            sigma = np.sqrt(variance[i] / 2)
            for port in range(samples.shape[1]):
                for sign, length in ((-1, -int(lo[i])), (1, int(hi[i]))):
                    if not length:
                        continue
                    token = f"{key}/{port}/{sign}".encode()
                    seed = int.from_bytes(hashlib.sha256(token).digest(), "big")
                    z = np.random.default_rng(seed).standard_normal((length, 2))
                    noise = sigma * (z[:, 0] + 1j * z[:, 1])
                    if sign < 0:
                        output[i, port, origin - length : origin] += noise[::-1]
                    else:
                        output[i, port, origin : origin + length] += noise
        return output

    def add_noise(self, grid, variance, scene_ids, links, snapshots, *, domain="grid"):
        """Complex variance in the chosen domain. IQ uses a unitary transform."""
        if not (len(grid) == len(links) == len(snapshots) == len(scene_ids) == len(variance)):
            raise ValueError("one noise key required per receive signal")
        if not np.isfinite(variance).all() or (np.asarray(variance) < 0).any():
            raise ValueError("invalid noise level")
        version = {"grid": self.version, "iq": "rx_iq_awgn_v1"}[domain]
        # A calibrated floor can be smaller than one complex64 step on a strong
        # link. Preserve the historical dtype (and draws) for relative AWGN.
        output = grid.astype(np.complex128) if self.absolute_variance is not None else grid.copy()
        for i, (scene, link, snapshot) in enumerate(zip(scene_ids, links, snapshots, strict=True)):
            key = self._key(version, scene, link, snapshot)
            rng = np.random.default_rng(
                int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
            )
            sigma = np.sqrt(variance[i] / 2)
            draws = rng.standard_normal((*grid[i].shape, 2))
            output[i] += sigma * (draws[..., 0] + 1j * draws[..., 1])
        return output

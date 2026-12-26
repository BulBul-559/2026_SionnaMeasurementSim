"""Published stage references and numerical results, independent of RT and HDF5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TruthRef:
    directory: Path
    truth_id: str
    manifest_sha256: str


@dataclass(frozen=True)
class ObsRef:
    directory: Path
    obs_id: str
    manifest_sha256: str
    truth_id: str
    truth_manifest_sha256: str


@dataclass(frozen=True)
class TruthData:
    """One homogeneous set of links. Paths are relative to the truth root."""

    fields: dict[str, np.ndarray]
    recipe: dict[str, Any]
    products: tuple[str, ...]


@dataclass(frozen=True)
class ObservationData:
    """Public measurements only. The parent reference stays outside receiver inputs."""

    fields: dict[str, np.ndarray]
    recipe: dict[str, Any]
    parent: TruthRef

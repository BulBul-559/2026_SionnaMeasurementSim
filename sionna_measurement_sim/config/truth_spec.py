"""A. Truth-only requests, without protocol, receiver or impairment definitions."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from sionna_measurement_sim.config.schema import InputConfig, RTConfig
from sionna_measurement_sim.config.stage_recipe import Recipe
from sionna_measurement_sim.domain.channel_ops import GridLayout


class Array(Recipe):
    num_rows: int = Field(1, ge=1)
    num_cols: int = Field(1, ge=1)
    vertical_spacing_lambda: float = Field(0.5, gt=0)
    horizontal_spacing_lambda: float = Field(0.5, gt=0)
    pattern: Literal["iso", "tr38901", "hw_dipole"] = "iso"
    polarization: Literal["V", "H", "single", "cross"] = "V"
    orientation_mode: Literal["fixed", "look_at_first_peer", "look_at_centroid"] = "fixed"
    orientation_rad: tuple[float, float, float] = (0, 0, 0)


class Solver(RTConfig):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    engine: Literal["sionna_rt"] = "sionna_rt"
    # Freeze the installed PathSolver defaults in the normalized V3 request.
    samples_per_src: int = Field(1_000_000, strict=True, ge=1)
    max_num_paths_per_src: int = Field(1_000_000, strict=True, ge=1)
    # Preserve absolute gain. A normalized measurement is a separate derived view.
    normalize_cfr: Literal[False] = False
    normalize_delays: Literal[False] = False


class Grid(Recipe):
    carrier_hz: float = Field(gt=0)
    spacing_hz: float = Field(gt=0)
    count: int = Field(ge=1)
    layout: GridLayout = "centered_fft"
    frequencies_hz: tuple[float, ...] | None = None

    @model_validator(mode="after")
    def valid_axis(self) -> Self:
        if self.frequencies_hz is not None:
            f = self.frequencies_hz
            if (
                len(f) != self.count
                or min(f) <= 0
                or any(a >= b for a, b in zip(f, f[1:], strict=False))
            ):
                raise ValueError(
                    "explicit frequencies must be positive, increasing and match count"
                )
            if max(abs(v - self.carrier_hz) for v in f) > self.spacing_hz * self.count / 2:
                raise ValueError("frequency outside declared band")
        elif self.carrier_hz <= self.spacing_hz * (self.count // 2):
            raise ValueError("non-positive physical frequency")
        return self


class TruthSpec(Recipe):
    input: InputConfig
    ue_indices: tuple[int, ...] | None = None
    grid: Grid
    direction: Literal["uplink", "downlink"] = "uplink"
    bs: Array = Field(default_factory=Array)
    ue: Array = Field(default_factory=Array)
    rt: Solver = Field(default_factory=Solver)
    seed: int = Field(1, ge=0)
    snapshots: int = Field(1, ge=1)
    sampling_hz: float = Field(0, ge=0)
    bs_velocity_mps: tuple[float, float, float] = (0, 0, 0)
    ue_velocity_mps: tuple[float, float, float] = (0, 0, 0)
    products: tuple[Literal["cfr", "cir", "labels", "paths"], ...] = ("cfr",)

    @model_validator(mode="after")
    def check_physics(self) -> Self:
        if not self.input.scene_id.strip() or not self.input.coordinate_system.strip():
            raise ValueError("non-empty scene and coordinate identifiers required")
        indices = self.ue_indices
        if indices is not None and (
            not indices
            or tuple(sorted(set(indices))) != indices
            or indices[0] < 0
            or indices[-1] >= self.input.max_ue
        ):
            raise ValueError("ue_indices must increase strictly within the configured UE range")
        if self.snapshots > 1 and self.sampling_hz <= 0:
            raise ValueError("multiple snapshots require sampling_hz > 0")
        if not self.products or len(set(self.products)) != len(self.products):
            raise ValueError("select one or more distinct truth products")
        receiver = self.bs if self.direction == "uplink" else self.ue
        if receiver.orientation_mode != "fixed":
            raise ValueError("automatic pointing is supported on transmitters only")
        if self.input.label_schema != "simplesionna_v1":
            raise ValueError("unsupported label schema")
        return self

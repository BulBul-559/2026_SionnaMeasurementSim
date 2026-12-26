"""B. Observation requests and compatibility imports for historical V3 callers."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, StrictInt, field_validator, model_serializer, model_validator

from sionna_measurement_sim.config.schema import SRSConfig
from sionna_measurement_sim.config.stage_recipe import Recipe
from sionna_measurement_sim.config.truth_spec import (
    Array as Array,
)
from sionna_measurement_sim.config.truth_spec import (
    Grid as Grid,
)
from sionna_measurement_sim.config.truth_spec import (
    Solver as Solver,
)
from sionna_measurement_sim.config.truth_spec import (
    TruthSpec as TruthSpec,
)


class Noise(Recipe):
    kind: Literal["awgn"]
    snr_db: float = Field(ge=-200, le=200)
    frame_scope: Literal["independent", "paired"] = "independent"


class ThermalNoise(Recipe):
    """Antenna noise temperature in K and receiver NF referenced to 290 K."""

    kind: Literal["thermal_noise"]
    temperature_k: float = Field(290.0, gt=0)
    noise_figure_db: float = Field(0.0, ge=0, le=200)
    frame_scope: Literal["independent", "paired"] = "independent"


class CarrierOffset(Recipe):
    kind: Literal["cfo"]
    hz: float
    phase_rad: float = 0


class SamplingClock(Recipe):
    kind: Literal["clock"]
    ppm: float = Field(0, gt=-1e6)
    delay_samples: float = 0


class BandlimitedClock(Recipe):
    """Finite windowed-sinc sample clock. Legacy 'clock' stays linear."""

    kind: Literal["clock_sinc"]
    ppm: float = Field(0, ge=-1000, le=1000)
    delay_samples: float = 0


class Imbalance(Recipe):
    kind: Literal["iq_imbalance"]
    gain_db: float
    phase_rad: float


class Clip(Recipe):
    kind: Literal["clip"]
    amplitude: float = Field(gt=0)


class PowerClip(Recipe):
    """Radial clipping at a physical peak power per receive antenna."""

    kind: Literal["clip_power"]
    peak_power_dbm: float = Field(ge=-200, le=200)


class IQOptions(Recipe):
    oversampling: Literal[1, 2, 4] = 1
    fft_size: int = Field(ge=1, le=65536)
    cp_length: int | tuple[int, ...]
    half_width: int = Field(16, ge=1, le=1024)
    window_offset: int | None = None

    @model_validator(mode="after")
    def valid_prefix(self) -> Self:
        cp = self.cp_length if isinstance(self.cp_length, tuple) else (self.cp_length,)
        if not cp or min(cp) < 0 or max(cp) > self.fft_size:
            raise ValueError("invalid cyclic prefix")
        return self


class TransmitterEffects(Recipe):
    """An ordered post-CP waveform chain for one physical UE (all its ports)."""

    tx_id: int = Field(ge=0, strict=True)
    effects: tuple[CarrierOffset | Imbalance | Clip, ...] = Field(min_length=1)


class GridObservation(Recipe):
    channel_evolution: Literal["snapshot", "path_doppler"] = "snapshot"
    tx_effects: tuple[TransmitterEffects, ...] = ()

    @field_validator("tx_effects")
    @classmethod
    def canonical_tx(cls, chains):
        return tuple(sorted(chains, key=lambda item: item.tx_id))

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        result = handler(self)
        # Preserve identities of existing V3 recipes and resumable plans.
        if not self.tx_effects:
            result.pop("tx_effects", None)
        if self.channel_evolution == "snapshot":
            result.pop("channel_evolution", None)
        return result

    def transmitter_contract(self):
        if not self.tx_effects:
            return None
        return {
            "version": 1,
            "point": "after_cp_before_fir",
            "origin": "tx_frame_sample_zero",
            "device_key": "tx_id",
            "chains": [v.model_dump(mode="json") for v in self.tx_effects],
        }

    spacing_hz: float = Field(gt=0)
    iq: IQOptions | None = None
    tx_power_dbm: float = Field(0, ge=-200, le=200)
    seed: int = Field(1, ge=0)
    trial_id: int = Field(0, ge=0)
    impairments: tuple[
        Noise
        | ThermalNoise
        | CarrierOffset
        | SamplingClock
        | BandlimitedClock
        | Imbalance
        | Clip
        | PowerClip,
        ...,
    ] = ()
    save_rx: bool = False

    @model_validator(mode="after")
    def check_noise(self) -> Self:
        if self.channel_evolution == "path_doppler" and self.iq is None:
            raise ValueError("path Doppler requires IQ")
        if self.tx_effects and self.iq is None:
            raise ValueError("TX effects require IQ")
        if len({x.tx_id for x in self.tx_effects}) != len(self.tx_effects):
            raise ValueError("duplicate TX chain")
        kinds = [op.kind for op in self.impairments]
        noise_count = sum(k in ("awgn", "thermal_noise") for k in kinds)
        if not self.iq and len(kinds) != noise_count:
            raise ValueError("continuous receiver effects require IQ")
        if noise_count > 1:
            raise ValueError("a receiver may inject relative or thermal noise only once")
        return self


class WifiSpec(GridObservation):
    protocol: Literal["wifi_he_su"]
    spacing_hz: Literal[78125] = 78125
    ltf_type: Literal[4] = 4
    gi_us: Literal[3.2] = 3.2

    @model_validator(mode="after")
    def check_iq(self) -> Self:
        if self.iq and (self.iq.fft_size != 256 or self.iq.cp_length not in (64, (64,))):
            raise ValueError("HE-LTF requires 256 bins and 64 GI samples")
        return self


class NRGrid(GridObservation):
    num_prb: int = Field(ge=1)

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if self.iq and self.iq.fft_size < 12 * self.num_prb:
            raise ValueError("FFT smaller than allocation")
        return self


class ObservationSpec(NRGrid):
    protocol: Literal["nr_srs"]
    srs: SRSConfig = Field(default_factory=SRSConfig)
    interpolation: Literal["none", "linear"] = "none"

    @model_validator(mode="after")
    def supported_modes(self) -> Self:
        if self.srs.multiuser.enabled or self.srs.power_control.enabled:
            raise ValueError("independent SRS requires single-user fixed-power resources")
        return self


class PuschParameters(Recipe):
    mcs_index: int = Field(default=14, ge=0, le=28)
    mcs_table: Literal[1] = 1
    dmrs_config_type: Literal[1] = 1
    dmrs_length: Literal[1] = 1
    dmrs_additional_position: Literal[1] = 1
    num_cdm_groups_without_data: Literal[2] = 2


class PuschSpec(NRGrid):
    protocol: Literal["nr_pusch"]
    spacing_hz: Literal[15000, 30000, 60000] = 30000
    pusch: PuschParameters = Field(default_factory=PuschParameters)
    receiver_noise: Literal["auto", "dmrs", "none", "injected"] = "auto"


class MimoPuschSpec(PuschSpec):
    protocol: Literal["nr_pusch_mimo"]
    tx_ports: Literal[2, 4]
    layers: int = Field(strict=True, ge=1, le=4)
    tpmi: int = Field(strict=True, ge=0)
    port_order: tuple[StrictInt, ...] | None = None

    @model_validator(mode="after")
    def check_mimo(self) -> Self:
        from sionna_measurement_sim.domain.precoding import validate_codebook

        validate_codebook(self.tx_ports, self.layers, self.tpmi, self.port_order)
        return self


class JointSrsSpec(ObservationSpec):
    protocol: Literal["nr_srs_joint"]
    groups: tuple[tuple[int, int], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def fixed_comb(self) -> Self:
        if self.srs != SRSConfig():
            raise ValueError("two-user sounding fixes the SRS comb and slot")
        return self


class JointPuschSpec(PuschSpec):
    protocol: Literal["nr_pusch_joint"]
    groups: tuple[tuple[int, int], ...] = Field(min_length=1)


ObservationRecipe = (
    ObservationSpec | PuschSpec | WifiSpec | JointSrsSpec | JointPuschSpec | MimoPuschSpec
)


def parse_observation(recipe: dict) -> ObservationRecipe:
    from typing import Annotated

    from pydantic import TypeAdapter

    return TypeAdapter(
        Annotated[ObservationRecipe, Field(discriminator="protocol")]
    ).validate_python(recipe)

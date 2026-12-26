"""Match a validated observation artifact to the parent plan, without running the PHY."""

from __future__ import annotations

from collections.abc import Iterator

import h5py
import numpy as np

from sionna_measurement_sim.config.stages import ObservationRecipe, parse_observation
from sionna_measurement_sim.domain.channel_ops import frequency_indices
from sionna_measurement_sim.domain.noise import validate_noise_levels, validate_noise_recipe
from sionna_measurement_sim.domain.observation_index import FrameIndex, frame_ranges, plan_frames
from sionna_measurement_sim.io.stage_contract import response_port_count


def _check_grid(t: h5py.File, o: h5py.File, recipe: dict, spec: ObservationRecipe) -> None:
    """Validate the physical reference and the declared sampling rule using axes only."""
    if t["links/direction"].asstr()[()] != "uplink":
        raise ValueError("observation requires uplink truth")
    fc = t["axes/carrier_hz"][()]
    if fc != o["axes/carrier_hz"][()] or not np.array_equal(
        t["axes/time_s"][:], o["axes/time_s"][:]
    ):
        raise ValueError("observation carrier/time alignment")
    frequencies = o["axes/frequencies_hz"][:]
    if (
        o["resources/protocol"].asstr()[()] != spec.protocol
        or o["resources/spacing_hz"][()] != spec.spacing_hz
        or ("signal/rx_grid" in o) != spec.save_rx
        or ("signal/rx_iq" in o) != bool(spec.iq)
    ):
        raise ValueError("observation resources disagree with recipe")
    if spec.protocol == "wifi_he_su":
        if fc not in (2412e6, 2437e6, 2462e6):
            raise ValueError("unsupported HE carrier")
    elif len(frequencies) != spec.num_prb * 12:
        raise ValueError("observation grid size disagrees with recipe")
    if np.max(abs(frequencies - fc)) > t["axes/bandwidth_hz"][()] / 2 + 1e-5:
        raise ValueError("observation outside the published band")

    if spec.channel_evolution == "path_doppler":
        from sionna_measurement_sim.io.channel_source import require_doppler

        require_doppler(t)
    source = recipe.get("source")
    if source == "exact_cfr":
        if spec.iq or spec.protocol.startswith("nr_pusch") or "channel/cfr" not in t:
            raise ValueError("invalid exact_cfr source")
        frequency_indices(t["axes/frequencies_hz"][:], frequencies)
    elif source != ("cir_fir" if spec.iq else "sampled_cir") or "channel/cir" not in t:
        raise ValueError("invalid parent CIR source")

    if spec.iq:
        sampling = o["sampling"]
        factor = spec.iq.oversampling
        cp = sampling["cp_length"][:]
        expected = np.broadcast_to(np.asarray(spec.iq.cp_length) * factor, cp.shape)
        clock = "record_v2" if "record_bounds" in sampling else "batch_v1"
        if (
            sampling["oversampling"][()] != factor
            or sampling["fft_size"][()] != factor * spec.iq.fft_size
            or not np.array_equal(cp, expected)
            or recipe.get("iq_clock", "batch_v1") != clock
        ):
            raise ValueError("IQ clock disagrees with recipe")


def _check_ports(t: h5py.File, o: h5py.File, spec: ObservationRecipe) -> None:
    rx, tx = (response_port_count(t, role) for role in ("rx", "tx"))
    joint = spec.protocol.endswith("_joint")
    mimo = spec.protocol == "nr_pusch_mimo"
    if mimo and (
        tx != spec.tx_ports
        or rx < spec.layers
        or o["resources/precoder"].shape != (tx, spec.layers)
    ):
        raise ValueError("MIMO TX port or RX layer mismatch")
    if (
        (joint and tx != 1)
        or (spec.protocol == "nr_pusch_joint" and rx != 2)
        or (spec.protocol in ("nr_pusch", "wifi_he_su") and (rx, tx) != (1, 1))
        or o["estimates/cfr"].shape[1:3] != (rx, 2 if joint else spec.layers if mimo else tx)
    ):
        raise ValueError("observation and parent port axes disagree")
    if spec.protocol == "nr_srs":
        ports = spec.srs.ports
        expected = ports.port_tx_ant_map
        n = ports.num_srs_ports or (len(expected) if expected else tx)
        if o["resources/port_map"].shape != (n, spec.srs.num_srs_symbols):
            raise ValueError("SRS port count disagrees with recipe")
        if expected is None:
            expected = np.broadcast_to(np.arange(n)[:, None], (n, spec.srs.num_srs_symbols))
        if not np.array_equal(o["resources/port_map"][:], expected):
            raise ValueError("SRS port mapping disagrees with recipe")


def _block(base: FrameIndex, ids: np.ndarray, nt: int, nl: int, groups) -> FrameIndex:
    # Independent order: snapshot, link. Joint order: group, snapshot, receiver.
    # IDs are global to the original plan, including for a cropped observation.
    members = None
    if base.joint:
        receivers = len(base.snapshots) // len(groups)
        group, offset = np.divmod(ids, nt * receivers)
        snapshots, rx = np.divmod(offset, receivers)
        rows = group * receivers + rx
        members = snapshots[:, None] * nl + base.member_rows[rows]
    else:
        snapshots, rows = np.divmod(ids, nl)
    fields = {key: values[rows] for key, values in base.index.items()}
    fields["index/observation_id"] = ids
    fields["index/snapshot_id"] = snapshots
    return FrameIndex(fields, base.scenes[rows], base.noise_keys[rows], members)


def planned_ids(recipe: dict, count: int, *, size: int | None = None) -> range | list[int]:
    """IDs retained in publication order. Parent-free checks cannot infer the full size."""
    if "selected_observation_ids" not in recipe:
        if size is not None and count != size:
            raise ValueError("incomplete observation plan")
        return range(count)
    selection = recipe["selected_observation_ids"]
    upper = 2**63 if size is None else size
    if (
        not isinstance(selection, list)
        or len(selection) != count
        or any(type(i) is not int or not 0 <= i < upper for i in selection)
    ):
        raise ValueError("invalid selected_observation_ids")
    return selection


def check_transmitter(o: h5py.File, recipe: dict, spec: ObservationRecipe) -> None:
    """Check the declared transmitter without opening T or loading the PHY."""
    if spec.channel_evolution == "path_doppler":
        if (
            recipe.get("propagation") != "rx_time_doppler_v1"
            or recipe.get("scope") != "samplewise_frozen_geometry"
            or recipe.get("time_reference") != "tx_cp_start"
        ):
            raise ValueError("inconsistent Doppler observation clock")
    elif "time_reference" in recipe or recipe.get("propagation") == "rx_time_doppler_v1":
        raise ValueError("unexpected Doppler observation clock")
    if recipe.get("transmitter") != spec.transmitter_contract():
        raise ValueError("TX chain disagrees with transmitter contract")
    if spec.protocol == "nr_pusch_mimo":
        from sionna_measurement_sim.domain.precoding import matrix_digest

        if recipe.get("channel_reference") != "effective_hw" or recipe.get(
            "precoder_sha256"
        ) != matrix_digest(o["resources/precoder"][:]):
            raise ValueError("MIMO reference disagrees with recipe")
        if o["resources/precoder"].shape != (spec.tx_ports, spec.layers):
            raise ValueError("MIMO transmitter axes disagree with recipe")
    elif "channel_reference" in recipe or "precoder_sha256" in recipe:
        raise ValueError("unexpected MIMO reference")


def aligned_frames(
    t: h5py.File, o: h5py.File, recipe: dict, *, block_frames: int = 4096
) -> Iterator[tuple[slice, FrameIndex]]:
    """Reconstruct each validated block in O order using one snapshot of link metadata.

    Call after validate_stage, which checks global observation ID uniqueness. Full
    coverage follows from uniqueness, cardinality and ID bounds. An explicit crop
    must equal the ordered list of original plan IDs bound into the O recipe.
    """
    spec = parse_observation(recipe["spec"])
    check_transmitter(o, recipe, spec)
    _check_grid(t, o, recipe, spec)
    _check_ports(t, o, spec)
    noise = validate_noise_recipe(spec, recipe)
    nt = len(t["axes/time_s"])
    nl = len(t["links/link_id"])
    base = plan_frames(
        spec,
        t["links/tx_id"][:],
        t["links/rx_id"][:],
        t["links/link_id"][:],
        t["links/scene_id"].asstr()[:],
        1,
    )
    size = len(base.snapshots) * nt
    n = len(o["index/observation_id"])
    plan = planned_ids(recipe, n, size=size)
    for section in frame_ranges(n, block_frames):
        ids = o["index/observation_id"][section].astype(np.int64, copy=False)
        if np.any((ids < 0) | (ids >= size)):
            raise ValueError("observation_id outside parent plan")
        if not np.array_equal(ids, plan[section]):
            raise ValueError("observation_id differs from plan or selected_observation_ids")
        prior = o.get("status/receiver_noise_variance")
        validate_noise_levels(
            noise, o["status/noise_variance"][section], None if prior is None else prior[section]
        )
        if spec.iq:
            sampling = o["sampling"]
            if (
                noise
                and noise["source"] == "dmrs_difference"
                and not np.all(sampling["cp_sufficient"][section])
            ):
                raise ValueError("DMRS noise prior requires sufficient CP")
            offsets = sampling["window_offset"]
            window = spec.iq.window_offset
            if window is None:
                if "record_bounds" in sampling:
                    window = sampling["record_bounds"][section, 0]
                else:
                    window = sampling["first_sample"][()]
            if not np.all((offsets[section] if offsets.ndim else offsets[()]) == window):
                raise ValueError("IQ window disagrees with recipe")
        frames = _block(base, ids, nt, nl, getattr(spec, "groups", None))
        for key, expected in frames.index.items():
            if key == "index/observation_id":
                continue
            # Compare integers exactly, including packed link IDs above 2**53.
            actual = o[key][section].astype(np.int64, copy=False)
            if np.any(actual < 0) or not np.array_equal(
                actual, expected.astype(np.int64, copy=False)
            ):
                raise ValueError(f"observation alignment mismatch: {key}")
        yield section, frames

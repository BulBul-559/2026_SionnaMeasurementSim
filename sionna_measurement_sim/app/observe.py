"""B. Generate one observation publication from one independently verified parent."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from sionna_measurement_sim.config.stages import ObservationRecipe, PuschSpec, WifiSpec
from sionna_measurement_sim.domain.noise import noise_contract
from sionna_measurement_sim.domain.observation_index import FrameIndex, frame_ranges, plan_frames
from sionna_measurement_sim.domain.stages import ObservationData, ObsRef, TruthRef
from sionna_measurement_sim.io.channel_source import channel_at, cir_rows
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.observation_stream import publish_blocks
from sionna_measurement_sim.io.stage_contract import response_port_count
from sionna_measurement_sim.io.stage_store import open_obs, open_truth, publish_obs
from sionna_measurement_sim.phy.offline_grid import pusch_frame, srs_frame
from sionna_measurement_sim.phy.receive_chain import apply_effects, convolve, receiver_variance


def observe(
    spec: ObservationRecipe,
    truth: Path,
    output: Path,
    *,
    replay: Path | None = None,
    block_frames: int = 64,
    work_dir: Path | None = None,
) -> ObsRef:
    if isinstance(spec, PuschSpec):
        from sionna_measurement_sim.runtime.devices import resolve_device_plan, run_on_device

        return run_on_device(
            resolve_device_plan("cpu"),
            _observe,
            spec,
            truth,
            output,
            replay,
            block_frames,
            work_dir,
        )
    return _observe(spec, truth, output, replay, block_frames, work_dir)


@dataclass(frozen=True)
class _Layout:
    carrier: float
    frequencies: np.ndarray
    time: np.ndarray
    bins: np.ndarray
    rx_ports: int
    tx_ports: int


def _lag_span(h, spec, index, limit):
    """Only read delays/masks in this pass. The output uses one signed sample axis."""
    from sionna_measurement_sim.phy.time_channel import cir_lag_span

    options = spec.iq
    fs = options.fft_size * options.oversampling * spec.spacing_hz
    first = last = 0
    for section in frame_ranges(len(index.snapshots), limit):
        tau, mask = cir_rows(h, index.physical_rows[section], geometry_only=True)
        low, high = cir_lag_span(tau, mask, fs, options.half_width)
        first = min(low, first)
        last = max(high, last)
    if last - first + 1 > 65536:
        raise ValueError("combined IQ support exceeds max_taps")
    return first, last


def _observe(
    spec: ObservationRecipe,
    truth: Path,
    output: Path,
    replay: Path | None,
    block_frames: int,
    work_dir: Path | None = None,
) -> ObsRef:
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer")
    if Path(output).exists() or Path(output).is_symlink():
        raise FileExistsError(output)
    parent = open_truth(truth)
    pusch = isinstance(spec, PuschSpec)
    if Path(output).resolve().is_relative_to(parent.directory):
        raise ValueError("observation output must be separate from truth")
    clean = open_obs(replay, parent) if replay is not None else None
    if clean and Path(output).resolve().is_relative_to(clean.directory):
        raise ValueError("cannot publish inside replay input")
    with open_h5_read(parent.directory / "truth.h5") as h:
        wifi = isinstance(spec, WifiSpec)
        if h["links/direction"].asstr()[()] != "uplink":
            raise ValueError("this observation requires uplink truth")
        fc = h["axes/carrier_hz"][()]
        if wifi:
            from sionna_measurement_sim.phy.he_ltf import ACTIVE_BINS

            if fc not in (2412e6, 2437e6, 2462e6):
                raise ValueError("4115sim HE mode supports channels 1, 6 and 11 only")
            bins = np.asarray(ACTIVE_BINS)
        else:
            bins = np.arange(12 * spec.num_prb) - 6 * spec.num_prb
        frequencies = fc + bins * spec.spacing_hz
        time = h["axes/time_s"][:]
        nt = len(time)
        ra, ta = (response_port_count(h, k) for k in ("rx", "tx"))
        if spec.channel_evolution == "path_doppler":
            from sionna_measurement_sim.io.channel_source import require_doppler

            require_doppler(h)
        if not clean and spec.iq:
            if "channel/cir" not in h:
                raise ValueError("IQ convolution requires published CIR")
            if max(abs(frequencies - fc)) > h["axes/bandwidth_hz"][()] / 2 + 1e-5:
                raise ValueError("requested frequency outside the published band")
        index = plan_frames(
            spec,
            h["links/tx_id"][:],
            h["links/rx_id"][:],
            h["links/link_id"][:],
            h["links/scene_id"].asstr()[:],
            nt,
        )
        if index.joint:
            if ta != 1 or (pusch and ra != 2):
                raise ValueError("joint PUSCH requires two RX antennas and one antenna per user")
        elif spec.protocol == "nr_pusch_mimo":
            if ta != spec.tx_ports or ra < spec.layers:
                raise ValueError("SU-MIMO requires matching TX ports and RX count >= layers")
        elif (pusch or wifi) and (ra, ta) != (1, 1):
            raise ValueError("this protocol mode supports SISO only")
        n = len(index.snapshots)
        layout = _Layout(fc, frequencies, time, bins, ra, ta)
        span = (
            _lag_span(h, spec, index, block_frames)
            if spec.iq and clean is None and n > block_frames
            else None
        )
        context = nullcontext()
        if work_dir is not None:
            from sionna_measurement_sim.io.observation_checkpoint import checkpoint_store

            context = checkpoint_store(Path(work_dir), output, spec, parent, clean, n, block_frames)

        def generate(cache):
            for section in frame_ranges(n, block_frames):
                subset = index.subset(section)
                compute = partial(
                    _block, spec, h, subset, layout, section, parent, output, clean, span
                )
                yield compute() if cache is None else cache.acquire(section, subset.index, compute)
            if cache is not None:
                cache.check_plan()

        with context as cache:
            blocks = generate(cache)
            first = next(blocks)
            if n <= block_frames and cache is None:
                if clean and open_obs(clean.directory, parent) != clean:
                    raise ValueError("replay changed while computing observations")
                return publish_obs(output, first)
            return publish_blocks(output, first, blocks, n, replay=clean)


def _block(
    spec: ObservationRecipe,
    h,
    index: FrameIndex,
    layout: _Layout,
    section: slice,
    parent: TruthRef,
    output: Path,
    clean: ObsRef | None,
    span: tuple[int, int] | None,
) -> ObservationData:
    pusch = isinstance(spec, PuschSpec)
    wifi = isinstance(spec, WifiSpec)
    n = len(index.snapshots)
    prior = noise_contract(spec)
    fc, frequencies, time, bins = layout.carrier, layout.frequencies, layout.time, layout.bins
    ra, ta = layout.rx_ports, layout.tx_ports
    if wifi:
        from sionna_measurement_sim.phy.he_ltf import he_frame

        frame = he_frame(spec.tx_power_dbm)
    elif pusch:
        frame = pusch_frame(spec, index.seeds(spec.seed))
    elif index.joint:
        from sionna_measurement_sim.phy.offline_grid import joint_srs_frame

        frame = joint_srs_frame(spec)
    else:
        frame = srs_frame(spec, ta)
    iq = {}
    replay_source = None
    if clean is not None:
        from sionna_measurement_sim.io.observation_replay import read_clean_rx
        from sionna_measurement_sim.phy.receive_chain import demodulate_iq

        rx, iq, source, replay_source = read_clean_rx(
            clean.directory,
            parent,
            output,
            spec,
            frame,
            index.links,
            index.index["index/rx_id"],
            index.snapshots,
            frequencies,
            time,
            verified=clean,
            selected=section,
        )
        if iq:
            rx = demodulate_iq(iq, bins)
        if rx.shape != (n, ra, *frame.active.shape):
            raise ValueError("replay signal shape mismatch")
    elif spec.iq:
        tx = np.broadcast_to(frame.transmit, (n, *frame.transmit.shape[1:]))
        source = "cir_fir"
        options = {}
        if spec.tx_effects:
            options["tx_ids"] = (
                index.index["members/tx_id"]
                if index.joint
                else np.broadcast_to((index.links >> 32)[:, None], tx.shape[:2])
            )
        cir = cir_rows(h, index.physical_rows)
        if spec.channel_evolution == "path_doppler":
            from sionna_measurement_sim.io.channel_source import doppler_rows

            options["doppler_hz"] = doppler_rows(h, index.physical_rows, cir)
        rx, iq = convolve(spec, tx, cir, bins, **options)
    else:
        cfr, source = channel_at(h, frequencies, require_cir=pusch, rows=index.physical_rows)
        rx = np.einsum("nrtf,ntsf->nrsf", cfr, frame.transmit)
    rx, iq, n0, operators = apply_effects(
        spec, rx, iq, bins, frame.active, index.scenes, index.noise_keys, index.snapshots
    )
    if span is not None:
        # Only pad for storage. Receiver effects use the physical frame's own clock.
        first, last = span
        local = iq["first_sample"]
        duration = int(np.sum(iq["cp_length"])) + len(iq["cp_length"]) * iq["fft_size"]
        samples = iq["rx_samples"]
        before = local - first
        after = duration + last - local - samples.shape[-1]
        if min(before, after) < 0:
            raise ValueError("IQ support changed during processing")
        iq["first_sample"] = first
        if before or after:
            iq["rx_samples"] = np.pad(samples, ((0, 0), (0, 0), (before, after)))
    # CP sufficiency is a simulation-side eligibility check, never an input to
    # the estimator. A record with possible ISI cannot use static DMRS differences.
    if prior["source"] == "dmrs_difference" and iq and not np.all(iq["cp_sufficient"]):
        raise ValueError("DMRS noise prior requires sufficient CP; use receiver_noise=none")
    decoder_prior = receiver_variance(
        rx,
        frame.noise_pilots if frame.noise_pilots is not None else frame.pilots,
        prior,
        injected=n0 if prior["source"] == "simulation_injected" else None,
    )
    received = frame.receive(rx, decoder_prior)
    est, masks, success = received.estimate, received.masks, received.success
    if index.joint:
        est.transpose(0, 2, 1, 3)[~success] = np.nan
    else:
        est[~success] = np.nan
    sym, sub = np.nonzero((frame.pilots != 0).any(axis=0))
    values = {
        **index.index,
        "axes/frequencies_hz": frequencies,
        "axes/time_s": time,
        "axes/carrier_hz": fc,
        "resources/subcarrier_index": sub,
        "resources/symbol_index": sym,
        "resources/port_map": frame.port_map,
        "resources/pilots": frame.pilots,
        "resources/fft_bin": bins,
        "resources/spacing_hz": spec.spacing_hz,
        "resources/protocol": spec.protocol,
        "resources/power_scale": frame.scale,
        "status/estimation_success": success,
        "status/noise_variance": n0,
        "status/failure_reason": np.where(success, "", "nonfinite_estimate"),
        "status/detection": np.repeat("not_run", n),
        "status/decoding": np.full(success.shape, "not_run"),
        "estimates/cfr": est,
    }
    if spec.iq:
        values["signal/rx_iq"] = iq.pop("rx_samples")
        values.update({"sampling/" + k: v for k, v in iq.items()})
    values.update(received.extra)
    if pusch:
        values["status/receiver_noise_variance"] = decoder_prior
    values.update({"resources/" + key: mask for key, mask in masks.items()})
    if spec.save_rx:
        values["signal/rx_grid"] = rx
    recipe = {
        "spec": spec.model_dump(mode="json"),
        "receiver": frame.receiver_version,
        "source": source,
        "power_reference": (
            "mW_mean_useful_HE_LTF"
            if wifi
            else "mW_per_data_RE_with_DMRS_beta"
            if pusch
            else "mW_per_port_per_active_RE"
        ),
        "operators": operators,
        "replay": replay_source,
        "noise_reference": prior["reference"],
        "receiver_noise": prior,
        "edge_policy": "constant"
        if pusch or getattr(spec, "interpolation", "none") == "linear"
        else "none",
        "scope": "static_4x_he_ltf" if wifi else "one_channel_snapshot_per_slot",
        "propagation": "linear_convolution" if spec.iq else "ofdm_grid",
    }
    if spec.iq:
        recipe["iq_clock"] = "record_v2" if "record_bounds" in iq else "batch_v1"
    if spec.channel_evolution == "path_doppler":
        recipe.update(
            scope="samplewise_frozen_geometry",
            propagation="rx_time_doppler_v1",
            time_reference="tx_cp_start",
        )
    if spec.tx_effects:
        recipe["transmitter"] = spec.transmitter_contract()
    if frame.precoder is not None:
        from sionna_measurement_sim.domain.precoding import matrix_digest

        recipe.update(
            channel_reference="effective_hw",
            precoder_sha256=matrix_digest(frame.precoder),
            power_reference="mW_per_UE_data_RE_unit_Frobenius_W_with_DMRS_beta",
        )
        values.update(
            {"resources/precoder": frame.precoder, "resources/dmrs_ports": frame.dmrs_ports}
        )
    return ObservationData(values, recipe, parent)

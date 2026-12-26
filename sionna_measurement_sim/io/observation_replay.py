"""Verified clean RX input for a second, independent observation publication."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.domain.stages import ObsRef, TruthRef
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import open_obs


def _same_transmit_and_channel(spec):
    return {
        k: v
        for k, v in spec.items()
        if k not in {"impairments", "trial_id", "save_rx", "interpolation", "receiver_noise"}
    }


def read_clean_rx(
    directory: Path,
    parent: TruthRef,
    output: Path,
    spec,
    frame,
    links,
    rxids,
    snapshots,
    frequencies,
    time,
    *,
    verified: ObsRef | None = None,
    selected: slice = slice(None),
):
    """Do not consume estimates, labels, receiver status or scores from the source."""
    clean = verified or open_obs(directory, parent)
    if (
        clean.directory != Path(directory).resolve()
        or clean.truth_manifest_sha256 != parent.manifest_sha256
    ):
        raise ValueError("wrong replay identity")
    if Path(output).resolve().is_relative_to(clean.directory):
        raise ValueError("cannot publish inside replay input")
    manifest = json.loads((clean.directory / "manifest.json").read_text())
    recipe = manifest["recipe"]
    if recipe["operators"] or recipe["spec"]["impairments"]:
        raise ValueError("replay requires a clean receive signal")
    desired = spec.model_dump(mode="json")
    if _same_transmit_and_channel(recipe["spec"]) != _same_transmit_and_channel(desired):
        raise ValueError("replay transmitter or channel mismatch")
    if recipe["receiver"] != frame.receiver_version:
        raise ValueError("incompatible pilot generator")
    with open_h5_read(clean.directory / "obs.h5") as h:
        for name, expected in {
            ("members/link_id" if links.ndim == 2 else "index/link_id"): links,
            "index/rx_id": rxids,
            "index/snapshot_id": snapshots,
            "index/frame_id": np.full_like(
                snapshots, getattr(getattr(spec, "srs", None), "slot_number", 0)
            ),
            **(
                {"resources/precoder": frame.precoder, "resources/dmrs_ports": frame.dmrs_ports}
                if frame.precoder is not None
                else {}
            ),
            "resources/pilots": frame.pilots,
            "resources/power_scale": frame.scale,
            "resources/port_map": frame.port_map,
            "axes/frequencies_hz": frequencies,
            "axes/time_s": time,
        }.items():
            rows = selected if name.startswith(("members/", "index/")) else slice(None)
            if not np.array_equal(h[name][rows], expected):
                raise ValueError(f"replay alignment mismatch: {name}")
        if np.any(h["status/noise_variance"][selected]):
            raise ValueError("cannot add receive noise twice")
        iq = {}
        if spec.iq:
            if "signal/rx_iq" not in h:
                raise ValueError("no sampled IQ for replay")
            iq = {
                k: v[selected]
                if k in {"record_bounds", "cp_sufficient"} or (k == "window_offset" and v.ndim)
                else v[()]
                for k, v in h["sampling"].items()
            }
            # Old captures had one batch-wide window and a buffer-relative
            # noise stream. Never infer per-record support for those artifacts.
            bounds = iq.get("record_bounds")
            clock = "record_v2" if bounds is not None else "batch_v1"
            if recipe.get("iq_clock", "batch_v1") != clock:
                raise ValueError("incompatible replay IQ clock")
            options = spec.iq
            factor = options.oversampling
            cp = np.broadcast_to(np.asarray(options.cp_length) * factor, iq["cp_length"].shape)
            window = options.window_offset
            if window is None:
                window = bounds[:, 0] if bounds is not None else iq["first_sample"]
            if (
                iq["fft_size"] != options.fft_size * factor
                or iq["oversampling"] != factor
                or iq["sample_rate_hz"] != options.fft_size * factor * spec.spacing_hz
                or not np.array_equal(cp, iq["cp_length"])
                or not np.all(iq["window_offset"] == window)
            ):
                raise ValueError("replay IQ sampling differs from its recipe")
            iq["rx_samples"] = h["signal/rx_iq"][selected]
            grid = None
        elif "signal/rx_grid" in h:
            grid = h["signal/rx_grid"][selected]
        else:
            raise ValueError("no saved clean receive grid for replay")
    ref = {"obs_id": clean.obs_id, "manifest_sha256": clean.manifest_sha256}
    return grid, iq, recipe["source"], ref

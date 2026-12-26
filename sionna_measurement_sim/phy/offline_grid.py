"""Protocol adapters for the offline receive grid. No file paths or native RT objects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reception:
    estimate: np.ndarray
    masks: dict[str, np.ndarray]
    success: np.ndarray
    extra: dict[str, np.ndarray]


@dataclass(frozen=True)
class Frame:
    transmit: np.ndarray
    pilots: np.ndarray
    active: np.ndarray
    port_map: np.ndarray
    scale: np.ndarray
    slot: int
    receiver_version: str
    receive: Callable[[np.ndarray, np.ndarray], Reception]
    precoder: np.ndarray | None = None
    dmrs_ports: np.ndarray | None = None
    noise_pilots: np.ndarray | None = None


def srs_frame(spec, antennas: int) -> Frame:
    from sionna_measurement_sim.phy.srs_receiver import pilot_grid, receive_srs

    r, tx, scale = pilot_grid(spec, antennas)
    mode = spec.interpolation

    def receive(rx, n0):
        values, masks = receive_srs(rx, r, scale, antennas, mode)
        known = np.logical_or.reduce(list(masks.values()))
        ok = np.isfinite(values[:, :, known]).all(axis=(1, 2))
        return Reception(values, masks, ok, {})

    return Frame(
        tx[None],
        r.pilot_symbols,
        r.resource_mask,
        r.port_tx_ant_map,
        scale[0, 0],
        spec.srs.slot_number,
        "srs_nr_short_v1" if spec.srs.sequence_type == "nr_short" else "srs_subset_v1",
        receive,
    )


def pusch_config(spec):
    from sionna_measurement_sim.phy.pusch_receiver import PUSCHConfig

    return PUSCHConfig(
        num_prb=spec.num_prb,
        subcarrier_spacing_khz=int(spec.spacing_hz / 1000),
        tx_power_dbm=spec.tx_power_dbm,
        **spec.pusch.model_dump(),
    )


def joint_srs_frame(spec) -> Frame:
    # Complementary comb offsets transmit simultaneously on disjoint tones.
    users = [
        srs_frame(
            spec.model_copy(
                update={"srs": spec.srs.model_copy(update={"comb_offset": i, "sequence_id": i})}
            ),
            1,
        )
        for i in (0, 1)
    ]
    tx = np.concatenate([u.transmit for u in users], axis=1)
    pilots = np.concatenate([u.pilots for u in users], axis=0)
    if np.any(users[0].active & users[1].active):
        raise ValueError("joint SRS pilot collision")

    def decode(rx, n0):
        results = [u.receive(rx, n0) for u in users]
        return Reception(
            np.concatenate([r.estimate for r in results], axis=2),
            {k: np.concatenate([r.masks[k] for r in results], axis=0) for k in results[0].masks},
            np.stack([r.success for r in results], axis=1),
            {},
        )

    return Frame(
        tx,
        pilots,
        users[0].active | users[1].active,
        np.concatenate([u.port_map + i for i, u in enumerate(users)], axis=0),
        np.concatenate([u.scale for u in users]),
        0,
        "srs_joint_comb_v1",
        decode,
    )


def preflight_pusch(spec):
    """Exercise the installed FEC backend before publishing the first batch item."""
    from sionna_measurement_sim.domain.precoding import pilot_ports
    from sionna_measurement_sim.phy.pusch_receiver import _mapper, _public_config

    cfg = pusch_config(spec)
    if spec.protocol == "nr_pusch_mimo":
        nr = _public_config(
            cfg,
            ports=pilot_ports(spec.layers).tolist(),
            antennas=spec.tx_ports,
            precoding="codebook",
            tpmi=spec.tpmi,
        )
    elif spec.protocol == "nr_pusch_joint":
        from sionna_measurement_sim.phy.joint_pusch import _layout

        nr, _ = _layout(cfg)
    else:
        nr = _public_config(cfg)
    _mapper(nr)


def pusch_frame(spec, seeds) -> Frame:
    joint = spec.protocol == "nr_pusch_joint"
    mimo = spec.protocol == "nr_pusch_mimo"
    if mimo:
        from sionna_measurement_sim.phy.mimo_pusch import generate_tx, receive
    elif joint:
        from sionna_measurement_sim.phy.joint_pusch import generate_tx, receive
    else:
        from sionna_measurement_sim.phy.pusch_receiver import generate_tx, receive

    config = pusch_config(spec)
    options = (
        dict(tx_ports=spec.tx_ports, layers=spec.layers, tpmi=spec.tpmi, port_order=spec.port_order)
        if mimo
        else {}
    )
    tx, ref = generate_tx(len(seeds), config, seed=seeds, **options)
    masks = {
        k: np.asarray(getattr(ref, k)).reshape(len(ref.pilots), -1)
        for k in ("measured", "interpolated", "extrapolated")
    }
    pilots = ref.pilots
    width = np.count_nonzero(np.any(pilots != 0, axis=(0, 2)))
    mapping = np.repeat(np.arange(len(pilots), dtype=np.int32)[:, None], width, axis=1)

    def decode(rx, n0):
        result = receive(rx, ref, n0)
        status = np.where(
            result.decode_completed,
            np.where(result.crc_ok, "crc_pass", "crc_fail"),
            np.where(result.estimation_success, "error", "not_run"),
        )
        return Reception(
            result.cfr_est,
            masks,
            result.estimation_success,
            {
                "status/decoding": status,
                "status/decoder_n0": result.decoder_n0,
                "status/receiver_code": result.failure_code,
                "estimates/decoded_bits": result.decoded_bits,
            },
        )

    return Frame(
        tx,
        pilots,
        ref.active,
        mapping,
        np.full(len(pilots), ref.dmrs_scale * ref.tx_scale),
        0,
        "pusch_joint_ls_v1" if joint else "pusch_su_cdm_ls_v1" if mimo else "pusch_dmrs_ls_siso_v1",
        decode,
        ref.precoder if mimo else None,
        ref.dmrs_ports if mimo else None,
        ref.noise_pilots if mimo else None,
    )

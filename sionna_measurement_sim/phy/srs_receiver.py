"""SRS sounding and receiver functions. Estimates have no truth or score inputs."""

from __future__ import annotations

import numpy as np

from sionna_measurement_sim.phy.nr_srs_observation import (
    _build_srs_tx_grid,
    _estimate_srs_resource_cfr,
    _interpolate_resource_cfr,
)
from sionna_measurement_sim.phy.nr_srs_resources import (
    NRSRSResource,
    build_srs_resource,
    is_srs_scheduled,
    resolve_srs_resource_config,
)


def pilot_grid(spec, num_tx_ant: int) -> tuple[NRSRSResource, np.ndarray, np.ndarray]:
    nf = spec.num_prb * 12
    config = resolve_srs_resource_config(spec, num_subcarriers=nf, num_tx_ant=num_tx_ant)
    if not is_srs_scheduled(config):
        raise ValueError("no scheduled SRS in the requested slot")
    r = build_srs_resource(
        config, num_subcarriers=nf, num_tx_ant=num_tx_ant, default_num_prb=spec.num_prb
    )
    ports = r.pilot_symbols.shape[0]
    mapping = r.port_tx_ant_map
    for col in mapping.T:
        active = col[col >= 0]
        if not active.size or np.unique(active).size != active.size:
            raise ValueError("each active port needs a distinct antenna in a sounding symbol")
    # Preserve V3's stricter request contract, including no-op hopping.
    if config.cyclic_shift_multiplexing == "time" and config.hopping.enabled:
        raise ValueError("time codes require fixed antenna and frequency assignments")
    # Each port is calibrated in sqrt(mW) on each occupied resource element.
    scale = np.full((1, 1, ports), 10.0 ** (spec.tx_power_dbm / 20), np.float32)
    tx = _build_srs_tx_grid(
        link_shape=(1, 1, 1), num_ul_tx_ant=num_tx_ant, srs_resource=r, power_scale_linear=scale
    )
    return r, tx[0, 0, 0], scale


def receive_srs(
    rx: np.ndarray, resource: NRSRSResource, scale: np.ndarray, num_tx_ant: int, interpolation: str
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n, _, _, nf = rx.shape
    estimates = _estimate_srs_resource_cfr(
        rx_grid=rx[:, None, None],
        srs_resource=resource,
        power_scale_linear=np.broadcast_to(scale, (n, 1, scale.shape[-1])),
    )
    values = _interpolate_resource_cfr(
        estimates, srs_resource=resource, num_subcarriers=nf, num_tx_ant=num_tx_ant
    )[:, 0, 0]
    measured = np.zeros((num_tx_ant, nf), bool)
    for port, row in enumerate(resource.port_tx_ant_map):
        for ant, symbol in zip(row, resource.srs_symbol_indices, strict=True):
            if ant >= 0:
                measured[ant] |= np.abs(resource.pilot_symbols[port, symbol]) > 0
    interior = np.zeros_like(measured)
    exterior = np.zeros_like(measured)
    if interpolation == "linear":
        for ant, row in enumerate(measured):
            points = np.flatnonzero(row)
            if points.size >= 2:
                interior[ant, points[0] : points[-1] + 1] = True
                interior[ant] &= ~row
                exterior[ant] = ~(row | interior[ant])
    values[:, :, ~(measured | interior | exterior)] = np.nan
    return values, {"measured": measured, "interpolated": interior, "extrapolated": exterior}

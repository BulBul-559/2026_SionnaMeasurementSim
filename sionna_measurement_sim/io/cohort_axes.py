"""Physical axes shared by training and multi-scene evaluation."""

from sionna_measurement_sim.domain.precoding import matrix_digest


def channel_axes(t, o, truth_recipe):
    h = t if o is None else o
    axes = {
        "frequencies_hz": h["axes/frequencies_hz"][:].tolist(),
        "carrier_hz": float(h["axes/carrier_hz"][()]),
        "time_s": t["axes/time_s"][:].tolist(),
        "direction": t["links/direction"].asstr()[()],
        "delay_reference": t["axes/delay_reference"].asstr()[()],
    }
    for role in ("rx", "tx"):
        for key in ("array_shape", "spacing_lambda", "polarization", "pattern"):
            ds = t[f"devices/{role}_{key}"]
            axes[f"{role}_{key}"] = ds.asstr()[()] if ds.shape == () else ds[:].tolist()
    if o is not None:
        axes.update(
            protocol=o["resources/protocol"].asstr()[()],
            port_map=o["resources/port_map"][:].tolist(),
            shape=list(o["estimates/cfr"].shape[1:]),
            joint="members" in o,
        )
        if axes["protocol"] == "nr_pusch_mimo":
            axes.update(
                channel_reference="effective_hw",
                precoder_sha256=matrix_digest(o["resources/precoder"][:]),
                dmrs_ports=o["resources/dmrs_ports"][:].tolist(),
            )
    for field in ("coefficient_reference", "gain_normalization"):
        axes[field] = truth_recipe.get(field)
    return axes

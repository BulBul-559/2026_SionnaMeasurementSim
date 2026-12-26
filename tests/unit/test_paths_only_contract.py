"""V3 raw path values must be checked even when no CIR is exported."""

import numpy as np
import pytest
from test_channel_witness import _analytic

from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.stage_contract import PRODUCTS
from sionna_measurement_sim.io.stage_store import open_truth, publish_truth

# Last link, second RX port, second path. Link 0 has only one occupied slot.
_REFLECTION = (1, 1, 0, 1)


def _sample(with_cfr=False):
    source = _analytic()
    f = source.fields
    for key in PRODUCTS["cir"] | (set() if with_cfr else PRODUCTS["cfr"]):
        del f[key]
    # Match Sionna's unused interaction IDs for LOS and padding.
    reflection = (1, slice(None), 0, 1)
    f["paths/path_type"] = f["paths/path_type"].astype(object)
    f["paths/path_type"][reflection] = "reflection"
    f["paths/path_depth"][reflection] = 1
    f["paths/interaction_type"][reflection] = 1
    for name in ("object_id", "primitive_id"):
        f[f"paths/{name}"].fill(np.iinfo(np.uint32).max)
        f[f"paths/{name}"][reflection] = 1
    return TruthData(f, source.recipe, ("cfr", "paths") if with_cfr else ("paths",))


def _reject(tmp_path, data):
    with pytest.raises(ValueError):
        publish_truth(tmp_path / "T", data)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("with_cfr", [False, True], ids=["paths", "cfr_paths"])
def test_los_and_masked_padding_are_accepted(tmp_path, with_cfr):
    data = _sample(with_cfr)
    f = data.fields
    # Validity is not deduced from nonzero gain, path type or a delay sentinel.
    assert np.all(f["paths/tau_s"][~f["paths/valid"]] == -1)
    assert np.all(f["paths/a"][~f["paths/valid"]] != 0)
    f["paths/tau_s"] = f["paths/tau_s"].astype(np.float32)
    f["paths/phi_t_rad"][0, 1, 0, 0] = 2 * np.pi
    if not with_cfr:
        f["paths/doppler_hz"][_REFLECTION] = -2
        f["paths/a"][_REFLECTION] = 0j
        f["paths/tau_s"][_REFLECTION] = 0
    ref = publish_truth(tmp_path / "T", data)
    assert open_truth(ref.directory).truth_id == ref.truth_id


@pytest.mark.parametrize("with_cfr", [False, True], ids=["paths", "cfr_paths"])
@pytest.mark.parametrize("delay", [-1e-12, np.nan, np.inf, -np.inf])
def test_bad_valid_delay_without_cir_never_publishes(tmp_path, with_cfr, delay):
    data = _sample(with_cfr)
    data.fields["paths/tau_s"][_REFLECTION] = delay
    _reject(tmp_path, data)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("a", complex(1, np.nan)),
        ("doppler_hz", np.inf),
        ("theta_t_rad", np.nan),
        ("theta_r_rad", -np.inf),
        ("phi_t_rad", np.inf),
        ("phi_r_rad", np.nan),
        ("vertices_m", np.nan),
    ],
)
def test_nonfinite_active_path_quantity(tmp_path, key, value):
    data = _sample()
    index = _REFLECTION + (0, 2) if key == "vertices_m" else _REFLECTION
    data.fields[f"paths/{key}"][index] = value
    _reject(tmp_path, data)


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        ("valid", np.uint8),
        ("tau_s", np.int32),
        ("tau_s", np.complex64),
        ("a", np.float32),
        ("doppler_hz", np.int32),
        ("phi_r_rad", np.int32),
        ("vertices_m", np.int32),
    ],
)
def test_path_quantity_dtype(tmp_path, name, dtype):
    data = _sample()
    key = f"paths/{name}"
    data.fields[key] = data.fields[key].real.astype(dtype)
    _reject(tmp_path, data)


def test_path_mask_must_match_slot_occupancy(tmp_path):
    data = _sample()
    data.fields["paths/valid"][1, :, 0, 1] = False
    _reject(tmp_path, data)

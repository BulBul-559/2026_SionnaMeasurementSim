"""Independent CPU fixtures for the two-publication comparison gate."""

import json

import numpy as np
import pytest

from sionna_measurement_sim.domain.derived import DerivedLabels
from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.stage_store import publish_truth
from sionna_measurement_sim.postprocess.device_witness import DeviceLimits, device_witness, main


def _fixture():
    # Two paths on link 0. Link 1 has no path and must use an absolute bound.
    shape = (2, 1, 1, 2)
    valid = np.zeros(shape, bool)
    valid[0] = True
    tau = np.zeros(shape)
    tau[0] = [1e-8, 2e-8]
    gain = np.zeros(shape, complex)
    gain[0] = [1, 0.5j]
    offsets = np.array([-1e6, 0, 1e6])
    response = (gain[..., None] * np.exp(-2j * np.pi * tau[..., None] * offsets)).sum(axis=-2)
    cfr = np.stack([response, response])
    with np.errstate(divide="ignore"):
        power = 10 * np.log10(np.mean(abs(cfr) ** 2, axis=(2, 3, 4)))
    fields = {
        "links/link_id": np.arange(2),
        "links/rx_id": np.arange(2),
        "links/tx_id": np.zeros(2, int),
        "links/scene_id": ["fixture"] * 2,
        "links/direction": "downlink",
        "scene/coordinate_system": "xyz",
        "scene/map_id": "analytic",
        "axes/carrier_hz": 1e9,
        "axes/time_s": [0, 0.1],
        "axes/frequencies_hz": offsets + 1e9,
        "axes/bandwidth_hz": 3e6,
        "axes/delay_reference": "absolute",
        "quality/geometric_exists": np.array([True, False]),
        "quality/los_exists": np.array([True, False]),
        "quality/nlos_exists": np.array([True, False]),
        "quality/path_count": np.array([2, 0]),
        "quality/incoherent_path_power_db": np.array([10 * np.log10(1.25), -300]),
        "quality/nonzero": np.array([[True, False]] * 2),
        "quality/finite": np.ones((2, 2), bool),
        "quality/mean_cfr_power_db": power,
        "channel/cfr": cfr,
        "paths/a": gain,
        "paths/tau_s": tau,
        "paths/valid": valid,
        "channel/cir/coefficients": np.stack([gain, gain]),
        "channel/cir/delays_s": np.stack([tau, tau]),
        "channel/cir/valid": np.stack([valid, valid]),
        "paths/vertices_m": np.zeros((*shape, 1, 3)),
        "paths/path_type": np.tile(["los", "reflection"], (2, 1, 1, 1)),
    }
    for k in ["theta_t_rad", "theta_r_rad", "phi_t_rad", "phi_r_rad", "doppler_hz"]:
        fields["paths/" + k] = np.zeros(shape)
    for k in ["interaction_type", "primitive_id", "object_id"]:
        arr = np.zeros((*shape, 1), np.uint32)
        arr[0, 0, 0, 1, 0] = 1
        fields["paths/" + k] = arr
    fields["paths/path_depth"] = fields["paths/interaction_type"][..., 0].copy()
    for role in ["tx", "rx"]:
        fields.update(
            {
                f"devices/{role}_array_shape": [1, 1],
                f"devices/{role}_spacing_lambda": [0.5, 0.5],
                f"devices/{role}_pattern": "iso",
                f"devices/{role}_polarization": "V",
                f"devices/{role}_positions_m": np.zeros((2, 3)),
                f"devices/{role}_orientation_rad": np.zeros((2, 3)),
                f"devices/{role}_velocity_mps": np.zeros(3),
            }
        )
    for field in DerivedLabels.__dataclass_fields__:
        values = np.zeros(2)
        if (
            "aoa_" in field
            or "delay_s" in field
            or field in {"los_distance_m", "first_path_propagation_range_m"}
        ):
            values[1] = np.nan
        fields["labels/" + field] = values
    for label, quality in [
        ("path_count", "path_count"),
        ("los_flag", "los_exists"),
        ("nlos_flag", "nlos_exists"),
        ("link_valid_mask", "geometric_exists"),
        ("path_power_db", "incoherent_path_power_db"),
    ]:
        fields["labels/" + label] = fields["quality/" + quality].copy()
    fields["labels/tx_rx_midpoint_m"] = np.zeros((2, 2))
    fields["labels/path_selection_policy"] = ["fixture"] * 2
    products = ("cfr", "cir", "paths", "labels")
    recipe = {
        "solver_backend": "cpu",
        "spec": {"products": list(products), "seed": 1},
        "inputs": {"tiny_scene": "fixed"},
    }
    return TruthData(fields, recipe, products)


@pytest.fixture
def pair(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    publish_truth(a, _fixture())
    return a, b


def _compare(pair, data):
    publish_truth(pair[1], data)
    result = device_witness(*pair, cpu_repeat=True)
    json.dumps(result, allow_nan=False)
    return result


def test_reordering_matches_both_cir_snapshots_and_ignores_padding(pair):
    other = _fixture()
    for k, x in other.fields.items():
        if k.startswith(("paths/", "channel/cir/")):
            axis = 3 if k.startswith("paths/") else 4
            other.fields[k] = np.flip(x, axis).copy()
    other.fields["paths/a"][1] = 999
    other.fields["paths/phi_t_rad"][0] = 2 * np.pi
    result = _compare(pair, other)
    assert result["status"] == "passed" and not result["hardware_identity_verified"]
    assert result["path_alignment"]["reordered_slots"] == 2
    assert result["numeric"]["channel/cir/coefficients/relative_l2"]["max"] == 0
    assert result["numeric"]["channel/cfr/zero_max_abs"]["count"] == 2
    assert result["numeric"]["labels/los_distance_m"]["count"] == 1


def test_numeric_failures_keep_worst_reference_indices(pair, capsys):
    other = _fixture()
    other.fields["channel/cfr"][1, 0, 0, 0, 2] *= -1
    other.fields["channel/cir/coefficients"][0, 0, 0, 0, 1] *= -1
    other.fields["paths/vertices_m"][0, 0, 0, 1, 0, 2] = 0.1
    other.fields["labels/first_path_delay_s"][0] += 2e-12
    result = _compare(pair, other)
    assert result["status"] == "failed" and not result["discrete"]
    assert result["numeric"]["channel/cfr/absolute"]["worst_index"] == [1, 0, 0, 0, 2]
    assert result["numeric"]["channel/cfr/relative_l2"]["exceeded"] == 1
    assert result["numeric"]["channel/cir/coefficients/relative_l2"]["worst_index"] == [0, 0]
    assert "paths/vertices_m" in result["numerical_failures"]
    assert "labels/first_path_delay_s" in result["numerical_failures"]
    assert main([*map(str, pair), "--cpu-repeat"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


@pytest.mark.parametrize("fault", ["identity", "ambiguous", "axis", "mask", "label", "geometry"])
def test_discrete_faults_never_pass_as_small_numerical_error(pair, fault):
    other = _fixture()
    x = other.fields
    if fault == "identity":
        x["paths/primitive_id"][0, 0, 0, 1, 0] += 1
    elif fault == "ambiguous":
        for k in ("primitive_id", "object_id", "path_depth", "interaction_type", "path_type"):
            x["paths/" + k][0, 0, 0, 1] = x["paths/" + k][0, 0, 0, 0]
    elif fault == "axis":
        x["axes/frequencies_hz"] += 1
    elif fault == "mask":
        x["paths/valid"][0, 0, 0, 1] = False
        x["channel/cir/valid"][:, 0, 0, 0, 1] = False
        x["quality/path_count"][0] = 1
    elif fault == "geometry":
        x["quality/nlos_exists"][0] = False
    else:
        x["labels/first_path_delay_s"][1] = 0
    report = _compare(pair, other)
    assert report["status"] == "failed" and report["discrete"]
    assert not report["numerical_failures"]
    if fault == "axis":
        assert not report["numeric"]
    if fault in {"identity", "ambiguous"}:
        assert report["path_alignment"]["excluded_pairs"] == 1


def test_reject_wrong_inputs_unverified_device_and_bad_digest(pair, capsys):
    other = _fixture()
    publish_truth(pair[1], other)
    assert main([*map(str, pair), "--cpu-repeat"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "cpu-repeat"
    with pytest.raises(ValueError, match="solver_backend=cuda"):
        device_witness(*pair)
    with pytest.raises(ValueError, match="independent"):
        device_witness(pair[0], pair[0], cpu_repeat=True)
    other.recipe["spec"]["seed"] += 1
    new = pair[0].parent / "different"
    publish_truth(new, other)
    with pytest.raises(ValueError, match="different recipe"):
        device_witness(pair[0], new, cpu_repeat=True)
    with (pair[1] / "truth.h5").open("ab") as f:
        f.write(b"broken")
    assert main([*map(str, pair), "--cpu-repeat"]) == 2
    assert "checksum" in json.loads(capsys.readouterr().out)["error"]


def test_limits_cover_near_zero_and_reject_nonfinite(pair):
    data = _fixture()
    data.fields["channel/cfr"][0, 0, 0, 0, 0] *= -1
    publish_truth(pair[1], data)
    result = device_witness(*pair, cpu_repeat=True, limits=DeviceLimits(zero_floor=2))
    assert result["numerical_failures"] == ["channel/cfr/zero_max_abs"]
    assert result["numeric"]["channel/cfr/relative_l2"]["count"] == 0
    with pytest.raises(ValueError, match="invalid limit"):
        DeviceLimits(delay_s=float("nan"))

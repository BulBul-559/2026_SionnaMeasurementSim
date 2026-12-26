"""Legacy NR observations require intermediate truth without persisting every product."""

from pathlib import Path

import h5py
import pytest

from sionna_measurement_sim.domain.link import LinkConfig
from sionna_measurement_sim.domain.output_plan import build_rt_output_plan
from sionna_measurement_sim.io.schema_validator import (
    SchemaValidationError,
    validate_hdf5_contract,
)
from sionna_measurement_sim.rt.truth_pipeline import (
    RTTruthRunConfig,
    _normalize_output_profile_config,
    run_rt_truth_pipeline,
)


@pytest.mark.parametrize(
    ("standard", "product", "compute_cir"),
    [
        ("nr_pusch", "cfr_obs", True),
        ("nr_pusch", "iq", True),
        ("nr_pusch", "cfr_truth", False),
        ("nr_srs", "cfr_obs", False),
        ("custom_ofdm", "cfr_obs", False),
    ],
)
def test_intermediate_cir_is_independent_of_export(tmp_path, standard, product, compute_cir):
    plan = build_rt_output_plan("full", [product])
    cfg = _normalize_output_profile_config(
        RTTruthRunConfig(
            tmp_path, tmp_path, tmp_path,
            output_plan=plan, phy_standard=standard, observation_snr_db=30,
        )
    )
    assert cfg.output_plan.compute_cir is compute_cir
    assert not cfg.output_plan.write_cir_truth
    assert cfg.output_plan.products == plan.products
    assert not plan.compute_cir


@pytest.mark.parametrize(
    ("standard", "products", "required"),
    [
        ("nr_pusch", ("cfr_obs",), "observation/cfr_est"),
        ("nr_pusch", ("iq",), "iq"),
        ("nr_srs", ("cfr_obs",), "observation/cfr_est_resource"),
        ("nr_pusch", ("cfr_obs", "array"), "array/rx_snapshot_matrix"),
    ],
)
def test_nr_observation_exports_only_selected_products(
    tmp_path, monkeypatch, standard, products, required,
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    scene = Path("tests/fixtures/scenes/test")
    result = run_rt_truth_pipeline(
        RTTruthRunConfig(
            scene / "test5.json",
            scene / "scene.xml",
            tmp_path,
            output_products=products,
            phy_standard=standard,
            num_prb=4,
            num_antenna_ports=1,
            cp_length=4,
            observation_snr_db=30.0,
            num_subcarriers=48,
            bandwidth_hz=1_440_000.0,
            link_config=LinkConfig(phy_link_direction="uplink"),
        )
    )
    with h5py.File(result, "r+") as h5:
        assert required in h5
        assert "channel/truth/cir_coefficients" not in h5
        assert "channel/truth/cfr" not in h5
        assert ("array" in h5) == ("array" in products)
        if "array" in products:
            del h5[required]
    if "array" in products:
        with pytest.raises(SchemaValidationError, match="rx_snapshot_matrix"):
            validate_hdf5_contract(result)

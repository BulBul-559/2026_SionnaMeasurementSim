"""Keep the per-source ray budget in both the request identity and solver call."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from sionna_measurement_sim.adapters.sionna_rt import rt_solver
from sionna_measurement_sim.app.simulate import _simulate
from sionna_measurement_sim.config.truth_spec import Solver, TruthSpec
from sionna_measurement_sim.postprocess.legacy_parity import _check_rt_options

_KEYS = ("samples_per_src", "max_num_paths_per_src")


def test_legacy_can_only_infer_known_solver_defaults():
    current = dict.fromkeys(_KEYS, 1_000_000)
    assert _check_rt_options(current, {}, "2.0.1") == sorted(_KEYS)
    assert _check_rt_options(current, current, "unknown") == []
    with pytest.raises(ValueError, match="unverified"):
        _check_rt_options(current, {}, "unknown")
    with pytest.raises(ValueError, match="unverified"):
        _check_rt_options(dict(current, samples_per_src=123), {}, "2.0.1")
    with pytest.raises(ValueError, match="incompatible"):
        _check_rt_options(current, dict(current, samples_per_src=123), "2.0.1")


@pytest.mark.parametrize("field", _KEYS)
@pytest.mark.parametrize("bad", [False, 0, -1, 1.5, "500", None])
def test_reject_non_integer_budget(field, bad):
    with pytest.raises(ValidationError):
        Solver.model_validate({field: bad})


@pytest.mark.parametrize(
    "overrides", [{}, {"samples_per_src": 65536, "max_num_paths_per_src": 8192}]
)
def test_v3_routes_resolved_values_to_solver(tmp_path, monkeypatch, overrides):
    raw = yaml.safe_load(Path("config/stages/truth.yaml").read_bytes())
    raw["rt"].update(overrides)
    spec = TruthSpec.model_validate(raw)
    normalized = spec.model_dump(mode="json")["rt"]
    expected = {k: overrides.get(k, 1_000_000) for k in _KEYS}
    assert {k: normalized[k] for k in _KEYS} == expected

    class StopBeforeSolve(Exception):
        pass

    def capture(**kwargs):
        assert {k: kwargs[k] for k in _KEYS} == expected
        assert kwargs["seed"] == raw["seed"]
        raise StopBeforeSolve()

    monkeypatch.setattr(
        rt_solver, "_build_scene", lambda *_: (None, {"PathSolver": lambda: capture}, None, None)
    )
    with pytest.raises(StopBeforeSolve):
        _simulate(spec, tmp_path / "T", "cpu")
    assert not (tmp_path / "T").exists()

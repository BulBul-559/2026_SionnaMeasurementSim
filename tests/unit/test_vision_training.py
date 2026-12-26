"""CPU-only checks. Optional integration uses the external VRL environment."""

from __future__ import annotations

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sionna_measurement_sim.benchmark import vision_step
from sionna_measurement_sim.benchmark import vision_training as train


def _batch(n=2):
    g = torch.Generator().manual_seed(1248)
    return {
        "valid_pixel_mask": torch.ones(n, 1, 96, 128, dtype=torch.bool),
        "image": torch.rand(n, 1, 96, 128, generator=g),
        "meter_per_pixel": torch.full((n,), 0.04),
        "target_xy_m": torch.rand(n, 2, generator=g),
        "bs_xy_m": torch.rand(n, 2, generator=g),
        "csi_input": torch.randn(n, 2, 32, 768, generator=g),
        "csi_power_db": torch.full((n,), -94.0),
        "unused": "extra loader metadata must not reach the model",
    }


@pytest.mark.parametrize("n", [1, 2, 16, 0])
def test_variable_batches(n):
    if n:
        assert train._size(_batch(n)) == n
    else:
        with pytest.raises(ValueError):
            train._size(_batch(n))


@pytest.mark.parametrize("key", train._FIELDS)
def test_missing_training_field(key):
    data = _batch()
    del data[key]
    with pytest.raises(ValueError, match=key):
        train._size(data)


@pytest.mark.parametrize("key,shape", [
    ("csi_input", (2, 2, 768, 32)), ("target_xy_m", (2, 3)), ("meter_per_pixel", (2, 1)),
    ("bs_xy_m", (1, 2)), ("csi_power_db", (2, 1)), ("image", (2, 1, 91, 90)),
    ("image", (2, 1, 544, 64)), ("image", (2, 1, 32, 32)),
])
def test_wrong_axis_or_memory_budget(key, shape):
    data = _batch()
    data[key] = torch.empty(shape)
    if key == "image":
        data["valid_pixel_mask"] = torch.ones(shape, dtype=torch.bool)
    with pytest.raises(ValueError):
        train._size(data)


def test_no_checkpoint_or_download():
    original = torch.load
    with train._local_only(), pytest.raises(RuntimeError, match="disabled"):
        torch.load("must-never-open")
    assert torch.load is original
    with train._local_only(), pytest.raises(RuntimeError, match="disabled"):
        torch.hub.download_url_to_file("", "")


def test_unsupported_device(tmp_path):
    for wrong in ("cuda:1", "cuda", "mps", "cpu:0"):
        with pytest.raises(ValueError):
            train.Engine(tmp_path, wrong)


def test_engine_state_and_deferred_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "_load", lambda _: (None, "trainer"))
    monkeypatch.setattr(train, "_source_digest", lambda _: "worker")
    monkeypatch.setattr(train, "_make_model", lambda _: torch.nn.Linear(2, 1))
    monkeypatch.setattr(train, "_loss", lambda _, model, batch: model(batch["bs_xy_m"]).mean())
    torch_state = torch.random.get_rng_state()
    mode = torch.are_deterministic_algorithms_enabled()
    try:
        engine = train.Engine(tmp_path, "cpu")
        with pytest.raises(RuntimeError):
            engine.step(_batch())
        engine.reset()
        with pytest.raises(RuntimeError):
            engine.finish()
        engine.step(_batch())
        with pytest.raises(ValueError):
            engine.step({})
        with pytest.raises(RuntimeError):
            engine.finish()
        engine.reset()
        engine.step(_batch())
        result = engine.finish()
        assert result["steps"] == 1 and result["samples"] == 2
        with pytest.raises(RuntimeError):
            engine.finish()
        engine.reset()
        nan = _batch()
        nan["bs_xy_m"][0, 1] = float("nan")
        engine.step(nan)
        with pytest.raises(ValueError, match="non-finite"):
            engine.finish()
        with pytest.raises(ValueError):
            engine.reset(seed=-1)
    finally:
        torch.random.set_rng_state(torch_state)
        torch.use_deterministic_algorithms(mode)


def _real_training(vrl):
    """No files loaded except the requested checkout's source and packages."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with patch.object(torch.cuda, "synchronize", side_effect=AssertionError("CPU only")):
        engine = train.Engine(vrl, "cpu")
        engine.reset()
        a, b = _batch(), _batch(1)
        expected = vision_step._step(
            engine._trainer, deepcopy(engine._model), dict(a),
        )
        with (
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("no step D2H")),
            patch.object(train, "_hash", side_effect=AssertionError("no step hash")),
            patch.object(engine._model, "state_dict", side_effect=AssertionError("no step copy")),
        ):
            engine.step(a)
        first = engine.finish()
        assert first["losses"] == [float(expected["loss"]["total"])]
        assert first["final_sha256"] == vision_step._hash(expected["after_sgd"])
        assert first["final_sha256"] != first["initial_sha256"]
        model_identity = id(engine._model)
        outputs = []
        for _ in range(2):
            engine.reset()
            assert model_identity == id(engine._model)
            engine.step(a)
            engine.step(b)
            result = engine.finish()
            assert result["steps"] == 2 and result["samples"] == 3
            assert result["h2d_ms"] == [0.0, 0.0]
            assert result["wall_ms"] >= result["train_total_ms"] > 0
            assert result["initial_sha256"] == first["initial_sha256"]
            assert result["losses"][0] == first["losses"][0]
            assert result["final_sha256"] != first["final_sha256"]
            json.dumps(result, allow_nan=False)
            outputs.append(result)
        assert outputs[0]["final_sha256"] == outputs[1]["final_sha256"]
        assert outputs[0]["losses"] == outputs[1]["losses"]
        assert "candidate_valid_mask" not in a
        engine.reset(seed=42)
        engine.step(a)
        other = engine.finish()
        assert other["initial_sha256"] != first["initial_sha256"]


@pytest.mark.skipif("VRL_TEST_CHECKOUT" not in os.environ, reason="optional VRL checkout")
def test_actual_vrl_cpu_sgd_replay(tmp_path):
    vrl = Path(os.environ["VRL_TEST_CHECKOUT"]).resolve(strict=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", XDG_CACHE_HOME=str(tmp_path), TMPDIR=str(tmp_path))
    path = Path(__file__).resolve()
    command = (
        "import sys, runpy, pathlib; sys.path.insert(0,sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['_real_training'](pathlib.Path(sys.argv[3]))"
    )
    subprocess.run(
        [str(vrl / ".venv/bin/python"), "-I", "-B", "-c", command,
         str(path.parents[2]), str(path), str(vrl)],
        cwd=tmp_path, env=env, check=True, timeout=180,
    )

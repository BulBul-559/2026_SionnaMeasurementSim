"""A real tiny scene; no writes outside pytest's per-test directory."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import ObservationSpec, TruthSpec
from sionna_measurement_sim.domain.channel_ops import sample_cir
from sionna_measurement_sim.io.stage_store import checksum, open_obs, open_truth

CONFIG = Path("config/stages")


def run_cli(*args: str, forbidden: tuple[str, ...]) -> None:
    source = f"""
import sys
from sionna_measurement_sim.app.cli import main
assert main(sys.argv[1:]) == 0
loaded = [k for k in sys.modules if k.startswith({forbidden!r})]
assert not loaded, loaded
"""
    subprocess.run(
        [sys.executable, "-B", "-c", source, *args],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        timeout=150,
    )


def test_three_observations_one_parent(tmp_path):
    truth = tmp_path / "t"
    run_cli(
        "simulate",
        "--config",
        str(CONFIG / "truth.yaml"),
        "--output-dir",
        str(truth),
        forbidden=(
            "sionna.phy",
            "sionna_measurement_sim.phy",
            "sionna_measurement_sim.visualization.report",
            "sionna_measurement_sim.config.stages",
            "sionna_measurement_sim.domain.noise",
        ),
    )
    parent = open_truth(truth)
    before = {p.name: checksum(p) for p in truth.iterdir()}
    with h5py.File(truth / "truth.h5") as t:
        assert set(t) == {"axes", "links", "devices", "channel", "meta", "quality", "scene"}
        assert t["channel/cfr"].shape == (2, 2, 2, 1, 48)
        cir = t["channel/cir"]
        sampled = sample_cir(
            cir["coefficients"][:],
            cir["delays_s"][:],
            cir["valid"][:],
            t["axes/frequencies_hz"][:] - t["axes/carrier_hz"][()],
        )
        ref = t["channel/cfr"][:]
        assert np.linalg.norm(sampled - ref) / np.linalg.norm(ref) < 2e-5
    ids = set()
    scores = []
    for key in ("clean", "10", "20"):
        obs = tmp_path / key
        config = CONFIG / f"srs-{key}.yaml"
        if key == "clean":
            run_cli(
                "--config",
                str(config),
                "observe",
                "--truth",
                str(truth),
                "--output-dir",
                str(obs),
                forbidden=(
                    "sionna.rt",
                    "sionna_measurement_sim.adapters.sionna_rt",
                    "sionna_measurement_sim.rt",
                ),
            )
        else:
            observe(ObservationSpec.model_validate(yaml.safe_load(config.read_text())), truth, obs)
        child = open_obs(obs, parent)
        ids.add(child.obs_id)
        with h5py.File(obs / "obs.h5") as o:
            assert not set(o).intersection({"channel", "labels", "paths", "quality", "metrics"})
            assert o["status/estimation_success"][:].all()
            assert np.all(o["status/detection"].asstr()[:] == "not_run")
            assert o["signal/rx_grid"].shape == (4, 2, 14, 48)
        out = tmp_path / ("score-" + key)
        if key == "clean":
            run_cli(
                "evaluate",
                "--truth",
                str(truth),
                "--obs",
                str(obs),
                "--output-dir",
                str(out),
                forbidden=("sionna.rt", "sionna_measurement_sim.phy", "sionna_measurement_sim.rt"),
            )
        else:
            evaluate(truth, obs, out)
        result = json.loads((out / "metrics.json").read_text())
        assert result["obs_id"] == child.obs_id
        m = result["metrics"]
        assert [m[k]["resource_count"] for k in ("measured", "interpolated", "extrapolated")] == [
            24,
            23,
            1,
        ]
        assert m["measured"]["scored"] == 4
        scores.append(m["measured"]["nmse"])
    assert len(ids) == 3
    assert scores[0] < 1e-10
    assert scores[1] == pytest.approx(10 * scores[2], rel=1e-4)
    assert before == {p.name: checksum(p) for p in truth.iterdir()}


@pytest.mark.parametrize("synthetic", [False, True])
def test_products_preserve_geometry_and_replay(tmp_path, monkeypatch, synthetic):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = yaml.safe_load((CONFIG / "truth.yaml").read_text())
    spec["rt"]["synthetic_array"] = synthetic
    spec["products"] = ["cir", "cfr", "labels", "paths"]
    full = simulate(TruthSpec.model_validate(spec), tmp_path / "full")
    spec["products"] = ["cir"]
    compact = simulate(TruthSpec.model_validate(spec), tmp_path / "compact")
    with (
        h5py.File(full.directory / "truth.h5") as a,
        h5py.File(compact.directory / "truth.h5") as b,
    ):
        for name in (
            "geometric_exists",
            "los_exists",
            "nlos_exists",
            "path_count",
        ):
            np.testing.assert_array_equal(a["quality/" + name][:], b["quality/" + name][:])
        assert "channel/cfr" not in b and "paths" not in b and "labels" not in b
        np.testing.assert_array_equal(
            a["labels/path_power_db"][:], a["quality/incoherent_path_power_db"][:]
        )
        np.testing.assert_allclose(
            a["quality/incoherent_path_power_db"][:],
            b["quality/incoherent_path_power_db"][:],
            atol=1e-4,
            rtol=0,
        )

        # RT can enumerate the same paths in different orders in two independent solves.
        # Compare complete (delay, coefficient) pairs per snapshot and antenna, never
        # the separate marginals. A changed coefficient-delay association must fail.
        def ordered(h):
            g = h["channel/cir"]
            z = g["coefficients"][:]
            tau = g["delays_s"][:]
            mask = g["valid"][:]
            order = np.lexsort((z.imag, z.real, tau, mask), axis=-1)
            return [np.take_along_axis(v, order, axis=-1) for v in (mask, tau, z)]

        for left, right in zip(ordered(a), ordered(b), strict=True):
            if left.dtype.kind == "b":
                np.testing.assert_array_equal(left, right)
            elif left.dtype.kind == "c":
                # Independent float32 RT solves may differ by roundoff in carrier phase.
                np.testing.assert_allclose(left, right, rtol=2e-4, atol=2e-10)
            else:
                np.testing.assert_allclose(left, right, rtol=5e-7, atol=1e-15)
    spec_o = ObservationSpec(protocol="nr_srs", num_prb=4, spacing_hz=30000)
    one = observe(spec_o, full.directory, tmp_path / "one")
    two = observe(spec_o, compact.directory, tmp_path / "two")
    with h5py.File(one.directory / "obs.h5") as a, h5py.File(two.directory / "obs.h5") as b:
        np.testing.assert_allclose(
            a["estimates/cfr"][:], b["estimates/cfr"][:], atol=1e-10, rtol=2e-5, equal_nan=True
        )
        assert np.isnan(a["estimates/cfr"][:, :, :, 1::2]).all()
    with pytest.raises(ValueError, match="different truth"):
        evaluate(full.directory, two.directory, tmp_path / "wrong")
    with pytest.raises(FileExistsError):
        observe(spec_o, compact.directory, two.directory)
    with pytest.raises(ValueError, match="separate"):
        observe(spec_o, compact.directory, compact.directory / "other")
    with pytest.raises(ValueError, match="outside"):
        observe(
            spec_o.model_copy(update={"num_prb": 5}), compact.directory, tmp_path / "out-of-band"
        )
    assert not (tmp_path / "out-of-band").exists()


def test_pusch_offline_end_to_end(tmp_path, monkeypatch):
    from sionna_measurement_sim.config.stages import PuschSpec

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    request = yaml.safe_load((CONFIG / "truth-siso.yaml").read_text())
    t = simulate(TruthSpec.model_validate(request), tmp_path / "truth")
    before = checksum(t.directory / "truth.h5")
    config = yaml.safe_load((CONFIG / "pusch-clean.yaml").read_text())
    for label, snr in (("clean", None), ("noisy", -5)):
        if snr is not None:
            config["impairments"] = [{"kind": "awgn", "snr_db": snr}]
        recipe = PuschSpec.model_validate(config)
        o = observe(recipe, t.directory, tmp_path / label)
        with h5py.File(o.directory / "obs.h5") as h:
            assert h["estimates/decoded_bits"].shape == (2, 1256)
            assert "channel" not in h and "transmit" not in h
            assert np.all(h["status/decoder_n0"][:] > 0)
            assert np.all((h["status/noise_variance"][:] == 0) == (snr is None))
            np.testing.assert_array_equal(np.unique(h["resources/symbol_index"][:]), [2, 11])
        result = evaluate(t.directory, o.directory, tmp_path / ("score-" + label))
        assert result["failed"] == 0
        assert result["decoder"]["completed"] == 2
        assert result["decoder"]["scored_bits"] == 2512
        assert result["decoder"]["crc_pass_with_wrong_bits"] == 0
        if snr is None:
            assert result["decoder"]["ber"] == result["decoder"]["bler"] == 0
            assert result["metrics"]["measured"]["nmse"] < 1e-10
        else:
            assert result["decoder"]["ber"] > 0
            assert result["decoder"]["bler"] == 1
        assert before == checksum(t.directory / "truth.h5")
    request["products"] = ["cfr"]
    no_cir = simulate(TruthSpec.model_validate(request), tmp_path / "cfr")
    with pytest.raises(ValueError, match="requires published CIR"):
        observe(recipe, no_cir.directory, tmp_path / "without-cir")
    assert not (tmp_path / "without-cir").exists()

"""Real small-scene A/B boundaries. No receiver imports during A or labels required by B."""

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

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.stage_store import open_obs, open_truth, publish_truth

_CONFIG = Path("config/stages")
# Install before importing even the CLI. Capture failed attempts too, so a
# receiver import hidden behind a try/except ImportError is still detected.
_GUARDED_SIMULATE = """
import sys
blocked = (
    "sionna.phy",
    "sionna_measurement_sim.phy",
    "sionna_measurement_sim.app.observe",
    "sionna_measurement_sim.config.stages",
    "sionna_measurement_sim.domain.observation_index",
    "sionna_measurement_sim.domain.noise",
)
def forbidden(name):
    return any(name == pkg or name.startswith(pkg + ".") for pkg in blocked)

attempts = []
class NoReceiver:
    def find_spec(self, fullname, path=None, target=None):
        if forbidden(fullname):
            attempts.append(fullname)
            raise ModuleNotFoundError(f"Receiver disabled: {fullname}", name=fullname)

assert not any(map(forbidden, sys.modules))
sys.meta_path.insert(0, NoReceiver())
from sionna_measurement_sim.app.cli import main
result = main(sys.argv[1:])
assert result == 0, result
assert "sionna.rt" in sys.modules, "RT must run inside the guarded interpreter"
assert not attempts, attempts
assert not any(map(forbidden, sys.modules))
"""


@pytest.fixture(scope="module")
def full_truth(tmp_path_factory):
    root = tmp_path_factory.mktemp("protocol_boundary")
    config = yaml.safe_load((_CONFIG / "truth-siso.yaml").read_text())
    config["input"]["max_ue"] = 1
    config["rt"] = dict(
        max_depth=1, specular_reflection=False, samples_per_src=2048, max_num_paths_per_src=512
    )
    config["products"] = ["cfr", "cir", "paths", "labels"]
    request = root / "config.yaml"
    request.write_text(yaml.safe_dump(config))
    output = root / "T"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        DRJIT_THREAD_COUNT="1",
        MPLCONFIGDIR=str(root / "mpl"),
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            _GUARDED_SIMULATE,
            "simulate",
            "--config",
            str(request),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
        timeout=150,
    )
    return open_truth(output)


def _payload(path):
    result = {}

    def copy(name, obj):
        if isinstance(obj, h5py.Dataset) and not name.startswith(("meta/", "source/")):
            result[name] = obj.asstr()[()] if h5py.check_string_dtype(obj.dtype) else obj[()]

    with h5py.File(path, "r") as h:
        h.visititems(copy)
    return result


def _equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], strict=True, err_msg=key)


def test_guarded_truth_contains_real_propagation_products(full_truth):
    with h5py.File(full_truth.directory / "truth.h5", "r") as h:
        assert set(h["meta/products"].asstr()[:]) == {"labels", "cfr", "cir", "paths"}
        assert h["paths/valid"][:].any() and h["channel/cir/valid"][:].any()
        assert np.any(h["channel/cfr"][:] != 0)
        assert np.isfinite(h["labels/first_path_delay_s"][:]).all()


@pytest.fixture(scope="module")
def unlabelled(full_truth):
    root = full_truth.directory
    original = json.loads((root / "manifest.json").read_bytes())
    recipe = original["recipe"]
    products = [p for p in original["products"] if p != "labels"]
    recipe["spec"]["products"] = products
    # Copy physical datasets exactly. The normal publisher regenerates all
    # identities and checksums from the reduced request, without any new RT.
    fields = {k: v for k, v in _payload(root / "truth.h5").items() if not k.startswith("labels/")}
    copy = publish_truth(root.parent / "T-no-labels", TruthData(fields, recipe, tuple(products)))
    assert copy.truth_id != full_truth.truth_id
    _equal(fields, _payload(copy.directory / "truth.h5"))
    return open_truth(copy.directory)


@pytest.mark.parametrize("protocol", ["nr_srs", "nr_pusch"])
def test_labels_do_not_change_receiver(full_truth, unlabelled, tmp_path, monkeypatch, protocol):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if protocol == "nr_srs":
        config = yaml.safe_load((_CONFIG / "srs-20.yaml").read_text())
        config["iq"] = dict(fft_size=128, cp_length=48, half_width=8)
    else:
        config = yaml.safe_load((_CONFIG / "pusch-clean.yaml").read_text())
    spec = parse_observation(dict(config, save_rx=True))
    outputs = []
    for parent in (full_truth, unlabelled):
        ref = observe(spec, parent.directory, tmp_path / parent.truth_id)
        assert open_obs(ref.directory, parent) == ref
        assert open_truth(parent.directory) == parent
        outputs.append(ref)

    assert outputs[0].obs_id != outputs[1].obs_id
    left, right = (_payload(o.directory / "obs.h5") for o in outputs)
    # Compare all payload, including masks, pilots, axes, noise, RX, state and bits.
    _equal(left, right)
    assert left["status/estimation_success"].all()
    assert np.any(left["signal/rx_grid"] != 0)
    assert np.isfinite(left["estimates/cfr"]).any()
    if protocol == "nr_srs":
        assert np.any(left["signal/rx_iq"] != 0)
        assert (left["status/noise_variance"] > 0).all()
    else:
        assert (left["status/decoding"] == "crc_pass").all()
        assert np.isin(left["estimates/decoded_bits"], [0, 1]).all()

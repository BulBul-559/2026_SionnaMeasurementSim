"""Physical, storage and replay checks on one CPU-only LoS link."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.adapters.sionna_rt.shape_contracts import broadcast_path_metadata
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import ObservationSpec, TruthSpec
from sionna_measurement_sim.domain.channel_ops import sample_cir
from sionna_measurement_sim.io.compact_cir import open_compact_cir, publish_compact_cir
from sionna_measurement_sim.io.stage_contract import TRUTH, validate_stage

_C = 299792458.0
_FC = 3.5e9


@pytest.fixture
def link(tmp_path):
    source = Path("tests/fixtures/scenes/test/test5.json")
    raw = json.loads(source.read_text())
    # Avoid boresight symmetry, so swapping the two spatial positions is visible.
    raw["ue_points"][0].update(x=2.3, y=4.2, z=1.1)
    labels = tmp_path / "link.json"
    labels.write_text(json.dumps(raw))
    return dict(
        label_file=str(labels), scene_file=str(source.with_name("scene.xml")), max_bs=1, max_ue=1
    )


def _run(
    link, out, synthetic, *, los=True, tx="cross", rx="cross", products=("cfr", "cir", "paths")
):
    spec = TruthSpec(
        input=link,
        direction="uplink",
        ue={"num_cols": 2, "polarization": tx},
        bs={"num_rows": 2, "polarization": rx},
        grid={"carrier_hz": _FC, "count": 48, "spacing_hz": 30e3},
        rt={"los": los, "synthetic_array": synthetic, "specular_reflection": False},
        products=products,
    )
    simulate(spec, out, device="cpu")
    return out / "truth.h5"


@pytest.mark.parametrize("synthetic", [False, True])
def test_cross_port_order_slants_and_delay_geometry(link, tmp_path, synthetic):
    with h5py.File(_run(link, tmp_path / "cross", synthetic)) as t:
        np.testing.assert_array_equal(t["devices/tx_array_shape"][:], [1, 2])
        np.testing.assert_array_equal(t["devices/rx_array_shape"][:], [2, 1])
        assert t["channel/cfr"].shape == (1, 1, 4, 4, 48)
        H = t["channel/cfr"][0, 0]
        assert t["paths/a"].shape == (1, 4, 4, 1)
        assert t["paths/valid"][:].all()
        assert t["quality/path_count"][0] == 1
        cir = t["channel/cir"]
        cfr = sample_cir(
            cir["coefficients"][:],
            cir["delays_s"][:],
            cir["valid"][:],
            t["axes/frequencies_hz"][:] - _FC,
        )
        np.testing.assert_allclose(cfr[0, 0], H, atol=1e-8, rtol=2e-6)
        tx = np.array([[2.3, 4.2, 1.1]]) + np.array([[0, -1, 0], [0, 1, 0]]) * _C / (4 * _FC)
        rx = np.array([[2.0, 4.0, 2.4]]) + np.array([[0, 0, 1], [0, 0, -1]]) * _C / (4 * _FC)
        if synthetic:
            delay = np.full((2, 2), np.linalg.norm(tx.mean(axis=0) - rx.mean(axis=0)) / _C)
        else:
            delay = np.linalg.norm(rx[:, None] - tx[None], axis=-1) / _C
        np.testing.assert_allclose(
            t["paths/tau_s"][0, :, :, 0], np.tile(delay, (2, 2)), atol=4e-15, rtol=0
        )

    # Independently rotate the four single-polarized channels to the +/-45° basis.
    def single(rx, tx):
        file = _run(link, tmp_path / (rx + tx), synthetic, tx=tx, rx=rx, products=("cfr",))
        with h5py.File(file) as t:
            return t["channel/cfr"][0, 0, :, :, 24]

    vh = np.block([[single(rx, tx) for tx in ("V", "H")] for rx in ("V", "H")])
    rotation = np.kron(np.array([[1, -1], [1, 1]]) / np.sqrt(2), np.eye(2))
    expected = rotation @ vh @ rotation.T
    np.testing.assert_allclose(H[:, :, 24], expected, atol=1e-8, rtol=2e-6)
    wrong = expected[[0, 2, 1, 3]][:, [0, 2, 1, 3]]
    assert np.linalg.norm(H[:, :, 24] - wrong) > np.linalg.norm(expected)


@pytest.mark.parametrize("full", [False, True])
def test_explicit_cross_empty_paths_preserve_all_ports(link, tmp_path, full):
    products = ("cfr", "cir", "paths", "labels") if full else ("cfr", "cir")
    truth = tmp_path / "empty"
    with h5py.File(_run(link, truth, False, los=False, products=products)) as t:
        assert t["channel/cir/valid"].shape == (1, 1, 4, 4, 0)
        assert not np.any(t["channel/cfr"][:])
        assert not t["quality/geometric_exists"][0]
        assert t["quality/path_count"][0] == 0
        if full:
            assert t["paths/vertices_m"].shape == (1, 4, 4, 0, 1, 3)
            assert np.isnan(t["labels/first_path_delay_s"][0])
    compact = tmp_path / "compact"
    publish_compact_cir(truth, compact)
    with open_compact_cir(compact, truth_dir=truth) as c:
        assert c.shape == (1, 1, 4, 4, 0)
        assert np.all(c.read_rows([0, 15]).reason == "no_geometric_path")


def test_asymmetric_ports_compact_replay_and_tamper_checks(link, tmp_path):
    truth = tmp_path / "asymmetric"
    filename = _run(link, truth, False, tx="V")
    compact = tmp_path / "compact"
    publish_compact_cir(truth, compact)
    with open_compact_cir(compact, truth_dir=truth) as c, h5py.File(filename) as t:
        assert c.shape == (1, 1, 4, 2, 1)
        restored = c.read_rows(range(8)).cfr([_FC])
        np.testing.assert_allclose(
            restored.reshape(4, 2), t["channel/cfr"][0, 0, :, :, 24], atol=1e-8
        )
    srs = ObservationSpec(protocol="nr_srs", spacing_hz=30e3, num_prb=4, save_rx=True)
    first, second = tmp_path / "clean", tmp_path / "replayed"
    observe(srs, truth, first)
    observe(srs, truth, second, replay=first)
    with h5py.File(first / "obs.h5") as a, h5py.File(second / "obs.h5") as b:
        assert a["status/estimation_success"][:].all()
        assert b["estimates/cfr"].shape == (1, 4, 2, 48)
        np.testing.assert_array_equal(a["estimates/cfr"][:], b["estimates/cfr"][:])
    # Faults stay in a private in-memory copy of this fixture.
    with h5py.File(filename, "r+", driver="core", backing_store=False) as t:
        t["devices/rx_polarization"][()] = "V"
        with pytest.raises(ValueError, match="CFR antenna axes"):
            validate_stage(t, TRUTH)
        t["devices/rx_polarization"][()] = "cross"
        t["paths/valid"][0, 0, 0, 0] = False
        with pytest.raises(ValueError, match="path validity"):
            validate_stage(t, TRUTH)
        t["paths/valid"][0, 0, 0, 0] = True
        t["paths/tau_s"][0, 0, 0, 0] += 1e-9
        with pytest.raises(ValueError, match="path delay axes"):
            validate_stage(t, TRUTH)
        del t["paths/valid"]
        t["paths/valid"] = np.ones((1, 2, 4, 1), bool)
        with pytest.raises(ValueError, match="path antenna axes"):
            validate_stage(t, TRUTH)


def test_paths_only_cross_on_transmit_correctly_counts_spatial_slots(link, tmp_path):
    with h5py.File(_run(link, tmp_path / "paths", True, rx="H", products=("paths",))) as t:
        assert "channel" not in t
        assert t["paths/a"].shape == (1, 2, 4, 1)
        assert t["quality/path_count"][0] == 1


@pytest.mark.parametrize("bad", [(1, 1, 2, 2, 1), (1, 1, 3, 2, 0), (1, 2, 2, 2, 0)])
def test_empty_compatibility_never_repairs_nonempty_or_wrong_axes(bad):
    with pytest.raises(ValueError, match="axes"):
        broadcast_path_metadata(np.empty(bad), (1, 1, 4, 4, bad[-1]))

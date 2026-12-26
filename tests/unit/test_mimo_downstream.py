"""Analytic SU-MIMO channels and disjoint pilot combs. No solver, decoder or GPU."""

import json
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_stage_alignment import _truth
from test_training_view import _entry, _index, _plan

from sionna_measurement_sim.app import observe
from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.payload import draw_bits
from sionna_measurement_sim.domain.precoding import matrix_digest
from sionna_measurement_sim.io.stage_store import checksum, publish_truth
from sionna_measurement_sim.phy.offline_grid import Frame, Reception
from sionna_measurement_sim.postprocess import measurement_summary
from sionna_measurement_sim.training.stage_view import TrainingView


def _pilots(spec, seeds):
    # Physical TX order is already applied. The receiver sees only its pilot tones.
    w = np.eye(2) if spec.layers == 2 else np.array([[1], [1j]])
    w = w[list(spec.port_order)].astype(complex) / np.sqrt(2)
    p = np.zeros((spec.layers, 14, 48), complex)
    for layer in range(spec.layers):
        p[layer, (2, 11), layer::2] = 1
    tx = np.einsum("tl,lsf->tsf", w, p)[None]
    measured = p[:, 2] != 0

    def receive(rx, _):
        value = np.where(measured, rx[:, :, None, 2], np.nan)
        n = len(rx)
        extra = {
            "status/receiver_code": np.zeros(n, np.int32),
            "status/decoder_n0": np.ones(n),
            "status/decoding": np.repeat("crc_pass", n),
            "estimates/decoded_bits": draw_bits(n, 8, seeds),
        }
        missing = np.zeros_like(measured)
        masks = dict(measured=measured, interpolated=missing, extrapolated=missing)
        return Reception(value, masks, np.ones(n, bool), extra)

    return Frame(
        tx,
        p,
        measured.any(0)[None] & (p != 0).any(0),
        np.repeat(np.arange(spec.layers)[:, None], 2, axis=1),
        np.ones(spec.layers),
        0,
        "test_pilot_grid",
        receive,
        w,
        np.array([0, 2])[: spec.layers],
    )


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(observe, "pusch_frame", _pilots)
    data = _truth(rx_ports=2, tx_ports=2)
    f = data.fields
    h = f["channel/cfr"]
    h[:, :, 0, 1] *= 1j
    h[:, :, 1, 1] *= -1j
    h[0, 0] = 1  # singular across every tone of one record
    gain = h[..., :1].copy()
    f["channel/cir/coefficients"] = gain
    f["channel/cir/delays_s"] = np.zeros(gain.shape)
    f["channel/cir/valid"] = np.ones(gain.shape, bool)
    parent = publish_truth(tmp_path / "T", replace(data, products=("cfr", "cir")))
    plan = _plan(tmp_path, _entry(parent))

    def capture(layers=2, trial=0, order=(1, 0)):
        spec = parse_observation(
            dict(
                protocol="nr_pusch_mimo",
                tx_ports=2,
                layers=layers,
                tpmi=0 if layers == 2 else 4,
                num_prb=4,
                port_order=order,
                trial_id=trial,
            )
        )
        return observe._observe(spec, parent.directory, tmp_path / f"O{trial}", None, 64)

    return plan, parent, h.reshape(-1, 2, 2, 48), capture


@pytest.mark.parametrize("layers", [1, 2])
def test_effective_channel_once_and_one_tb_per_ue(tmp_path, scene, layers):
    plan, parent, physical, capture = scene
    a, b = capture(layers), capture(layers, 1)
    metrics = evaluate(parent.directory, a.directory, tmp_path / "C", details=True, block_frames=3)
    assert metrics["reference"] == "sampled_cir"
    assert metrics["channel_reference"] == "effective_hw"
    assert metrics["total"] == metrics["received_frames"] == metrics["decoder"]["completed"] == 16
    assert metrics["decoder"]["scored_bits"] == 16 * 8
    assert metrics["metrics"]["measured"]["nmse"] == pytest.approx(0, abs=1e-24)
    assert metrics["spatial_separation"]["matrices"] == 16 * 48
    assert metrics["spatial_separation"]["rank_deficient_active"] == (48 if layers == 2 else 0)
    details = pq.read_table(tmp_path / "C/details.parquet").to_pylist()
    assert len(details) == 16 and all(r["channel_reference"] == "effective_hw" for r in details)
    assert "effective_hw" in (tmp_path / "C/index.html").read_text()

    root, pin = _index(plan, "paired", [a, b])
    info = json.loads((root / "manifest.json").read_bytes())
    assert info["schema"] == "sionna_training_index_v2"
    assert info["axes"]["dmrs_ports"] == [0, 2][:layers]
    w = (np.array([[1j], [1]]) if layers == 1 else np.array([[0, 1], [1, 0]])) / np.sqrt(2)
    assert info["axes"]["precoder_sha256"] == matrix_digest(w)
    order = [18, 2, 15, 18, 0]
    expected = (physical[np.array(order) % 16].swapaxes(2, 3) @ w).swapaxes(2, 3)
    with TrainingView(root, pin, split="train", max_open=1) as view:
        batch = view.read(order)
    assert batch.channel_reference == "effective_hw"
    np.testing.assert_allclose(batch.target, expected)
    np.testing.assert_allclose(batch.cfr, np.where(batch.valid[:, None], expected, 0))

    root, pin = _index(plan, "obs", [a, b])
    parent.directory.rename(tmp_path / "offline")
    with TrainingView(root, pin, split="train", max_open=1) as view:
        features = view.read(order)
    assert features.target is None and features.channel_reference == "effective_hw"
    np.testing.assert_array_equal(features.cfr, batch.cfr)


def test_rotated_precoders_cannot_share_a_cohort(tmp_path, scene):
    plan, _, _, capture = scene
    with pytest.raises(ValueError, match="incompatible channel axes"):
        _index(plan, "paired", [capture(), capture(trial=1, order=(0, 1))])
    assert not (tmp_path / "paired").exists()


def test_v1_stays_physical_and_rejects_effective_targets(tmp_path, scene):
    plan, _, h, capture = scene
    root, pin = _index(plan, "truth")
    assert json.loads((root / "manifest.json").read_bytes())["schema"] == "sionna_training_index_v1"
    with TrainingView(root, pin, split="train") as view:
        batch = view.read([4, 0, 4])
    np.testing.assert_array_equal(batch.cfr, h[[4, 0, 4]])
    assert batch.channel_reference is batch.target is None

    root, _ = _index(plan, "paired", [capture()])
    path = root / "manifest.json"
    meta = json.loads(path.read_bytes())
    meta["schema"] = "sionna_training_index_v1"
    path.write_text(json.dumps(meta))
    with (
        pytest.raises(ValueError, match="unsupported training index"),
        TrainingView(root, checksum(path), split="train"),
    ):
        pytest.fail("a v1 index must not expose effective channel targets")


def test_mixed_reports_keep_explicit_reference():
    def flat(*items):
        return list(measurement_summary.flat_rows(items))

    base = dict(
        metrics={k: {} for k in measurement_summary.REGIONS},
        energy_sums={k: {} for k in measurement_summary.REGIONS},
    )
    mimo = dict(base, channel_reference="effective_hw")
    assert "channel_reference" not in flat(base)[0]
    assert [r["channel_reference"] for r in flat(base, mimo)] == [None, "effective_hw"]
    assert [r["channel_reference"] for r in flat(mimo, base)] == ["effective_hw", None]


@pytest.mark.parametrize("field,value", [("dmrs_ports", [2, 0]), ("precoder_sha256", "0" * 64)])
def test_data_must_match_pinned_spatial_axes(scene, field, value):
    plan, _, _, capture = scene
    root, _ = _index(plan, "paired", [capture()])
    path = root / "manifest.json"
    meta = json.loads(path.read_bytes())
    meta["axes"][field] = value
    path.write_text(json.dumps(meta))
    with (
        TrainingView(root, checksum(path), split="train") as view,
        pytest.raises(ValueError, match="precoder or DMRS ports"),
    ):
        view.read([1, 0])


def test_existing_srs_pair_keeps_v1_and_physical_channels(tmp_path):
    from test_stage_alignment import _request

    parent = publish_truth(tmp_path / "T", _truth())
    child = observe.observe(_request(), parent.directory, tmp_path / "O")
    root, pin = _index(_plan(tmp_path, _entry(parent)), "paired", [child])
    meta = json.loads((root / "manifest.json").read_bytes())
    assert meta["schema"] == "sionna_training_index_v1"
    assert "channel_reference" not in meta["axes"]
    with TrainingView(root, pin, split="train") as view:
        batch = view.read([2, 1, 2])
    assert batch.channel_reference is None
    np.testing.assert_array_equal(batch.target[:, 0, 0, 0], [3, 2, 3])
    result = evaluate(parent.directory, child.directory, tmp_path / "C", details=True)
    assert result["reference"] == "exact_cfr" and "channel_reference" not in result
    assert "channel_reference" not in pq.read_schema(tmp_path / "C/details.parquet").names

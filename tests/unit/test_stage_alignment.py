"""Cross-file checks using analytic channels and the actual observation adapters."""

import json
from dataclasses import replace

import h5py
import numpy as np
import pytest
from test_stage_contract import fixture

from sionna_measurement_sim.app.evaluate import evaluate
from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.io.observation_stream import publish_blocks
from sionna_measurement_sim.io.stage_store import (
    checksum,
    open_obs,
    publish_obs,
    publish_truth,
    read_observation_manifest,
)


def _truth(*, direction="uplink", legacy=False, rx_ports=1, tx_ports=1):
    data = fixture(direction=direction, legacy=legacy)
    f = data.fields
    # Two snapshots. Non-contiguous global IDs, non-canonical storage order.
    tx = np.repeat([9, 6, 14, 45], 2)
    rx = np.tile([42, 7], 4)
    for key in list(f):
        if (
            key.startswith("quality/")
            or key == "links/scene_id"
            or key.endswith(("_positions_m", "_orientation_rad"))
        ):
            if np.ndim(f[key]) == 2 and key.startswith("quality/"):
                f[key] = np.full((2, 8), f[key][0, 0])
            else:
                f[key] = np.repeat(f[key][:1], 8, axis=0)
    f["links/tx_id"] = tx
    f["links/rx_id"] = rx
    f["links/link_id"] = (tx << 32) | rx
    f["axes/time_s"] = np.array([0.0, 0.01])
    f["devices/rx_array_shape"] = [1, rx_ports]
    f["devices/tx_array_shape"] = [1, tx_ports]
    gain = np.arange(1, 17).reshape(2, 8)
    f["channel/cfr"] = np.broadcast_to(
        gain[..., None, None, None], (2, 8, rx_ports, tx_ports, 48)
    ).astype(np.complex64)
    f["quality/mean_cfr_power_db"] = 20 * np.log10(gain)
    return data


def _request(joint=False, *, trial=7, **kw):
    spec = {"protocol": "nr_srs", "spacing_hz": 30000, "num_prb": 3, "save_rx": True}
    if joint:
        spec.update(protocol="nr_srs_joint", groups=[[45, 9], [14, 6]])
    else:
        spec["srs"] = {"slot_number": 3, "trigger_mode": "periodic"}
    return parse_observation({**spec, "trial_id": trial, **kw})


def _observe(tmp_path, monkeypatch, *, joint=False, truth=None, **kw):
    t = publish_truth(tmp_path / "T", truth or _truth())
    with monkeypatch.context() as m:
        m.setattr("sionna_measurement_sim.app.observe.publish_obs", lambda path, data: data)
        return observe(_request(joint, **kw), t.directory, tmp_path / "capture")


def _rows(data, rows):
    return replace(
        data,
        fields={
            key: val if key.startswith(("axes/", "resources/")) else val[rows]
            for key, val in data.fields.items()
        },
    )


def _stream(path, data):
    return publish_blocks(
        path,
        _rows(data, slice(0, 1)),
        iter([_rows(data, slice(1, None))]),
        len(data.fields["index/observation_id"]),
    )


@pytest.mark.parametrize("publish", [publish_obs, _stream])
@pytest.mark.parametrize(
    "key",
    [
        "index/trial_id",
        "index/frame_id",
        "index/rx_id",
        "index/link_id",
        "index/snapshot_id",
        "index/observation_id",
        "index/group_id",
        "members/tx_id",
        "recipe/groups",
    ],
)
def test_bad_association_never_published(tmp_path, monkeypatch, publish, key):
    joint = key in {"index/group_id", "members/tx_id", "recipe/groups"}
    data = _observe(tmp_path, monkeypatch, joint=joint)
    f = data.fields
    if key == "index/snapshot_id":
        f[key] = 1 - f[key]
    elif key == "members/tx_id":
        f[key] = f[key] + 100
        f["members/link_id"] = (f[key] << 32) | f["index/rx_id"][:, None]
    elif key == "recipe/groups":
        data.recipe["spec"]["groups"] = [[6, 9], [14, 45]]
    else:
        f[key] = f[key] + 100
    with pytest.raises(ValueError, match="alignment|outside parent plan|out-of-order"):
        publish(tmp_path / "bad", data)
    assert {path.name for path in tmp_path.iterdir()} == {"T"}


@pytest.mark.parametrize(
    "defect",
    ["carrier", "time", "spacing", "missing_cir", "downlink", "ports", "unmatched", "grid_size"],
)
def test_bad_physical_reference(tmp_path, monkeypatch, defect):
    data = _observe(tmp_path, monkeypatch)
    f = data.fields
    if defect == "carrier":
        f["axes/carrier_hz"] += 1e6
        f["axes/frequencies_hz"] += 1e6
    elif defect == "time":
        f["axes/time_s"][1] *= 2
    elif defect == "spacing":
        data.recipe["spec"]["spacing_hz"] += 1
    elif defect == "grid_size":
        data.recipe["spec"]["num_prb"] += 1
    elif defect == "missing_cir":
        data.recipe["source"] = "sampled_cir"
    else:
        options = {
            "downlink": {"direction": "downlink"},
            "ports": {"rx_ports": 2},
            "unmatched": {"legacy": True},
        }
        data = replace(data, parent=publish_truth(tmp_path / "other", _truth(**options[defect])))
    with pytest.raises(ValueError, match="alignment|disagree|CIR|uplink|unmatched"):
        publish_obs(tmp_path / "bad", data)
    assert not (tmp_path / "bad").exists()


def test_open_obs_rechecks_resealed_local_publication(tmp_path, monkeypatch):
    data = _observe(tmp_path, monkeypatch)
    out = tmp_path / "O"
    publish_obs(out, data)
    with h5py.File(out / "obs.h5", "r+") as o:
        o["index/rx_id"][0] += 1
    manifest = out / "manifest.json"
    record = json.loads(manifest.read_bytes())
    record["file"]["sha256"] = checksum(out / "obs.h5")
    manifest.write_text(json.dumps(record))
    read_observation_manifest(out)  # local integrity is insufficient for a verified pair
    with pytest.raises(ValueError, match="alignment mismatch: index/rx_id"):
        open_obs(out, data.parent)


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("publish", [publish_obs, _stream])
def test_explicit_crop_uses_original_ids_and_scores_right_signal(
    tmp_path, monkeypatch, joint, publish
):
    data = _observe(tmp_path, monkeypatch, joint=joint)
    selection = [7, 2, 4, 0]  # nonmonotone order, both snapshots and both UE groups
    cropped = _rows(data, selection)
    out = tmp_path / "O"
    full = publish_obs(tmp_path / "full", data)
    with pytest.raises(ValueError, match="incomplete observation plan|out-of-order"):
        publish(out, cropped)
    assert not out.exists()
    cropped.recipe["selected_observation_ids"] = selection
    obs = publish(out, cropped)
    assert obs.obs_id != full.obs_id
    assert open_obs(out, data.parent) == obs
    stats = evaluate(data.parent.directory, out, tmp_path / "C", block_frames=1)
    assert stats["received_frames"] == len(selection)
    assert stats["metrics"]["measured"]["nmse"] < 1e-10
    assert stats["total"] == len(selection) * (2 if joint else 1)


@pytest.mark.parametrize("selection", [None, [1], [1, True], [1, 3], [1, 16], [1, 1]])
def test_incomplete_or_invalid_selection(tmp_path, monkeypatch, selection):
    data = _rows(_observe(tmp_path, monkeypatch), [1, 2])
    data.recipe["selected_observation_ids"] = selection
    with pytest.raises(ValueError, match="selected_observation_ids"):
        publish_obs(tmp_path / "bad", data)
    assert not (tmp_path / "bad").exists()


def test_subset_srs_ports_and_replay_trial(tmp_path):
    truth = publish_truth(tmp_path / "T", _truth(tx_ports=2))
    params = {"srs": {"ports": {"port_tx_ant_map": [[1, 1]]}}}
    clean = observe(_request(**params), truth.directory, tmp_path / "clean")
    noisy = observe(
        _request(**params, trial=22, impairments=[{"kind": "awgn", "snr_db": 20}]),
        truth.directory,
        tmp_path / "noisy",
        replay=clean.directory,
        block_frames=2,
    )
    with h5py.File(noisy.directory / "obs.h5") as h:
        assert np.all(h["index/trial_id"][:] == 22)
        assert not h["resources/measured"][0].any()
        assert h["resources/measured"][1].any()


@pytest.mark.parametrize("joint", [False, True])
def test_explicit_selection_visible_in_standalone_and_paired_reports(tmp_path, monkeypatch, joint):
    import pyarrow.parquet as pq

    from sionna_measurement_sim.postprocess.observation_qa import build_observation_qa

    data = _observe(tmp_path, monkeypatch, joint=joint)
    full = publish_obs(tmp_path / "full", data)

    def crop(path, ids):
        sample = _rows(data, ids)
        return publish_obs(
            path, replace(sample, recipe={**sample.recipe, "selected_observation_ids": ids})
        )

    selected = [7, 2, 0]
    a = crop(tmp_path / "a", selected)
    b = crop(tmp_path / "b", [1])
    scores = evaluate(
        data.parent.directory, a.directory, tmp_path / "C", details=True, block_frames=1
    )
    assert scores["coverage_mode"] == "selected"
    assert scores["selected_frames"] == len(selected)
    assert "显式裁剪" in (tmp_path / "C/index.html").read_text()
    rows = pq.read_table(tmp_path / "C/details.parquet").to_pylist()
    assert [r["observation_id"] for r in rows if r["member"] == 0] == selected

    def no_parent(*args, **kwargs):
        raise AssertionError("standalone observation QA accessed the parent")

    monkeypatch.setattr("sionna_measurement_sim.io.stage_store._validate_parent", no_parent)
    data.parent.directory.rename(tmp_path / "unavailable")
    qa = build_observation_qa(
        [a.directory, b.directory, full.directory], tmp_path / "qa", block_frames=1
    )
    assert qa["parent_verified"] is False
    assert qa["scope"] == "observation_only_declared_coverage"
    assert qa["totals"]["coverage_mode"] == "mixed"
    assert qa["totals"]["selected_frames"] == 4
    assert [i["coverage_mode"] for i in qa["inputs"]] == ["selected", "selected", "full_plan"]
    assert sorted(g["selected_frames"] for g in qa["groups"]) == [0, 1, 3]
    assert "显式裁剪" in (tmp_path / "qa/index.html").read_text()
    assert "完整计划" in (tmp_path / "qa/index.html").read_text()


@pytest.mark.parametrize("key", ["observation_id", "snapshot_id"])
def test_qa_refuses_inconsistent_selection(tmp_path, monkeypatch, key):
    from sionna_measurement_sim.postprocess.observation_qa import build_observation_qa

    data = _rows(_observe(tmp_path, monkeypatch), [1, 4])
    data.recipe["selected_observation_ids"] = [1, 4]
    a = publish_obs(tmp_path / "a", data)
    data.recipe["spec"]["trial_id"] = 42
    data.fields["index/trial_id"][:] = 42
    b = publish_obs(tmp_path / "b", data)
    with h5py.File(b.directory / "obs.h5", "r+") as h:
        h["index/" + key][0] = 0 if key == "observation_id" else 1
    manifest = b.directory / "manifest.json"
    record = json.loads(manifest.read_bytes())
    record["file"]["sha256"] = checksum(b.directory / "obs.h5")
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="selected_observation_ids|observed coverage"):
        build_observation_qa([a.directory, b.directory], tmp_path / "qa", block_frames=1)
    assert not (tmp_path / "qa").exists()


def test_iq_window_is_checked_against_its_origin(tmp_path, monkeypatch):
    truth = _truth()
    f = truth.fields
    a = f["channel/cfr"][..., :1].copy()
    f["channel/cir/coefficients"] = a
    f["channel/cir/delays_s"] = np.zeros(a.shape)
    f["channel/cir/valid"] = np.ones(a.shape, bool)
    data = _observe(
        tmp_path,
        monkeypatch,
        truth=replace(truth, products=("cfr", "cir")),
        iq={"fft_size": 64, "cp_length": 16},
    )
    data.fields["sampling/window_offset"] = -1
    with pytest.raises(ValueError, match="IQ window"):
        publish_obs(tmp_path / "O", data)
    assert not (tmp_path / "O").exists()

"""Analytic V3 publications exercise physical row alignment without RT or a GPU."""

from dataclasses import replace
from shutil import copy2, copytree

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from test_stage_alignment import _observe, _request, _rows, _truth

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.io.stage_store import checksum, publish_obs, publish_truth, write_record
from sionna_measurement_sim.training.stage_view import TrainingView, build_index


def _scene(tmp_path, name="analytic", asset="a", split="train"):
    data = _truth()
    data.fields["links/scene_id"] = np.full(8, name)
    data.recipe.update(fixture=name, inputs={"asset": asset * 64})
    truth = publish_truth(tmp_path / name, data)
    return truth, _entry(truth, name, split)


def _entry(truth, name="analytic", split="train"):
    return {
        "scene_id": name,
        "split": split,
        "truth_dir": truth.directory.name,
        "manifest_sha256": truth.manifest_sha256,
        "expected_links": 8,
    }


def _plan(tmp_path, *entries):
    path = tmp_path / "cohort.json"
    write_record(path, {"scenes": list(entries)})
    return path


def _index(plan, mode, observations=()):
    output = plan.parent / mode
    pin = build_index(plan, [o.directory for o in observations], output, mode=mode)
    assert pin == checksum(output / "manifest.json")
    assert (output / "samples.parquet").is_file()
    return output, pin


def _reference(fields, identity, freqs):
    """Resolve non-contiguous endpoint IDs by value, independently of index row positions."""
    bins = np.searchsorted(fields["axes/frequencies_hz"], freqs)
    np.testing.assert_array_equal(fields["axes/frequencies_hz"][bins], freqs)
    snapshot = identity["snapshot_id"]
    streams = []
    for link in identity["link_ids"]:
        row = np.flatnonzero(fields["links/link_id"] == link).item()
        streams.append(fields["channel/cfr"][snapshot, row][..., bins])
    return np.concatenate(streams, axis=1)


def test_truth_order_duplicates_and_split_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr("sionna_measurement_sim.training.stage_index.BLOCK", 3)
    train, a = _scene(tmp_path)
    test, b = _scene(tmp_path, "reserve", "b", "test")
    output, pin = _index(_plan(tmp_path, b, a), "truth")
    assert pq.read_metadata(output / "samples.parquet").num_rows == 32
    fields = _truth().fields
    for split, truth, scene in (("train", train, "analytic"), ("test", test, "reserve")):
        with TrainingView(output, pin, split=split) as view:
            assert len(view) == 16
            order = [1, 0, 1, 15, 8]
            ids = view.identities(order)
            assert ids[0] == ids[2] and ids[0] != ids[1]
            batch = view.read(order)
            assert batch.regions is batch.target is None and batch.cfr.shape == (5, 1, 1, 48)
            assert batch.valid.shape == (5, 1, 48) and batch.valid.dtype == np.bool_
            assert batch.valid.all()
            np.testing.assert_array_equal(batch.frequencies_hz, fields["axes/frequencies_hz"])
            for i, row in enumerate(ids):
                assert (row["scene_id"], row["split"], row["truth_id"]) == (
                    scene,
                    split,
                    truth.truth_id,
                )
                assert row["obs_id"] is row["trial_id"] is row["observation_id"] is None
                assert isinstance(row["link_ids"], list) and len(row["link_ids"]) == 1
                np.testing.assert_array_equal(
                    batch.cfr[i], _reference(fields, row, batch.frequencies_hz)
                )


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("mode", ["obs", "paired"])
def test_selected_observation_ids_and_failed_member_mask(tmp_path, monkeypatch, joint, mode):
    truth = _truth(rx_ports=2)
    # Different phases expose RX transpositions and incorrect 48-to-36 tone slicing.
    truth.fields["channel/cfr"][:, :, 1] *= 1j
    truth.fields["channel/cfr"] *= (1j ** np.arange(48)).astype(np.complex64)
    data = _observe(tmp_path, monkeypatch, joint=joint, truth=truth)
    selection = [7, 2, 4, 0]
    data = _rows(data, selection)
    data.recipe["selected_observation_ids"] = selection
    f = data.fields
    failed = (1, 0) if joint else 1
    f["status/estimation_success"][failed] = False
    f["status/failure_reason"][failed] = "no_estimate"
    f["estimates/cfr"][1, :, 0] = np.nan
    child = publish_obs(tmp_path / "O", data)
    output, pin = _index(_plan(tmp_path, _entry(data.parent)), mode, [child])
    if mode == "obs":
        data.parent.directory.rename(tmp_path / "unavailable")

    with TrainingView(output, pin, split="train") as view:
        assert len(view) == 4
        positions = [1, 0, 1, 3, 2]
        identities = view.identities(positions)
        assert identities[0] == identities[2]
        assert {r["observation_id"] for r in identities} == set(selection)
        batch = view.read(positions)
        assert batch.cfr.shape == (5, 2, 2 if joint else 1, 36)
        assert batch.valid.shape == (5, 2 if joint else 1, 36)
        assert batch.valid.dtype == np.bool_ and np.isfinite(batch.cfr).all()
        np.testing.assert_array_equal(batch.frequencies_hz, f["axes/frequencies_hz"])
        if mode == "obs":
            assert batch.target is None
        else:
            assert batch.target.shape == batch.cfr.shape
        for i, row in enumerate(identities):
            j = selection.index(row["observation_id"])
            links = f["members/link_id"][j].tolist() if joint else [int(f["index/link_id"][j])]
            assert row["truth_id"] == data.parent.truth_id and row["obs_id"] == child.obs_id
            assert row["trial_id"] == 7 and row["link_ids"] == links
            assert row["snapshot_id"] == f["index/snapshot_id"][j]
            est = f["estimates/cfr"][j]
            expected = np.isfinite(est).all(axis=0)
            np.testing.assert_array_equal(batch.valid[i], expected)
            np.testing.assert_array_equal(batch.cfr[i], np.where(expected[None], est, 0))
            if j == 1:
                assert not batch.valid[i, 0].any()
                if joint:
                    assert batch.valid[i, 1].any()
            if mode == "paired":
                # The ideal target is defined even when a UE failed or a tone was not sounded.
                reference = _reference(truth.fields, row, batch.frequencies_hz)
                np.testing.assert_array_equal(batch.target[i], reference)
                assert np.all(batch.target[i] != 0)


def test_paired_resamples_cir_at_the_observation_frequencies(tmp_path):
    # The legacy T grid is half a subcarrier away from every requested O tone.
    data = _truth(legacy=True)
    f = data.fields
    gain = f["channel/cfr"][..., :1].copy()
    tau = 3.5e-7
    f["channel/cir/coefficients"] = gain
    f["channel/cir/delays_s"] = np.full(gain.shape, tau)
    f["channel/cir/valid"] = np.ones(gain.shape, bool)
    fc = f["axes/carrier_hz"]
    f["channel/cfr"] = (gain * np.exp(-2j * np.pi * (f["axes/frequencies_hz"] - fc) * tau)).astype(
        np.complex64
    )
    parent = publish_truth(tmp_path / "T", replace(data, products=("cfr", "cir")))
    child = observe(_request(), parent.directory, tmp_path / "O")
    output, pin = _index(_plan(tmp_path, _entry(parent)), "paired", [child])
    with TrainingView(output, pin, split="train") as view:
        positions = [15, 2, 15]
        b = view.read(positions)
        assert b.frequencies_hz.shape == (36,)
        assert not np.intersect1d(b.frequencies_hz, f["axes/frequencies_hz"]).size
        for i, row in enumerate(view.identities(positions)):
            link = np.flatnonzero(f["links/link_id"] == row["link_ids"][0]).item()
            h = gain[row["snapshot_id"], link] * np.exp(-2j * np.pi * (b.frequencies_hz - fc) * tau)
            np.testing.assert_allclose(b.target[i], h, atol=1e-6, rtol=1e-6)


def test_trials_keep_separate_observation_id_namespaces(tmp_path):
    truth, entry = _scene(tmp_path)
    captures = {
        trial: observe(
            _request(
                trial=trial, interpolation="linear", impairments=[{"kind": "awgn", "snr_db": 10}]
            ),
            truth.directory,
            tmp_path / f"O{trial}",
        )
        for trial in (8, 7)
    }
    output, pin = _index(_plan(tmp_path, entry), "obs", list(captures.values()))
    with TrainingView(output, pin, split="train", max_open=1) as view:
        assert len(view) == 32
        ids = view.identities(list(range(32)))
        assert {(r["trial_id"], r["observation_id"]) for r in ids} == {
            (trial, j) for trial in captures for j in range(16)
        }
        positions = [i for i, row in enumerate(ids) if row["observation_id"] == 3]
        order = positions[::-1] + positions
        batch = view.read(order)
        for i, row in enumerate(view.identities(order)):
            obs = captures[row["trial_id"]]
            assert row["obs_id"] == obs.obs_id
            with h5py.File(obs.directory / "obs.h5", "r") as h:
                index = np.flatnonzero(h["index/observation_id"][:] == 3).item()
                expected = np.nan_to_num(h["estimates/cfr"][index])
                for region in ("measured", "interpolated", "extrapolated"):
                    np.testing.assert_array_equal(
                        batch.regions[region][i], h[f"resources/{region}"][:]
                    )
                assert batch.regions["interpolated"][i].any()
                assert batch.regions["extrapolated"][i].any()
            np.testing.assert_array_equal(batch.cfr[i], expected)
        assert not np.array_equal(batch.cfr[0], batch.cfr[1])


@pytest.mark.parametrize("case", ["bad_pin", "manifest", "parquet", "truth", "obs"])
def test_reopened_view_rejects_wrong_pin_or_mutation(tmp_path, case):
    truth, entry = _scene(tmp_path)
    child = observe(_request(), truth.directory, tmp_path / "O")
    output, pin = _index(_plan(tmp_path, entry), "paired", [child])
    if case == "bad_pin":
        pin = "0" * 64
    elif case == "manifest":
        with (output / "manifest.json").open("ab") as stream:
            stream.write(b"\n")
    elif case == "parquet":
        path = output / "samples.parquet"
        table = pq.read_table(path)
        pq.write_table(table.slice(1), path)
    else:
        source = truth if case == "truth" else child
        field = "channel/cfr" if case == "truth" else "estimates/cfr"
        with h5py.File(source.directory / f"{case}.h5", "r+") as h:
            h[field][0] = -h[field][0]
    with pytest.raises(ValueError), TrainingView(output, pin, split="train") as view:
        view.read([0])


@pytest.mark.parametrize(
    "case",
    [
        "copy_across_splits",
        "duplicate_obs",
        "missing_parent",
        "extra_obs",
        "wrong_truth_pin",
        "wrong_scene_id",
        "truth_with_obs",
        "obs_without_obs",
    ],
)
def test_invalid_cohort_never_published(tmp_path, case):
    truth, first = _scene(tmp_path)
    other, second = _scene(tmp_path, "other", "a" if case == "copy_across_splits" else "b", "test")
    entries, paths, mode = [first], [], "truth"
    if case == "copy_across_splits":
        entries.append(second)
    elif case == "wrong_truth_pin":
        first["manifest_sha256"] = "0" * 64
    elif case == "wrong_scene_id":
        first["scene_id"] = "wrong"
    elif case == "obs_without_obs":
        mode = "obs"
    else:
        capture = observe(_request(), truth.directory, tmp_path / "O")
        paths.append(capture.directory)
        if case == "duplicate_obs":
            mode = "obs"
            paths.append(copytree(capture.directory, tmp_path / "O-copy"))
        elif case == "missing_parent":
            mode = "paired"
            entries.append(second)
        elif case == "extra_obs":
            mode = "obs"
            paths.append(observe(_request(), other.directory, tmp_path / "other-O").directory)
    plan = _plan(tmp_path, *entries)
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        build_index(plan, paths, out, mode=mode)
    assert not out.exists()


def test_cir_only_truth_ignores_invalid_padding(tmp_path):
    data = _truth()
    f = data.fields
    gain = f.pop("channel/cfr")[..., :1]
    for name in ("finite", "nonzero", "mean_cfr_power_db"):
        del f["quality/" + name]
    coeff = np.concatenate((gain, np.full_like(gain, np.nan)), axis=-1)
    valid = np.isfinite(coeff)
    f["channel/cir/coefficients"] = coeff
    f["channel/cir/valid"] = valid
    f["channel/cir/delays_s"] = np.where(valid, 0.0, np.nan)
    parent = publish_truth(tmp_path / "T", replace(data, products=("cir",)))
    output, pin = _index(_plan(tmp_path, _entry(parent)), "truth")
    with TrainingView(output, pin, split="train") as view:
        ids = [8, 2, 8]
        batch = view.read(ids)
        assert batch.target is None and batch.valid.all()
        for i, row in enumerate(view.identities(ids)):
            link = np.flatnonzero(f["links/link_id"] == row["link_ids"][0]).item()
            expected = np.repeat(gain[row["snapshot_id"], link], 48, axis=-1)
            np.testing.assert_array_equal(batch.cfr[i], expected)


def test_equal_length_different_frequency_grids_rejected(tmp_path):
    _, first = _scene(tmp_path)
    data = _truth(legacy=True)
    data.fields["links/scene_id"] = np.full(8, "shifted")
    other = publish_truth(tmp_path / "shifted", data)
    output = tmp_path / "invalid"
    plan = _plan(tmp_path, first, _entry(other, "shifted"))
    with pytest.raises(ValueError, match="axes"):
        build_index(plan, [], output, mode="truth")
    assert not output.exists()


def test_closed_reader_bad_positions_and_live_source_replacement(tmp_path):
    truth, entry = _scene(tmp_path)
    output, pin = _index(_plan(tmp_path, entry), "truth")
    with TrainingView(output, pin, split="train") as view:
        for bad, kind in (
            ([], ValueError),
            ([True], ValueError),
            ([-1], IndexError),
            ([len(view)], IndexError),
        ):
            with pytest.raises(kind):
                view.read(bad)
        view.read([0])
        path = truth.directory / "truth.h5"
        replacement = copy2(path, tmp_path / "copy.h5")
        replacement.replace(path)
        with pytest.raises(ValueError, match="changed"):
            view.read([0])
    with pytest.raises(RuntimeError, match="closed"):
        view.identities([0])

"""Exercise cache validation and cleanup with generated, split-bound source files."""

import hashlib
import json
from contextlib import ExitStack, contextmanager

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sionna_measurement_sim.benchmark import training_cache as cache

PLAN = ((("a", 1), ("b", 1), ("a", 2)), (("a", 2), ("b", 0), ("a", 2)))


def _checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _split(root, train="a\nb\n", stale=False):
    directory = root / "splits" / cache._SPLIT
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, values in zip(("train", "val", "test", "all"),
                            (train, "v\n", "t\n", "a\nb\nv\nt\n"), strict=True):
        p = directory / f"{name}_scenes.txt"
        p.write_text(values)
        hashes[p.name] = _checksum(p)
    p = directory / "split_manifest.json"
    p.write_text(json.dumps({
        "dataset_manifest_sha256": "stale" if stale else _checksum(root / "manifest.json"),
        "scene_list_sha256": hashes,
        "split_id": cache._SPLIT, "split_level": "scene",
        "link_filter": {"field": "csi_power_db", "op": ">=", "value": -117.0},
    }))
    hashes[p.name] = _checksum(p)
    (directory / "checksums.sha256").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))


@pytest.fixture
def root(tmp_path):
    (tmp_path / "scenes").mkdir()
    manifest = []
    for s, base in zip("abvt", (0, 100, 200, 300), strict=True):
        ids = np.arange(40)
        with h5py.File(tmp_path / "scenes" / f"{s}.h5", "w") as h5:
            h5["scene_id"] = s
            h5["link_id"] = ids
            h5["ue_id"] = ids // 5
            h5["bs_id"] = ids % 5
            h5["target_xy"] = np.column_stack((ids + base, ids)).astype(np.float32)
            h5["valid_mask"] = ids != 4
            h5["csi_power_db"] = np.where(ids == 9, -118.0, -117.0)
            h5["frequency/frequencies_hz"] = [1.0, 2.0]
            h5["cfr"] = (base + ids[:, None, None, None] + [1j, 2j]).astype(np.complex64)
            manifest.append({"scene_id": s, "num_links": len(ids), "status": "completed",
                             "cfr_shape": list(h5["cfr"].shape)})
    (tmp_path / "manifest.json").write_text(json.dumps({"scenes": manifest}))
    _split(tmp_path)
    return tmp_path


@contextmanager
def _open(root, names="ab"):
    with ExitStack() as stack:
        yield {s: stack.enter_context(h5py.File(root / "scenes" / f"{s}.h5", "r")) for s in names}


def test_preserves_duplicates_scene_qualified_keys_and_nonadjacent_order(root):
    with _open(root) as scenes:
        sample = cache.freeze(root, scenes, PLAN)
        assert len(sample.keys) == 4
        with cache.temporary_cache(scenes, sample) as path:
            with cache.verified_cache(path, root, scenes, sample) as reader:
                assert reader.arrays["cfr"].chunks is None
                assert reader.arrays["cfr"].compression is None
                for batch in (*PLAN, (("b", 0), ("a", 1), ("b", 0))):
                    arrays, _, rows = reader.read(batch)
                    assert rows == len(set(batch))
                    for k in cache._FIELDS:
                        expected = np.stack([scenes[s][k][r] for s, r in batch])
                        np.testing.assert_array_equal(arrays[k], expected, strict=True)
                with pytest.raises(KeyError):
                    reader.read((("b", 33),))
        assert not path.exists()


@pytest.mark.parametrize("field", ["split", "scene_id", "physical_row", "link_id",
                                   "parent_row", "sample_key", "bs_id", "parent_sha256",
                                   "cfr", "target_xy", "manifest"])
def test_rejects_corruption_and_discards_temporary_files(root, field):
    with _open(root) as scenes:
        sample = cache.freeze(root, scenes, PLAN)
        with pytest.raises(ValueError, match="cache|parent|manifest"):
            with cache.temporary_cache(scenes, sample) as path:
                if field == "manifest":
                    (path / "manifest.json").write_text("{}")
                elif field in {"cfr", "target_xy", "parent_sha256"}:
                    with h5py.File(path / "data.h5", "r+") as h5:
                        if field == "parent_sha256":
                            h5.attrs[field] = "other"
                        else:
                            h5[field][1] += 1
                else:
                    p = path / "index.parquet"
                    with pq.ParquetFile(p) as file:
                        table = file.read(use_threads=False)
                    i = table.schema.get_field_index(field)
                    values = table[field].to_pylist()
                    values[0] = "wrong" if isinstance(values[0], str) else 999
                    pq.write_table(table.set_column(i, field, pa.array(values)), p)
                with cache.verified_cache(path, root, scenes, sample):
                    pytest.fail("damaged cache was accepted")
        assert not path.exists()


@pytest.mark.parametrize("field", ["cfr", "target_xy", "csi_power_db", "frequency"])
def test_revalidates_source_values_before_replay(root, field):
    with _open(root) as scenes:
        sample = cache.freeze(root, scenes, PLAN)
        with cache.temporary_cache(scenes, sample) as path:
            for h5 in scenes.values():
                h5.close()
            with h5py.File(root / "scenes/b.h5", "r+") as h5:
                if field == "frequency":
                    h5["frequency/frequencies_hz"][1] += 0.5
                else:
                    h5[field][1] += 1
            with _open(root) as changed, pytest.raises(ValueError, match="fingerprint|frequency"):
                with cache.verified_cache(path, root, changed, sample):
                    pytest.fail("stale source was accepted")


def test_rejects_wrong_scene_or_split_and_ineligible_rows(root):
    with _open(root, names="av") as scenes, pytest.raises(ValueError, match="train"):
        cache.freeze(root, scenes, ((("a", 0), ("v", 1)),))
    with _open(root) as scenes:
        with pytest.raises(ValueError, match="identity"):
            cache.freeze(root, {"a": scenes["b"], "b": scenes["a"]}, PLAN)
        for row in (-1, 4, 9, 40):
            with pytest.raises(ValueError, match="invalid"):
                cache.freeze(root, scenes, ((("a", row), ("b", 0)),))
        _split(root, train="a\nv\n")
        with pytest.raises(ValueError, match="overlapping"):
            cache.freeze(root, scenes, PLAN)
        _split(root, stale=True)
        with pytest.raises(ValueError, match="stale"):
            cache.freeze(root, scenes, PLAN)
        with pytest.raises(ValueError, match="pinned"):
            cache.freeze(root, scenes, PLAN, historical=True)
        (root / "splits" / cache._SPLIT / "train_scenes.txt").write_text("b\na\n")
        with pytest.raises(ValueError, match="checksum"):
            cache.freeze(root, scenes, PLAN)


def test_cli_checks_three_readers_and_leaves_sources_unchanged(root, monkeypatch, capsys):
    before = {p: _checksum(p) for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr("sys.argv", ["cache", "--root", str(root), "--pattern", "duplicates",
                                     "--rounds", "1"])
    cache.main()
    result = json.loads(capsys.readouterr().out)
    assert result["requests"] == result["row"]["rows_read"] == 68
    assert result["unique"] == result["cache"]["rows_read"] == 64
    assert result["cache"]["ranges"] == 4
    assert result["stale_links"] == []
    assert set(result["bytes"]) == {"data.h5", "index.parquet", "manifest.json"}
    assert before == {p: _checksum(p) for p in root.rglob("*") if p.is_file()}

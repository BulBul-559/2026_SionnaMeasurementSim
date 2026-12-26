"""Independent small RT witness plus deliberately irregular and damaged CIR archives."""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app.simulate import simulate
from sionna_measurement_sim.config.stages import TruthSpec
from sionna_measurement_sim.domain.stages import TruthData
from sionna_measurement_sim.io.compact_cir import open_compact_cir, publish_compact_cir
from sionna_measurement_sim.io.stage_contract import TRUTH_KEYS
from sionna_measurement_sim.io.stage_store import checksum, digest, publish_truth


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    source = tmp_path_factory.mktemp("cir")
    spec = TruthSpec.model_validate(yaml.safe_load(Path("config/stages/truth.yaml").read_text()))
    ref = simulate(spec, source / "T", device="cpu")
    before = checksum(ref.directory / "truth.h5")
    archive = publish_compact_cir(ref.directory, source / "A", block_links=1)
    assert checksum(ref.directory / "truth.h5") == before
    assert checksum(ref.directory / "manifest.json") == ref.manifest_sha256
    return ref.directory, archive


def _synthetic(source, dest, width=4):
    with h5py.File(source / "truth.h5", "r") as h:
        data = {key: h[key][()] for key in TRUTH_KEYS - {"meta/truth_id"}}
    recipe = json.loads((source / "manifest.json").read_text())["recipe"]
    recipe["spec"]["products"] = ["cir"]
    recipe["test_fixture"] = width
    # Link zero lacks geometry. Link one has valid paths on only one antenna pair.
    shape = (2, 2, 2, 1, width)
    active = np.zeros(shape, bool)
    a = np.full(shape, np.nan + 0j, dtype=np.complex128)
    delays = np.full(shape, np.nan, dtype=np.float64)
    if width:
        active[:, 1, 0, 0, 1::2] = True
        a[:, 1, 0, 0, 1::2] = [0j, 1e-28 + 2j]
        delays[:, 1, 0, 0, 1::2] = [1.1e-8, 2.1e-8]
    for name, array in (("valid", active), ("delays_s", delays), ("coefficients", a)):
        data["channel/cir/" + name] = array
    data["quality/path_count"] = np.array([0, width // 2])
    for key in ("geometric_exists", "los_exists", "nlos_exists"):
        data["quality/" + key] = np.array([False, bool(width)])
    data["quality/incoherent_path_power_db"] = np.array(
        [-300.0, 10 * np.log10(2) if width else -300.0]
    )
    return publish_truth(dest, TruthData(data, recipe, ("cir",))).directory


@pytest.fixture(scope="module")
def sparse(original, tmp_path_factory):
    root = tmp_path_factory.mktemp("sparse")
    truth = _synthetic(original[0], root / "S")
    return truth, publish_compact_cir(truth, root / "A")


def test_numerical_witness_and_unordered_rows(original):
    source, archive = original
    with (
        h5py.File(source / "truth.h5", "r") as truth,
        open_compact_cir(archive, truth_dir=source) as arc,
    ):
        shape = arc.shape
        n = np.prod(shape[:-1])
        requested = np.r_[n - 1, 3, 0, 3, np.arange(n)]
        rows = arc.read_rows(requested)
        actual = rows.dense()
        expected = [
            truth["channel/cir/" + k][:].reshape(n, -1)[requested]
            for k in ("coefficients", "delays_s", "valid")
        ]
        np.testing.assert_array_equal(actual[2], expected[2])
        for a, b in zip(actual[:2], expected[:2], strict=True):
            np.testing.assert_array_equal(a[actual[2]], b[expected[2]])
        freq = truth["axes/frequencies_hz"][:]
        direct = truth["channel/cfr"][:].reshape(n, -1)[requested]
        replay = rows.cfr(freq)
        delta = np.linalg.norm(replay - direct, axis=-1)
        assert np.all(delta <= 1e-5 * np.linalg.norm(direct, axis=-1))
        subset = [3, 7, 3, 0]
        np.testing.assert_allclose(rows.cfr(freq[subset]), direct[:, subset], rtol=1e-5, atol=1e-9)
        assert arc.read_rows([]).cfr(freq).shape == (0, len(freq))


def test_sparse_empty_duplicate_and_original_positions(sparse):
    truth, archive = sparse
    with open_compact_cir(archive, truth_dir=truth) as arc:
        rows = arc.read_rows([3, 2, 0, 2, 6, 7])
    assert rows.offsets.tolist() == [0, 0, 2, 2, 4, 6, 6]
    assert rows.path_index.tolist() == [1, 3] * 3
    assert rows.coefficients.dtype == np.complex128 and rows.delays_s.dtype == np.float64
    assert rows.coefficients.tolist() == [0j, 1e-28 + 2j] * 3
    assert rows.reason.tolist()[:3] == [
        "no_valid_path_for_antenna_pair",
        "active",
        "no_geometric_path",
    ]
    a, tau, mask = rows.dense()
    assert a.shape == tau.shape == mask.shape == (6, 4)
    np.testing.assert_array_equal(mask[3], [False, True, False, True])
    assert (a[~mask] == 0).all() and (tau[~mask] == 0).all()
    expected = np.asarray([0j, 1e-28 + 2j, 0j, 1e-28 + 2j, 1e-28 + 2j, 0j], np.complex64)
    np.testing.assert_array_equal(rows.cfr([rows.carrier_hz])[:, 0], expected)


def test_no_paths_entire_truth(original, tmp_path):
    source = _synthetic(original[0], tmp_path / "empty", 0)
    target = publish_compact_cir(source, tmp_path / "compact")
    with open_compact_cir(target, truth_dir=source) as archive:
        rows = archive.read_rows([1, 0, 1])
    assert rows.dense()[0].shape == (3, 0)
    assert not rows.cfr([rows.carrier_hz]).any()
    assert (rows.reason == "no_geometric_path").all()


def _damage(archive, tmp_path, mutate, reseal=True):
    target = tmp_path / "bad"
    shutil.copytree(archive, target)
    manifest = target / "manifest.json"
    record = json.loads(manifest.read_bytes())
    path = target / record["file"]["name"]
    with h5py.File(path, "r+") as f:
        mutate(f)
    if reseal:
        record["file"]["sha256"] = checksum(path)
        del record["archive_id"]
        record["archive_id"] = digest(record)
        manifest.write_text(json.dumps(record))
    return target


@pytest.mark.parametrize(
    "key,index,value,match",
    [
        ("offsets", 0, 1, "offsets"),
        ("offsets", -1, 1, "offsets"),
        ("offsets", 3, 4, "nonmonotonic"),
        ("reason", 0, 0, "reason"),
        ("reason", 3, 1, "reason"),
        ("path_index", 0, 3, "duplicate"),
        ("path_index", 0, 4, "outside source"),
        ("delays_s", 0, -1, "path value"),
        ("coefficients", 0, np.nan, "path value"),
    ],
)
def test_resealed_structure_rejected(sparse, tmp_path, key, index, value, match):
    def mutate(f):
        f["cir/" + key][index] = value

    bad = _damage(sparse[1], tmp_path, mutate)
    with pytest.raises(ValueError, match=match), open_compact_cir(bad):
        pytest.fail("bad archive accepted")


@pytest.mark.parametrize("reseal", [True, False])
def test_corrupt_coefficients_and_wrong_parent(sparse, original, tmp_path, reseal):
    source, archive = sparse

    def mutate(f):
        f["cir/coefficients"][1] += 1.0

    bad = _damage(archive, tmp_path, mutate, reseal)
    reason = "active paths" if reseal else "manifest"
    with pytest.raises(ValueError, match=reason), open_compact_cir(bad, truth_dir=source):
        pytest.fail("corruption missed")
    with (
        pytest.raises(ValueError, match="wrong compact parent"),
        open_compact_cir(archive, truth_dir=original[0]),
    ):
        pytest.fail("wrong parent accepted")


def test_no_overwrite_or_recursive_publication_and_bad_inputs(sparse):
    source, archive = sparse
    with pytest.raises(FileExistsError):
        publish_compact_cir(source, archive)
    with pytest.raises(ValueError, match="outside truth"):
        publish_compact_cir(source, source / "bad")
    with open_compact_cir(archive) as arc:
        for bad in [[-1], [8], [1.2], [[0]], [True], [True, 1]]:
            with pytest.raises(ValueError, match="row IDs"):
                arc.read_rows(bad)
        with pytest.raises(ValueError, match="out-of-band"):
            arc.read_rows([0]).cfr([arc.carrier_hz + arc.bandwidth_hz])


def test_cfr_only_or_unknown_reference_never_published(original, tmp_path):
    with h5py.File(original[0] / "truth.h5", "r") as h:
        fields = {key: h[key][()] for key in TRUTH_KEYS - {"meta/truth_id"}}
        for key in (
            "channel/cfr",
            "quality/finite",
            "quality/nonzero",
            "quality/mean_cfr_power_db",
        ):
            fields[key] = h[key][()]
    recipe = json.loads((original[0] / "manifest.json").read_text())["recipe"]
    recipe["spec"]["products"] = ["cfr"]
    for i, reason in enumerate(("published CIR required", "unsupported phase")):
        if i:
            del recipe["coefficient_reference"]
        source = publish_truth(tmp_path / str(i), TruthData(fields, recipe, ("cfr",)))
        out = tmp_path / "cache"
        with pytest.raises(ValueError, match=reason):
            publish_compact_cir(source.directory, out)
        assert not out.exists()

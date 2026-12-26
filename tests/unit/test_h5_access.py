"""Only a transient lock on opening a read-only file may trigger a retry."""

import errno
import os
from types import SimpleNamespace

import h5py
import pytest

from sionna_measurement_sim.io import h5_access
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.schema_validator import SchemaValidationError, validate_hdf5_contract
from sionna_measurement_sim.postprocess.source_integrity import check_reusable_output


@pytest.fixture
def sleeps(monkeypatch):
    delays = []
    monkeypatch.setattr(h5_access, "time", SimpleNamespace(sleep=delays.append))
    return delays


def test_transient_contention_reopens_only_until_success(tmp_path, monkeypatch, sleeps):
    path = tmp_path / "input.h5"
    with h5py.File(path, "x") as h5:
        h5.attrs["source_sha256"] = "expected"
    attempts = []
    locking = os.environ.get("HDF5_USE_FILE_LOCKING")

    def try_open(target, mode):
        assert mode == "r" and target == path
        assert os.environ.get("HDF5_USE_FILE_LOCKING") == locking
        attempts.append(target)
        if len(attempts) < 3:
            raise BlockingIOError(errno.EWOULDBLOCK, "busy")
        return h5py.File(target, mode)

    monkeypatch.setattr(h5_access, "h5py", SimpleNamespace(File=try_open))
    check_reusable_output(path, "expected")
    assert sleeps == [0.05, 0.1]
    assert len(attempts) == 3
    with pytest.raises(SchemaValidationError):
        validate_hdf5_contract(path)
    assert len(attempts) == 4
    assert sleeps == [0.05, 0.1]


def test_persistent_writer_lock_propagates_last_failure(monkeypatch, sleeps):
    errors = []

    def locked(path, mode):
        errors.append(BlockingIOError(errno.EAGAIN, "writer still attached"))
        raise errors[-1]

    monkeypatch.setattr(h5_access, "h5py", SimpleNamespace(File=locked))
    with pytest.raises(BlockingIOError) as exc:
        validate_hdf5_contract("example.h5")
    assert len(errors) == 6 and exc.value is errors[-1]
    assert sleeps == [0.05, 0.10, 0.20, 0.40, 0.80]
    assert sum(sleeps) == pytest.approx(1.55)


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EIO, errno.ENOENT, errno.EBUSY])
def test_permanent_open_failure_is_not_retried(monkeypatch, sleeps, code):
    def fail(path, mode):
        raise OSError(code, "blocking text cannot determine retryability")

    monkeypatch.setattr(h5_access, "h5py", SimpleNamespace(File=fail))
    with pytest.raises(OSError) as exc:
        open_h5_read("ignored.h5")
    assert exc.value.errno == code
    assert not sleeps


def test_corruption_and_read_errors_are_final(tmp_path, sleeps):
    path = tmp_path / "bad.h5"
    path.write_bytes(b"Resource temporarily unavailable (errno = 11)")
    with pytest.raises(OSError):
        open_h5_read(path)
    path = tmp_path / "good.h5"
    with h5py.File(path, "x") as h5:
        h5["data"] = [1]
    with pytest.raises(BlockingIOError), open_h5_read(path) as reader:
        assert reader.mode == "r"
        raise BlockingIOError(errno.EAGAIN, "dataset read")
    assert not reader.id.valid
    assert not sleeps

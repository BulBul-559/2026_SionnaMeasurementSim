"""Bounded read-only HDF5 open under short-lived writer lock contention."""

from __future__ import annotations

import errno
import time
from os import PathLike

import h5py

_LOCK_DELAYS_S = (0.05, 0.10, 0.20, 0.40, 0.80)


def open_h5_read(path: str | PathLike[str]) -> h5py.File:
    """Use as 'with open_h5_read(path) as h5'. The caller owns the handle.

    Retry only the read-only open, never reads, validation, close or writes.
    Keep HDF5's locking policy and propagate the last error unchanged.
    """
    for delay in _LOCK_DELAYS_S:
        try:
            return h5py.File(path, "r")
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            time.sleep(delay)
    return h5py.File(path, "r")

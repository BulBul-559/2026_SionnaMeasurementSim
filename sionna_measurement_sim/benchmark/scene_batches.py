"""Bounded, ordered raw scene reads with private HDF5 handles in spawned workers.

A returned batch owns its buffers. Advancing or closing the loader cannot mutate
a batch held by a consumer. Only that consumer can commit a recovery cursor.
Workers require Linux AF_UNIX/SOCK_SEQPACKET. Only trusted parent and spawned
worker processes share these local sockets. Raw CFR never goes over the socket.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import pickle
import resource
import socket
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scene_reader import SceneReader
from .training_io import Batch

# Native storage is shared only between processes on the same machine.
_LAYOUT = np.dtype(
    [
        ("cfr", "c8", (16, 2, 768)),
        ("link_id", "i8"),
        ("ue_id", "i8"),
        ("bs_id", "i8"),
        ("target_xy", "f4", (2,)),
        ("csi_power_db", "f4"),
        ("bs", "f4", (3,)),
    ]
)


# Keep the command queue short independently of the raw tensor memory budget.
_MAX_PREFETCH = 8
_MAX_PACKET = 64 * 1024


def _send_packet(channel, message):
    # SOCK_SEQPACKET preserves message boundaries. A timeout cannot leave a
    # partially received frame that would block the next read indefinitely.
    packet = pickle.dumps(message, protocol=5)
    if len(packet) > _MAX_PACKET:
        raise ValueError("scene control packet exceeds 64 KiB")
    if channel.send(packet) != len(packet):
        raise RuntimeError("incomplete scene control packet")


def _recv_packet(channel):
    packet = channel.recv(_MAX_PACKET + 1)
    if not packet:
        raise EOFError("scene control socket closed")
    if len(packet) > _MAX_PACKET:
        raise ValueError("oversized scene control packet")
    return pickle.loads(packet)


def _usage():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    values = {"cpu_s": usage.ru_utime + usage.ru_stime, "peak_rss_kib": usage.ru_maxrss}
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            name, field = line.split(":")
            if name in {"read_bytes", "rchar"}:
                values[name] = int(field)
    except OSError:
        pass
    return values


def _snapshot(reader, baseline):
    now = _usage()
    return {
        **reader.stats(),
        "pid": os.getpid(),
        "peak_rss_kib": now["peak_rss_kib"],
        **{
            k: now[k] - baseline[k]
            for k in ("cpu_s", "read_bytes", "rchar")
            if k in baseline and k in now
        },
    }


def _copy_in(slot, arrays):
    if set(arrays) != set(_LAYOUT.names):
        raise ValueError("unexpected scene fields")
    for name, values in arrays.items():
        dest = slot[name]
        if dest.dtype != values.dtype or dest.shape != values.shape:
            raise ValueError(f"unexpected scene field type or shape: {name}")
        dest[:] = values


def _run(pipe, storage, options, reader_cls):
    try:
        slots = [np.frombuffer(s, dtype=_LAYOUT) for s in storage]
        baseline = _usage()
        with reader_cls(**options) as source:
            _send_packet(pipe, ("ready", os.getpid()))
            while True:
                seq, position, keys = _recv_packet(pipe)
                start = time.perf_counter()
                value = source.get(keys)
                io_s = time.perf_counter() - start
                _copy_in(slots[position][: len(keys)], value)
                del value
                _send_packet(pipe, ("data", seq, position, io_s, _snapshot(source, baseline)))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except BaseException:
        with suppress(OSError):
            _send_packet(pipe, ("failed", traceback.format_exc()[-3000:]))
    finally:
        pipe.close()


@dataclass(frozen=True)
class Fetched:
    index: int
    keys: Batch
    arrays: dict[str, np.ndarray]
    worker: int
    service_s: float


class SceneBatches:
    """Fixed memory budget for in-flight raw batches. Reuse workers across epochs."""

    def __init__(
        self,
        root: Path,
        inventory: list[dict],
        *,
        batch_size: int,
        mode: str = "merged",
        workers: int = 0,
        max_open: int = 8,
        prefetch: int = 1,
        timeout_s: float = 60,
        max_buffer_bytes: int = 256 * 1024**2,
        reader_cls=SceneReader,
    ):
        for name, value, minimum in (
            ("batch_size", batch_size, 1),
            ("workers", workers, 0),
            ("prefetch", prefetch, 1),
            ("max_open", max_open, 1),
            ("max_buffer_bytes", max_buffer_bytes, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if workers and prefetch > _MAX_PREFETCH:
            raise ValueError(f"prefetch must be <= {_MAX_PREFETCH} per scene worker")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout must be positive and finite")
        if mode not in {"row", "merged"}:
            raise ValueError("invalid reader mode")
        self.buffer_bytes = workers * prefetch * batch_size * _LAYOUT.itemsize
        if self.buffer_bytes > max_buffer_bytes:
            raise ValueError("raw prefetch memory budget exceeded")
        self._options = dict(root=Path(root), inventory=inventory, max_open=max_open, mode=mode)
        self._reader_cls = reader_cls
        self.batch_size = batch_size
        self.workers = workers
        self.prefetch = prefetch
        self.timeout_s = timeout_s
        self._workers = []
        self._local = None
        self._state = "new"
        self._owner = None
        self._stats = {}
        self._pending = 0
        self._requests = {}
        self.high_water = 0

    def _check_owner(self):
        if self._owner is not None and self._owner != os.getpid():
            raise RuntimeError("scene pool belongs to another process")

    def __getstate__(self):
        if self._owner is not None:
            raise RuntimeError("cannot transfer a started scene pool to another process")
        return vars(self).copy()

    def _receive(self, index):
        proc, pipe, _ = self._workers[index]
        pipe.settimeout(self.timeout_s)
        try:
            message = _recv_packet(pipe)
        except TimeoutError as exc:
            raise TimeoutError(f"scene worker {index} receive timeout") from exc
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"scene worker {index} exited ({proc.exitcode})") from exc
        if message[0] == "failed":
            raise RuntimeError(f"scene worker {index} failed:\n{message[1]}")
        return message

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError("a scene pool may be started only once")
        self._owner = os.getpid()
        self._state = "starting"
        try:
            if not self.workers:
                self._start = _usage()
                self._local = self._reader_cls(**self._options)
            else:
                if not hasattr(socket, "SOCK_SEQPACKET"):
                    raise RuntimeError("scene workers require Linux AF_UNIX/SOCK_SEQPACKET")
                ctx = mp.get_context("spawn")
                for _ in range(self.workers):
                    buffers = [
                        ctx.RawArray("B", self.batch_size * _LAYOUT.itemsize)
                        for _ in range(self.prefetch)
                    ]
                    receive, send = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                    worker = ctx.Process(
                        target=_run,
                        args=(send, buffers, self._options, self._reader_cls),
                        daemon=True,
                    )
                    try:
                        worker.start()
                    except BaseException:
                        receive.close()
                        raise
                    finally:
                        send.close()
                    self._workers.append((worker, receive, buffers))
                for i, (worker, _, _) in enumerate(self._workers):
                    if self._receive(i) != ("ready", worker.pid):
                        raise RuntimeError("scene worker failed startup handshake")
            self._state = "ready"
            return self
        except BaseException:
            self.close()
            raise

    def _send(self, i, keys):
        slot = (i // self.workers) % self.prefetch
        index = i % self.workers
        pipe = self._workers[index][1]
        pipe.settimeout(self.timeout_s)
        try:
            _send_packet(pipe, (i, slot, keys))
        except TimeoutError as exc:
            raise TimeoutError(f"scene worker {index} send timeout") from exc
        self._requests[i] = keys
        self._pending += 1
        self.high_water = max(self.high_water, self._pending)

    def read(self, batches, *, start=0):
        """Yield in submitted order. Abandoning a pass closes the pool with its queue."""
        self._check_owner()
        if self._state != "ready":
            raise RuntimeError("scene pool is not ready")
        if type(start) is not int or not 0 <= start <= len(batches):
            raise ValueError("invalid completed batch count")
        if any(not 0 < len(b) <= self.batch_size for b in batches[start:]):
            raise ValueError("batch exceeds configured size or is empty")
        self._state = "reading"
        try:
            if not self.workers:
                for i in range(start, len(batches)):
                    keys = tuple(map(tuple, batches[i]))
                    before = time.perf_counter()
                    values = self._local.get(keys)
                    elapsed = time.perf_counter() - before
                    self._stats[0] = _snapshot(self._local, self._start)
                    yield Fetched(i, keys, values, 0, elapsed)
                    self._resume()
            else:
                depth = self.workers * self.prefetch

                def batch(i):
                    return tuple(map(tuple, batches[i]))

                for i in range(start, min(start + depth, len(batches))):
                    self._send(i, batch(i))
                for i in range(start, len(batches)):
                    worker = i % self.workers
                    slot = (i // self.workers) % self.prefetch
                    msg = self._receive(worker)
                    if msg[:3] != ("data", i, slot):
                        raise ValueError("out of order worker response")
                    self._pending -= 1
                    keys = self._requests.pop(i)
                    if keys != batch(i):
                        raise ValueError("batch changed during prefetch")
                    view = np.frombuffer(
                        self._workers[worker][2][slot], dtype=_LAYOUT, count=len(keys)
                    )
                    values = {field: view[field].copy() for field in _LAYOUT.names}
                    self._stats[worker] = msg[4]
                    if i + depth < len(batches):
                        self._send(i + depth, batch(i + depth))
                    yield Fetched(i, keys, values, worker, msg[3])
                    self._resume()
            if self._pending:
                raise RuntimeError("pending work after completed pass")
            self._state = "ready"
        finally:
            if self._state == "reading":
                self.close()

    def _resume(self):
        # The caller may have closed or forked the pool while suspended at yield.
        self._check_owner()
        if self._state != "reading":
            raise RuntimeError("scene pool closed during iteration")

    def stats(self):
        self._check_owner()
        return {
            "processes": [dict(self._stats[k]) for k in sorted(self._stats)],
            "peak_inflight": self.high_water,
            "buffer_bytes": self.buffer_bytes,
        }

    def close(self):
        self._check_owner()
        if self._state == "closed":
            return
        self._state = "closing"
        if self._local is not None:
            self._local.close()
        self._requests.clear()
        self._pending = 0
        # EOF is the shutdown signal. Never queue a sentinel behind a stalled send.
        for _, pipe, _ in self._workers:
            with suppress(OSError):
                pipe.shutdown(socket.SHUT_RDWR)
            pipe.close()
        # All workers share the same deadline for each phase. Even SIGKILL can
        # be delayed by uninterruptible I/O. Keep survivors for a later close().
        for action, wait in ((None, min(self.timeout_s, 2.0)), ("terminate", 1.0), ("kill", 1.0)):
            if not self._workers:
                break
            if action:
                for worker, _, _ in self._workers:
                    if worker.is_alive():
                        with suppress(ProcessLookupError):
                            getattr(worker, action)()
            deadline = time.monotonic() + wait
            survivors = []
            for item in self._workers:
                worker = item[0]
                worker.join(max(0, deadline - time.monotonic()))
                if worker.is_alive():
                    survivors.append(item)
                else:
                    worker.close()
            self._workers = survivors
        if self._workers:
            raise TimeoutError(f"scene workers not reaped: {[w.pid for w, _, _ in self._workers]}")
        self._state = "closed"

    def __exit__(self, *exc):
        self.close()

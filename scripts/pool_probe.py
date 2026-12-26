"""Linux-only instrumentation for check_truth_pool. No CUDA imports or process control."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

_QUERY_TIMEOUT = 4
_POLL_SECONDS = 0.5
_DRAIN_ATTEMPTS = 3


def scheduler_pair() -> tuple[int, ...]:
    """Check the original lease before any inventory query or parent-mask intersection."""
    from sionna_measurement_sim.runtime.devices import _lease

    lease = _lease(os.environ)
    if (
        not lease
        or len(lease) != 2
        or "BASELINE_ASSIGNED_GPU_INDICES" not in os.environ
        or os.getenv("BASELINE_ASSIGNED_GPU_COUNT") != "2"
    ):
        raise RuntimeError("requires exactly two assigned Scheduler GPUs")
    return lease


def _start_ticks(pid: int) -> int | None:
    """The comm field in /proc/PID/stat may contain embedded ')' and spaces."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return int(fields[19])  # field 22, with fields 1 and 2 already removed


def _gpu_rows(pids: set[int]) -> list[tuple[int, str, str]]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=_QUERY_TIMEOUT,
        text=True,
    )
    rows = []
    for line in output.splitlines():
        if line.strip():
            uuid, token, memory = (value.strip() for value in line.split(","))
            pid = int(token)
            if pid in pids:
                rows.append((pid, uuid, memory))
    return rows


class _Sampler:
    """Accumulate only this worker's samples. The last query runs after the solve."""

    def __init__(self, pid: int, uuid: str):
        self.pid = pid
        self.uuid = uuid
        self.peak_mib = self.samples = self.misses = 0
        self.error: Exception | None = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, name="pool-gpu-sample", daemon=True)

    def _sample(self, *, final: bool) -> None:
        rows = _gpu_rows({self.pid})
        if not rows and not final:
            # CUDA may not have allocated a visible context before the RT call.
            self.misses += 1
            return
        if len(rows) != 1 or rows[0][:2] != (self.pid, self.uuid):
            raise RuntimeError("missing, ambiguous or incorrect worker PID/UUID")
        value = rows[0][2]
        if not value.isdecimal() or int(value) <= 0:
            raise RuntimeError("unavailable per-process GPU memory")
        self.peak_mib = max(self.peak_mib, int(value))
        self.samples += 1

    def _poll(self) -> None:
        try:
            while not self.stop.is_set():
                self._sample(final=False)
                self.stop.wait(_POLL_SECONDS)
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop.set()
        self.thread.join(timeout=_QUERY_TIMEOUT + 1)
        if self.thread.is_alive():
            raise RuntimeError("GPU probe did not stop in time")
        if exc_type is None:
            if self.error is not None:
                raise RuntimeError("GPU probe failed") from self.error
            self._sample(final=True)


def measured_solve(solve, pair, *args):
    """Run in a bound worker, wrapping the unchanged production solve."""
    import resource

    pid = os.getpid()
    ticks = _start_ticks(pid)
    if ticks is None:
        raise RuntimeError("Linux PID identity unavailable")
    monitor = _Sampler(pid, pair[1]) if pair is not None else None
    start = time.monotonic_ns()
    if monitor is not None:
        with monitor:
            ref, report = solve(*args)
    else:
        ref, report = solve(*args)
    if report["pid"] != pid or os.getenv("CUDA_VISIBLE_DEVICES") != report["cuda_visible_devices"]:
        raise RuntimeError("worker identity changed")
    evidence = {
        "start_ticks": ticks,
        "solve_window_ns": [start, time.monotonic_ns()],
        "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if monitor is not None:
        evidence.update(
            sampled_pid=monitor.pid,
            sampled_uuid=monitor.uuid,
            process_memory_sample_peak_mib=monitor.peak_mib,
            positive_samples=monitor.samples,
            missing_samples=monitor.misses,
        )
    return ref, dict(report, probe=evidence)


def verify_round(reports: list[dict], devices: tuple, expected: int) -> dict:
    """Validate in submission order, after the coordinator has closed its pool."""
    pids = {r["pid"] for r in reports}
    if len(reports) != expected or len(pids) != expected or os.getpid() in pids:
        raise RuntimeError("expected distinct child PIDs")
    for slot, report in enumerate(reports):
        evidence = report["probe"]
        if evidence["rss_peak_kib"] <= 0 or evidence["start_ticks"] <= 0:
            raise RuntimeError("invalid worker RSS or identity")
        if _start_ticks(report["pid"]) == evidence["start_ticks"]:
            raise RuntimeError("worker still present after pool shutdown")
        if devices:
            index, uuid = devices[slot]
            if (
                report["physical_gpu_id"] != index
                or report["gpu_uuid"] != uuid
                or report["cuda_visible_devices"] != uuid
                or report["logical_gpu_id"] != 0
                or report["torch_device"] != "cuda:0"
                or not report["rt_backend"].startswith("cuda_")
                or evidence["sampled_pid"] != report["pid"]
                or evidence["sampled_uuid"] != uuid
                or evidence["positive_samples"] < 1
                or evidence["process_memory_sample_peak_mib"] <= 0
            ):
                raise RuntimeError("worker binding or GPU telemetry mismatch")
        elif (
            report["cuda_visible_devices"]
            or report["physical_gpu_id"] is not None
            or report["gpu_uuid"] is not None
            or report["logical_gpu_id"] is not None
            or report["torch_device"] != "cpu"
            or not report["rt_backend"].startswith("llvm_")
        ):
            raise RuntimeError("unexpected CPU binding")

    checks = 0
    if devices:
        for checks in range(1, _DRAIN_ATTEMPTS + 1):
            if not _gpu_rows(pids):
                break
            if checks < _DRAIN_ATTEMPTS:
                time.sleep(_POLL_SECONDS)
        else:
            raise RuntimeError("worker PID still listed in CUDA process table")
    return {"exited_pids": sorted(pids), "cuda_exit_checks": checks}

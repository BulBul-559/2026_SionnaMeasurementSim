"""One lazily spawned executor per authorized physical GPU."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .devices import DevicePlan

_T = TypeVar("_T")
_report: dict[str, object] | None = None


def _bind(
    index: int | None, uuid: str, deterministic: bool, coordinator: bool, parent_pid: int
) -> None:
    """Executed once, before accepting any task or initializing CUDA."""
    global _report
    # Linux workers may themselves own isolated OOM attempts. If an outer
    # process is cancelled, do not leave its grandchildren consuming a GPU.
    if sys.platform == "linux" and mp.parent_process() is not None:
        import ctypes

        parent_death_signal = 1  # PR_SET_PDEATHSIG, linux/prctl.h
        if ctypes.CDLL(None).prctl(parent_death_signal, signal.SIGTERM, 0, 0, 0):
            raise RuntimeError("Could not set parent death signal")
        if os.getppid() != parent_pid:
            raise RuntimeError("Device worker lost its parent before initialization")
    torch = sys.modules.get("torch")
    if "sionna.rt" in sys.modules or (torch is not None and torch.cuda.is_initialized()):
        raise RuntimeError("Accelerator initialized before device binding")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if deterministic:
        torch.use_deterministic_algorithms(True)
    if index is not None and not coordinator:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA device")
        torch.cuda.set_device(0)
        actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        if actual.lower() != uuid.removeprefix("GPU-").lower():
            raise RuntimeError(f"CUDA device UUID mismatch: expected {uuid}, got {actual}")
    elif index is None and torch.cuda.is_available():
        raise RuntimeError("CUDA visible in CPU worker")
    _report = {
        "pid": os.getpid(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_id": index,
        "gpu_uuid": uuid or None,
        "logical_gpu_id": 0 if uuid else None,
        "torch_device": "cuda:0" if uuid else "cpu",
        "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def current_device_report() -> dict[str, object]:
    if _report is not None:
        return dict(_report)
    import torch

    return {
        "pid": os.getpid(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_id": None,
        "gpu_uuid": None,
        "logical_gpu_id": None,
        "torch_device": "cpu",
        "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def require_worker_device(device: str, index: int | None = None) -> str:
    """Never rebind an already running worker, including nested fallback attempts."""
    if device == "cpu":
        if os.getenv("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
            raise RuntimeError("CPU worker must hide CUDA devices")
        return device
    if (
        _report is None
        or index is None
        or _report["physical_gpu_id"] != index
        or _report["gpu_uuid"] != os.getenv("CUDA_VISIBLE_DEVICES")
    ):
        raise RuntimeError(f"Worker is not bound to authorized physical GPU {index}")
    return "cuda:0"


def _abort(pool: ProcessPoolExecutor) -> None:
    """Python 3.11–3.13 lack terminate_workers. Cancel queued work and reap running PIDs."""
    terminate_workers = getattr(pool, "terminate_workers", None)
    if terminate_workers is not None:
        terminate_workers()
        return
    workers = list((getattr(pool, "_processes", None) or {}).values())
    for process in workers:
        if process.is_alive():
            process.terminate()
    for process in workers:
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
    pool.shutdown(wait=True, cancel_futures=True)


class DevicePool:
    """Dispatch by physical identity. No task may change another task's CUDA mask."""

    def __init__(
        self,
        plan: DevicePlan,
        *,
        recycle: bool = False,
        cpu_workers: int = 1,
        coordinator: bool = False,
    ):
        self.plan = plan
        self.coordinator = coordinator
        self.recycle = recycle
        self.cpu_workers = cpu_workers
        self.pools: dict[int | None, ProcessPoolExecutor] = {}
        self.closed = False

    def __enter__(self) -> DevicePool:
        return self

    def submit_on(
        self, index: int | None, fn: Callable[..., _T], *args: object
    ) -> Future[_T]:
        if self.closed:
            raise RuntimeError("Device pool is closed")
        allowed = dict(self.plan.devices)
        if (index is None and allowed) or (index is not None and index not in allowed):
            raise RuntimeError(f"GPU {index} is outside the device plan")
        if index not in self.pools:
            self.pools[index] = ProcessPoolExecutor(
                max_workers=1 if index is not None else self.cpu_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_bind,
                initargs=(
                    index,
                    allowed[index] if index is not None else "",
                    self.plan.torch_deterministic,
                    self.coordinator,
                    os.getpid(),
                ),
                max_tasks_per_child=1 if self.recycle else None,
            )
        return self.pools[index].submit(fn, *args)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.closed = True
        for pool in self.pools.values():
            if exc_type is not None:
                _abort(pool)
            else:
                pool.shutdown()

"""Resolve scheduler leases without importing an accelerator library in the parent."""

from __future__ import annotations

import logging
import math
import os
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from .workers import DevicePool, current_device_report, require_worker_device

__all__ = [
    "DevicePlan",
    "DevicePool",
    "GPUAdmission",
    "current_device_report",
    "query_gpu_free_memory_ratios",
    "require_worker_device",
    "resolve_device_plan",
    "run_on_device",
]

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")
_GPU_PREFIXES = ("BASELINE_ASSIGNED_GPU_", "BASELINE_SCHEDULER_GPU_")


@dataclass(frozen=True)
class DevicePlan:
    """GPU indices refer to nvidia-smi. Only UUIDs go into child CUDA masks."""

    devices: tuple[tuple[int, str], ...] = ()
    excluded: tuple[int, ...] = ()
    managed: bool = False
    torch_deterministic: bool = False

    @property
    def gpu_ids(self) -> tuple[int, ...]:
        return tuple(index for index, _ in self.devices)

    @property
    def local_cpu(self) -> bool:
        return (
            not self.devices
            and not self.torch_deterministic
            and os.getenv("CUDA_VISIBLE_DEVICES") in ("", "-1")
        )

    def summary(self) -> dict[str, object]:
        return {
            "candidate_gpu_ids": list(self.gpu_ids),
            "excluded_gpu_ids": list(self.excluded),
            "managed": self.managed,
            "gpu_uuids": {str(i): uuid for i, uuid in self.devices},
        }


def _query(fields: str) -> list[list[str]]:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Unable to query {fields} via nvidia-smi") from exc
    return [
        [part.strip() for part in line.split(",")]
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def _inventory() -> dict[int, str]:
    rows = _query("index,uuid")
    devices = {int(index): uuid for index, uuid in rows}
    if (
        not devices
        or len(devices) != len(rows)
        or len(set(devices.values())) != len(rows)
        or any(not value.startswith("GPU-") for value in devices.values())
    ):
        raise RuntimeError("Invalid or ambiguous physical GPU inventory")
    return devices


def _indices(values: Iterable[object], name: str) -> tuple[int, ...]:
    tokens = [str(v).strip() for v in values]
    if not tokens or not all(v.isdecimal() for v in tokens):
        raise ValueError(f"Invalid {name}: expected non-negative physical GPU indices")
    ids = tuple(map(int, tokens))
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate GPU index in {name}")
    return ids


def _lease(env: Mapping[str, str]) -> tuple[int, ...] | None:
    lists = [
        _indices(env[key].split(","), key)
        for key in (prefix + "INDICES" for prefix in _GPU_PREFIXES)
        if key in env
    ]
    first = [
        _indices([env[key]], key)[0]
        for key in (prefix + "INDEX" for prefix in _GPU_PREFIXES)
        if key in env
    ]
    ids = lists[0] if lists else ((first[0],) if first else None)
    if not ids:
        return None
    if any(other != ids for other in lists) or any(i != ids[0] for i in first):
        raise ValueError("Conflicting scheduler GPU lease fields")
    for prefix in _GPU_PREFIXES:
        key = prefix + "COUNT"
        if key in env and int(env[key]) != len(ids):
            raise ValueError(f"{key} disagrees with the GPU lease count")
    return ids


def _visible_ids(mask: str, inventory: Mapping[int, str]) -> tuple[int, ...]:
    ids = []
    for token in (value.strip() for value in mask.split(",")):
        if token.startswith("GPU-") and len(token) > 4:
            matches = [i for i, uuid in inventory.items() if uuid.startswith(token)]
            if len(matches) != 1:
                raise ValueError(f"Unresolved or ambiguous GPU UUID {token!r}")
            ids.append(matches[0])
        else:
            ids.append(_indices([token], "CUDA_VISIBLE_DEVICES")[0])
    return _indices(ids, "CUDA_VISIBLE_DEVICES")


def resolve_device_plan(
    device: str,
    *,
    gpu_ids: Iterable[int] = (),
    require_gpu: bool = False,
    torch_deterministic: bool = False,
    min_gpus: int = 1,
) -> DevicePlan:
    """Intersect physical requests, lease and parent visibility, preserving lease order."""
    env = os.environ
    managed = any(
        key.startswith(_GPU_PREFIXES)
        or key in {"BASELINE_TASK_ROOT", "BASELINE_SERVER_ID", "BASELINE_CUDA_DEVICE"}
        for key in env
    )
    if device == "cpu":
        if require_gpu:
            raise ValueError("runtime.require_gpu=true conflicts with device=cpu")
        return DevicePlan(managed=managed, torch_deterministic=torch_deterministic)
    kind, sep, logical = device.partition(":")
    if kind != "cuda" or (sep and not logical.isdecimal()):
        raise ValueError(f"Unsupported runtime device {device!r}")
    lease = _lease(env)
    if managed and not lease:
        raise RuntimeError("Managed CUDA run requires a scheduler GPU lease")
    mask = env.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in ("", "-1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES hides all GPUs")
    configured = tuple(gpu_ids)
    requested = _indices(configured, "gpu_ids") if configured else ()
    inventory = _inventory()
    visible = _visible_ids(mask, inventory) if mask is not None else tuple(inventory)
    missing = (set(lease or ()) | set(visible)) - inventory.keys()
    if not lease and mask is None:
        missing.update(set(requested) - inventory.keys())
    if missing:
        raise RuntimeError(f"Missing physical GPU indices: {sorted(missing)}")
    if sep:
        if int(logical) >= len(visible):
            raise ValueError(f"Logical device {device!r} is outside the parent mask")
        visible = (visible[int(logical)],)
    order = lease or requested or visible
    allowed = tuple(
        i for i in order if i in visible and (not requested or i in requested)
    )
    if len(allowed) < max(1, min_gpus):
        raise RuntimeError(
            f"Insufficient authorized GPUs: need {min_gpus}, allowed={allowed}, "
            f"lease={lease}, visible={visible}, gpu_ids={requested}"
        )
    return DevicePlan(
        tuple((i, inventory[i]) for i in allowed),
        tuple(i for i in requested if i not in allowed),
        managed,
        torch_deterministic,
    )


def run_on_device(plan: DevicePlan, fn: Callable[..., _T], *args: object) -> _T:
    """Execute a single job in an isolated worker unless CUDA is already hidden."""
    if plan.local_cpu:
        return fn(*args)
    with DevicePool(plan) as pool:
        index = plan.gpu_ids[0] if plan.devices else None
        return pool.submit_on(index, fn, *args).result()


def query_gpu_free_memory_ratios(gpu_ids: list[int]) -> dict[int, float]:
    ratios = {}
    for index, free, total in _query("index,memory.free,memory.total"):
        if int(index) in gpu_ids and float(total) > 0:
            ratios[int(index)] = float(free) / float(total)
    return ratios


class GPUAdmission:
    """One finite deadline per uninterrupted wait for sufficient free memory."""

    def __init__(self, candidates: list[int], scheduler: object):
        self.ids = candidates
        self.threshold = float(getattr(scheduler, "free_memory_threshold", 0.6))
        self.interval = float(getattr(scheduler, "scan_interval_s", 1.0))
        self.timeout = float(getattr(scheduler, "wait_timeout_s", 300.0))
        if not all(math.isfinite(x) and x > 0 for x in (self.interval, self.timeout)):
            raise ValueError("GPU scan interval and wait timeout must be positive and finite")
        self.deadline: float | None = None
        self.next_log = 0.0

    def poll_interval(self) -> float:
        if self.deadline is None:
            return self.interval
        return min(self.interval, max(0.0, self.deadline - time.monotonic()))

    def select(self, ratios: dict[int, float], busy: set[int]) -> int | None:
        missing = set(self.ids) - ratios.keys()
        if missing:
            raise RuntimeError(f"No memory data for GPU indices {sorted(missing)}")
        now = time.monotonic()
        if self.deadline is not None and now >= self.deadline:
            raise TimeoutError(
                f"GPU wait exceeded {self.timeout:g}s: allowed={self.ids}, "
                f"free={ratios}, threshold={self.threshold}, busy={sorted(busy)}"
            )
        free = [i for i in self.ids if i not in busy and ratios[i] >= self.threshold]
        if free:
            self.deadline = None
            return max(free, key=ratios.__getitem__)
        if self.deadline is None:
            self.deadline = now + self.timeout
        if now >= self.next_log:
            _LOG.warning(
                "Waiting for GPU memory: allowed=%s free=%s threshold=%s remaining=%.1fs",
                self.ids, ratios, self.threshold, self.deadline - now,
            )
            self.next_log = now + 30
        return None

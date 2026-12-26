"""Small single-process Linux I/O windows, without initializing a data reader.

read_bytes is process storage I/O, rchar includes cached and instrumentation reads.
Device counters include other users and device_busy_ms also includes writes.
Memory availability, dirty pages and I/O pressure are host-wide.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

_PROC = Path("/proc")
_BLOCK = Path("/sys/dev/block")
_COUNTERS = (
    "elapsed_s",
    "cpu_s",
    "read_bytes",
    "rchar",
    "device_read_bytes",
    "device_busy_ms",
    "psi_some_us",
)
_GAUGES = ("pss_kib", "mem_available_kib", "dirty_kib")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return ""


def _fields(path: Path, unit: str = "") -> dict[str, int]:
    values = {}
    for line in _read(path).splitlines():
        key, _, text = line.partition(":")
        parts = text.split()
        if parts and parts[0].isdecimal() and parts[1:] == unit.split():
            values[key] = int(parts[0])
    return values


def _pressure() -> int | None:
    for line in _read(_PROC / "pressure/io").splitlines():
        fields = line.split()
        if fields[:1] == ["some"]:
            for part in fields[1:]:
                key, _, value = part.partition("=")
                if key == "total" and value.isdecimal():
                    return int(value)
    return None


def _device(root: Path) -> tuple[str | None, int | None, int | None]:
    try:
        dev = root.stat().st_dev
        name = f"{os.major(dev)}:{os.minor(dev)}"
    except (OSError, AttributeError):
        return None, None, None
    fields = _read(_BLOCK / name / "stat").split()
    # Linux diskstats reports 512-byte sectors, even for devices with 4 KiB blocks.
    if len(fields) < 10:  # Older four-field partition stats use a different layout.
        return name, None, None
    sectors = int(fields[2]) if fields[2].isdecimal() else None
    busy = int(fields[9]) if fields[9].isdecimal() else None
    return name, None if sectors is None else sectors * 512, busy


def snapshot(root: Path) -> dict:
    """Read only the root's metadata and small kernel counters. No mount guessing."""
    device, read_bytes, busy_ms = _device(root)
    memory = _fields(_PROC / "meminfo", "kB")
    pss = _fields(_PROC / "self/smaps_rollup", "kB")
    pressure = _pressure()
    io = _fields(_PROC / "self/io")
    return {
        "pid": os.getpid(),
        "device": device,
        "elapsed_s": time.monotonic(),
        "cpu_s": time.process_time(),
        "read_bytes": io.get("read_bytes"),
        "rchar": io.get("rchar"),
        "device_read_bytes": read_bytes,
        "device_busy_ms": busy_ms,
        "psi_some_us": pressure,
        "pss_kib": pss.get("Pss"),
        "mem_available_kib": memory.get("MemAvailable"),
        "dirty_kib": memory.get("Dirty"),
    }


def delta(before: dict, after: dict) -> dict:
    """Do not convert missing or regressing counters into measurements of zero."""
    result = {}
    for name in ("pid", "device"):
        start, end = before.get(name), after.get(name)
        if start is not None and end is not None and start != end:
            raise ValueError(f"{name} changed within one read window")
        result[name] = start if start == end else None
    regressions = []
    for name in _COUNTERS:
        start, end = before.get(name), after.get(name)
        value = None
        if start is not None and end is not None:
            if end < start:
                regressions.append(name)
            else:
                value = end - start
        result[name] = value
    result["counter_regressions"] = regressions
    for name in _GAUGES:
        result[name + "_start"] = before.get(name)
        result[name + "_end"] = after.get(name)
    return result

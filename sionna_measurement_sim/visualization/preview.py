"""Bounded legacy HDF5 views with explicit coverage and numeric diagnostics."""

from __future__ import annotations

from math import ceil, prod

import h5py
import numpy as np

MAX_ELEMENTS = 65_536
_WINDOWS = 16


def _blocks(ds: h5py.Dataset, *, full: bool):
    """Contiguous C-order windows, including both ends even for a huge final axis."""
    if not ds.size:
        return
    if not ds.ndim:
        yield 0, np.asarray(ds[()]).reshape(-1)
        return
    limit = MAX_ELEMENTS if full or ds.size <= MAX_ELEMENTS else MAX_ELEMENTS // _WINDOWS
    axis = ds.ndim - 1
    tail = 1
    while axis and tail * ds.shape[axis] <= limit:
        tail *= ds.shape[axis]
        axis -= 1
    width = ds.shape[axis]
    step = max(1, limit // tail)
    pieces = ceil(width / step)
    count = prod(ds.shape[:axis]) * pieces
    order = (
        range(count) if full else np.linspace(0, count - 1, min(count, _WINDOWS), dtype=np.int64)
    )
    for i in order:
        prefix, chunk = divmod(int(i), pieces)
        start = chunk * step
        selection = np.unravel_index(prefix, ds.shape[:axis]) + (slice(start, start + step),)
        yield (prefix * width + start) * tail, np.asarray(ds[selection]).ravel()


def _plane(ds: h5py.Dataset):
    """First squeezed plane. Strides cap the displayed logical payload."""
    axes = [i for i, n in enumerate(ds.shape) if n > 1][-2:]
    steps = [1] * ds.ndim
    while prod(ceil(ds.shape[i] / steps[i]) for i in axes) > MAX_ELEMENTS:
        largest = max(axes, key=lambda i: ds.shape[i] / steps[i])
        steps[largest] *= 2
    key = tuple(slice(None, None, steps[i]) if i in axes else 0 for i in range(ds.ndim))
    values = np.asarray(ds[key]) if ds.size else np.empty((0, 0), ds.dtype)
    return np.atleast_2d(values), [steps[i] if i in axes else 0 for i in range(ds.ndim)]


def _display(values):
    if np.iscomplexobj(values):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.abs(values.astype(np.complex128))
    return values.astype(np.float64)


def _stats(ds, blocks):
    seen = finite = zeros = nan = inf = phase_count = 0
    phase_sum = 0j
    low = high = None
    for values in blocks:
        valid = np.isfinite(values)
        seen += values.size
        finite += int(valid.sum())
        nan += int(np.isnan(values).sum())
        inf += int(np.isinf(values).sum())
        good = values[valid]
        zeros += int(np.count_nonzero(good == 0))
        if np.iscomplexobj(values):
            angle = np.angle(good[good != 0].astype(np.complex128))
            phase_count += angle.size
            phase_sum += np.exp(1j * angle).sum()
        x = _display(good)
        x = x[np.isfinite(x)]
        if x.size:
            lower, upper = float(x.min()), float(x.max())
            low = lower if low is None else min(low, lower)
            high = upper if high is None else max(high, upper)
    result = {
        "shape": list(ds.shape),
        "dtype": ds.dtype.str,
        "total": ds.size,
        "checked": seen,
        "scope": "full_scan" if seen == ds.size else "sample",
        "finite": finite,
        "nonfinite": seen - finite,
        "zero": zeros,
        "nan": nan,
        "inf": inf,
        "finite_fraction": finite / seen if seen else None,
        "zero_fraction": zeros / seen if seen else None,
        "display_min": low,
        "display_max": high,
    }
    if ds.dtype.kind == "c":
        concentration = float(abs(phase_sum) / phase_count) if phase_count else None
        result.update(
            phase_count=phase_count,
            phase_resultant=concentration,
            phase_mean_rad=float(np.angle(phase_sum))
            if concentration is not None and concentration > 1e-12
            else None,
        )
    return result


def _histogram(axis, parts, stats):
    lo, hi = stats["display_min"], stats["display_max"]
    if lo is None:
        axis.text(0.5, 0.5, "No finite values", ha="center", transform=axis.transAxes)
        return
    if lo == hi:
        pad = max(0.5, abs(lo) * 0.01)
        lo, hi = lo - pad, hi + pad
    edges = np.unique(np.linspace(lo, hi, 51))
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    for block in parts:
        x = _display(block)
        counts += np.histogram(x[np.isfinite(x)], bins=edges)[0]
    stats["histogram"] = {"counts": counts.tolist(), "edges": edges.tolist()}
    axis.stairs(counts, edges, fill=True)
    axis.set_ylabel("Finite elements")


def draw_preview(ds: h5py.Dataset, axis, kind: str, *, full: bool = False, phase_axis=None) -> dict:
    """Full summaries stream exact statistics. Dataset views have a bounded read budget."""
    if kind == "auto":
        rank = sum(n > 1 for n in ds.shape)
        kind = "hist" if rank > 2 else "heatmap" if rank == 2 else "line"
    if full and kind == "line":
        raise ValueError("use a histogram or heatmap for a full summary")
    if kind == "heatmap":
        sample, strides = _plane(ds)
        view = {"method": "first_plane", "axis_steps": strides, "shown": sample.size}
    elif not full:
        windows = list(_blocks(ds, full=False))
        sample = np.concatenate([x for _, x in windows]) if windows else np.empty(0, ds.dtype)
        view = {
            "method": "flat_windows",
            "start_count": [[i, x.size] for i, x in windows],
            "shown": sample.size,
        }
    else:
        view = {"method": "all_elements", "shown": ds.size}

    def parts():
        if full:
            for _, chunk in _blocks(ds, full=True):
                yield chunk
        else:
            yield sample

    stats = _stats(ds, parts())
    stats.update(view=view, plot_type=kind)
    if kind == "hist":
        _histogram(axis, parts(), stats)
    elif not sample.size:
        axis.text(0.5, 0.5, "Empty dataset", ha="center", transform=axis.transAxes)
    elif kind == "heatmap":
        values = np.ma.masked_invalid(_display(sample))
        image = axis.imshow(values, aspect="auto", origin="lower", interpolation="none")
        image.set_cmap(image.cmap.with_extremes(bad="crimson"))
        axis.figure.colorbar(image, ax=axis)
        axis.set_xlabel("Sampled plane · red marks non-finite values")
    else:
        for offset, values in windows:
            x = _display(values)
            x[~np.isfinite(x)] = np.nan
            axis.plot(
                offset + np.arange(len(x)), x, color="tab:blue", marker="." if len(x) == 1 else None
            )
        axis.set_xlabel("Original flat index")
    if phase_axis is not None:
        v = sample[np.isfinite(sample) & (sample != 0)]
        if v.size:
            phase_axis.hist(np.angle(v), bins=36, range=(-np.pi, np.pi))
        else:
            phase_axis.text(
                0.5, 0.5, "No finite nonzero samples", ha="center", transform=phase_axis.transAxes
            )
        phase_axis.set_title(f"Phase [rad] · {v.size} finite nonzero")
        phase_axis.set_xlabel(
            "Circular mean [rad]  "
            + (
                f"{stats['phase_mean_rad']:.4g}"
                if stats["phase_mean_rad"] is not None
                else "undefined"
            )
        )
    label = "Magnitude" if ds.dtype.kind == "c" else "Values"
    axis.set_title(
        f"{ds.name} · {label}\n{stats['scope']} {stats['checked']}/{ds.size}"
        f" · shown {view['shown']}\nFinite {stats['finite']} · zero {stats['zero']}"
        f" · non-finite {stats['nonfinite']} (NaN {stats['nan']}, Inf {stats['inf']})",
        fontsize=9,
    )
    return stats

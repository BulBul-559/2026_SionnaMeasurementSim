"""Paired comparison on a single native V3 truth cohort. No validation updates."""

from __future__ import annotations

import hashlib
import statistics
import time

import numpy as np
import torch

from .vision_step import _FIELDS, _hash
from .vision_training import _loss, _size

MODES = ("projected", "native")
SEED = 4115
WIDTH = 8


def batches(count, seed=None):
    if count < 1:
        raise ValueError("empty split")
    order = (
        list(range(count))
        if seed is None
        else np.random.default_rng(seed).permutation(count).tolist()
    )
    return [order[i : i + WIDTH] for i in range(0, count, WIDTH)]


def compare_inputs(readers, pin):
    h = hashlib.sha256(pin.encode())
    summary = {}
    for split in ("train", "val"):
        left, right = (readers[split][key] for key in MODES)
        n = len(left)
        if len(right) != n:
            raise ValueError("different input counts")
        h.update(f"{split}/{n}".encode())
        # Check a full permutation and an out-of-order duplicate spanning both ends.
        for indices in [*batches(n, SEED), [n - 1, 0, n - 1]]:
            a, b = left.get(indices), right.get(indices)
            if (
                set(a) != set(_FIELDS)
                or set(b) != set(a)
                or _size(a) != len(indices)
                or _size(b) != len(indices)
            ):
                raise ValueError("wrong input fields")
            h.update(str(indices).encode())
            for name in sorted(a):
                x, y = a[name], b[name]
                if not torch.isfinite(x).all() or x.dtype != y.dtype or not torch.equal(x, y):
                    raise ValueError(f"training input differs in {split}/{name} at {indices}")
            h.update(_hash(a).encode())
        summary[split] = n
    return {"inputs_sha256": h.hexdigest(), "counts": summary, "fields": sorted(_FIELDS)}


@torch.inference_mode()
def _evaluate(engine, reader, expected):
    engine._model.eval()
    losses = []
    for ids in batches(len(reader)):
        batch = reader.get(ids)
        if _size(batch) != len(ids):
            raise ValueError("incomplete validation batch")
        tensors = {k: batch[k].to(engine.device) for k in _FIELDS}
        losses.append(_loss(engine._trainer, engine._model, tensors))
    values = torch.stack(losses).cpu()
    if (
        not torch.isfinite(values).all()
        or _hash({k: v.cpu() for k, v in engine._model.state_dict().items()}) != expected
    ):
        raise ValueError("invalid validation result or model changed during evaluation")
    return values.tolist()


def _run(engine, readers, mode, order):
    engine.reset(seed=SEED)
    engine.synchronize()
    gpu = engine.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    load = []
    begin = time.perf_counter()
    for ids in order:
        start = time.perf_counter()
        batch = readers["train"][mode].get(ids)
        load.append(1000 * (time.perf_counter() - start))
        engine.step(batch)
    engine.synchronize()
    wall = time.perf_counter() - begin
    allocated = torch.cuda.max_memory_allocated() if gpu else None
    reserved = torch.cuda.max_memory_reserved() if gpu else None
    stats = engine.finish()
    if stats["steps"] != len(order) or stats["samples"] != sum(map(len, order)):
        raise ValueError("unexpected training coverage")
    validation = _evaluate(engine, readers["val"][mode], stats["final_sha256"])
    return dict(
        **stats,
        mode=mode,
        elapsed_s=wall,
        load_ms=load,
        load_total_ms=sum(load),
        examples_s=stats["samples"] / wall,
        steps_s=len(order) / wall,
        peak_allocated_bytes=allocated,
        peak_reserved_bytes=reserved,
        val_losses=validation,
    )


def paired(engine, readers):
    gpu = engine.device.type == "cuda"
    count = len(readers["train"][MODES[0]])
    rounds = []
    if gpu:
        for mode in MODES:
            engine.reset(seed=SEED)
            for ids in batches(count)[:2]:
                engine.step(readers["train"][mode].get(ids))
            engine.finish()
    for i in range(4 if gpu else 1):
        modes = MODES[::-1] if i % 2 else MODES
        order = batches(count, SEED + i)
        if not gpu:
            order = order[:2]
        runs = [_run(engine, readers, mode, order) for mode in modes]
        for key in (
            "initial_sha256",
            "losses",
            "final_sha256",
            "val_losses",
            "samples",
            "trainer_sha256",
            "vrl_source_sha256",
        ):
            if runs[0][key] != runs[1][key]:
                raise ValueError("paired runs differ: " + key)
        rounds.append(dict(round=i, batches=order, runs=runs, exact=True))
        print(
            f"round {i}: {len(order)} training batches per reader, validation matched", flush=True
        )
    median = {
        mode: {
            k: statistics.median(r[k] for rd in rounds for r in rd["runs"] if r["mode"] == mode)
            for k in (
                "examples_s",
                "steps_s",
                "elapsed_s",
                "load_total_ms",
                "h2d_total_ms",
                "train_total_ms",
            )
        }
        for mode in MODES
    }
    return dict(
        rounds=rounds,
        median=median,
        seed=SEED,
        batch=WIDTH,
        validation_batches=batches(len(readers["val"][MODES[0]])),
        warmup_steps_per_mode=min(2, len(batches(count))) if gpu else 0,
    )

"""A short paired training benchmark for one exclusive BaselineScheduler GPU.

Run --check-inputs with no GPU for the same read-only, pre-training comparison.
The parent uses SionnaSim's verification environment. The isolated child uses
VisionRadioLoc's local trainer dependencies. No network or model files needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
MODES = ("row", "merged", "cache")
WIDTH = 8
COUNT = 128
SEED = 4115


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sources():
    base = PROJECT / "sionna_measurement_sim"
    return {
        str(p.relative_to(PROJECT)): _hash(p)
        for p in [
            Path(__file__).resolve(),
            base / "io/envmimo_reference.py",
            base / "benchmark/training_io.py",
            *sorted((base / "benchmark").glob("vision*.py")),
        ]
    }


def _lease():
    from sionna_measurement_sim.runtime.devices import resolve_device_plan

    plan = resolve_device_plan("cuda", require_gpu=True, torch_deterministic=True)
    if (
        not plan.managed
        or len(plan.devices) != 1
        or os.environ.get("BASELINE_ASSIGNED_GPU_COUNT") != "1"
        or os.environ.get("BASELINE_ASSIGNED_GPU_INDICES") != str(plan.gpu_ids[0])
    ):
        raise RuntimeError("one Scheduler GPU assignment required")
    return plan.devices[0]


def _witness(uuid):
    lines = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).splitlines()
    mine = [row.split(",") for row in lines if row.split(",")[1].strip() == str(os.getpid())]
    if not mine or {row[0].strip() for row in mine} != {uuid}:
        raise RuntimeError("CUDA allocation does not match leased GPU")
    return {"pid": os.getpid(), "uuid": uuid, "sample_memory_mib": int(mine[0][2])}


def _batches(order):
    return [order[i : i + WIDTH] for i in range(0, len(order), WIDTH)]


def _orders():
    import numpy as np

    for i in range(3):
        order = np.random.default_rng(SEED + i).permutation(COUNT).tolist()
        yield i, MODES[i:] + MODES[:i], _batches(order)


def _compare_inputs(data):
    import torch

    h = hashlib.sha256()
    for indices in _batches(list(range(COUNT))):
        expected = data.get("row", indices)
        if len(expected) != 7:
            raise ValueError("unexpected trainer input fields")
        for key, value in sorted(expected.items()):
            if value.device.type != "cpu" or not torch.isfinite(value).all():
                raise ValueError(f"bad CPU training input: {key}")
            h.update(str((key, value.shape, value.dtype)).encode())
            h.update(value.contiguous().numpy().tobytes())
        for mode in MODES[1:]:
            actual = data.get(mode, indices)
            if actual.keys() != expected.keys() or any(
                actual[k].dtype != v.dtype or not torch.equal(actual[k], v)
                for k, v in expected.items()
            ):
                raise ValueError(f"input mismatch for {mode}, batch {indices}")
    return h.hexdigest()


def _time_run(engine, data, mode, batches):
    import torch

    engine.reset(seed=SEED)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    start = time.perf_counter()
    for indices in batches:
        before = time.perf_counter()
        batch = data.get(mode, indices)
        durations.append((time.perf_counter() - before) * 1000)
        engine.step(batch)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    stats = engine.finish()
    if stats["samples"] != COUNT or stats["steps"] != len(batches):
        raise ValueError("incomplete training schedule")
    return {
        **stats,
        "mode": mode,
        "load_ms": durations,
        "load_total_ms": sum(durations),
        "elapsed_s": wall,
        "examples_s": COUNT / wall,
        "steps_s": len(batches) / wall,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def _train(data, vrl, uuid, work):
    import torch

    from sionna_measurement_sim.benchmark.vision_training import Engine

    engine = Engine(vrl, "cuda:0")
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise RuntimeError("must see exactly one GPU")
    # Warm up each mode outside timing. Each measured run starts from the same state.
    for mode in MODES:
        engine.reset(seed=SEED)
        for ids in _batches(list(range(2 * WIDTH))):
            engine.step(data.get(mode, ids))
        engine.finish()
    report = {"gpu": torch.cuda.get_device_name(0), "binding": _witness(uuid), "rounds": []}
    for i, modes, batches in _orders():
        runs = [_time_run(engine, data, m, batches) for m in modes]
        ok = all(
            r["initial_sha256"] == runs[0]["initial_sha256"]
            and r["final_sha256"] == runs[0]["final_sha256"]
            and r["losses"] == runs[0]["losses"]
            for r in runs
        )
        result = {"round": i, "batches": batches, "runs": runs, "exact": ok}
        (work / f"round-{i}.json").write_text(json.dumps(result, allow_nan=False))
        if not ok:
            raise ValueError("training update diverged, not publishing throughput claim")
        report["rounds"].append(result)
        print(f"paired round {i} passed", flush=True)
    report["median"] = _median(report["rounds"])
    report["end_binding"] = _witness(uuid)
    return report


def _median(rounds):
    measures = [
        "examples_s",
        "steps_s",
        "elapsed_s",
        "load_total_ms",
        "train_total_ms",
        "h2d_total_ms",
    ]
    return {
        mode: {
            k: statistics.median(run[k] for r in rounds for run in r["runs"] if run["mode"] == mode)
            for k in measures
        }
        for mode in MODES
    }


def _worker(path):
    # No CUDA library is imported before validating the scheduler mask.
    args = json.loads(path.read_bytes())
    work = path.parent
    root, vrl = Path(args["root"]), Path(args["vrl"])
    gpu = args["gpu"]
    if gpu is not None:
        if list(_lease()) != gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu[1]:
            raise RuntimeError("lease changed")
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("input validation requires CPU only")

    def offline(event, _):
        if event == "socket.connect":
            raise RuntimeError("network access is disabled for this training benchmark")

    sys.addaudithook(offline)
    import torch

    from sionna_measurement_sim.benchmark import visionradioloc as pilot
    from sionna_measurement_sim.benchmark.vision_loaders import loaders

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "physical_gpu": gpu,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "batch": WIDTH,
        "count": COUNT,
        "seed": SEED,
        "warmup_steps_per_mode": 2 if gpu else 0,
    }
    with loaders(root, vrl, args["selected"], work) as data:
        if len(data) != COUNT or data.plan_sha256 != pilot._PLAN:
            raise ValueError("not the frozen 128-link pilot")
        reader = pilot._source(vrl)
        start = time.perf_counter()
        report["cache"] = data.build_cache()
        report["build_s"] = time.perf_counter() - start
        if report["cache"]["source_payload_sha256"] != pilot._PAYLOAD:
            raise ValueError("pilot raw data changed")
        report["inputs_sha256"] = _compare_inputs(data)
        report["reader"] = reader
        print("all three input paths matched", flush=True)
        if gpu:
            report.update(_train(data, vrl, gpu[1], work))
        loaded = pilot._source(vrl)
        if any(loaded["loaded_files"].get(p) != h for p, h in reader["loaded_files"].items()):
            raise ValueError("consumer source changed")
        report["consumer"] = loaded
    (work / "result.json").write_text(json.dumps(report, allow_nan=False))


def _execute(args):
    from sionna_measurement_sim.benchmark import visionradioloc as pilot
    from sionna_measurement_sim.io.envmimo_reference import check_scene, verify_reference

    root, vrl, factory, version = (
        p.resolve(strict=True) for p in (args.root, args.vrl, args.factory, args.reference)
    )
    out = pilot._outside(args.output, [root, vrl, factory, version, PROJECT])
    gpu = None if args.check_inputs else _lease()
    _, rows = verify_reference(version, root, factory, args.pin)
    selected = pilot._select(root, rows)
    for row in selected.values():
        check_scene(root, row)
    assets = pilot._assets(root, selected)[1]
    sources = _sources()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".train-", dir=out.parent) as tmp:
        work = Path(tmp)
        path = work / "config.json"
        path.write_text(
            json.dumps({"root": str(root), "vrl": str(vrl), "selected": selected, "gpu": gpu})
        )
        env = dict(os.environ)
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES=gpu[1] if gpu else "",
            PYTHONDONTWRITEBYTECODE="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            TMPDIR=tmp,
            XDG_CACHE_HOME=tmp,
            TORCH_HOME=tmp,
            MPLCONFIGDIR=tmp,
            HF_HUB_OFFLINE="1",
            CUDA_CACHE_PATH=tmp,
        )
        subprocess.run(
            [
                str(vrl / ".venv/bin/python"),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                str(path),
            ],
            cwd=tmp,
            env=env,
            check=True,
            timeout=240,
        )
        result = json.loads((work / "result.json").read_bytes())
        if args.expected_inputs and result["inputs_sha256"] != args.expected_inputs:
            raise ValueError("input hash differs from CPU validation")
        if gpu and gpu != _lease():
            raise RuntimeError("lease changed during task")
        if _sources() != sources or assets != pilot._assets(root, selected)[1]:
            raise ValueError("source or asset drift during benchmark")
        for row in selected.values():
            check_scene(root, row)
        verify_reference(version, root, factory, args.pin)
        result.update(
            {
                "contract": "vrl_short_training_v1",
                "reference_sha256": args.pin,
                "project_files": sources,
                "assets": assets,
                "check_inputs": args.check_inputs,
                "measurement": "Single loader in process. Warm page cache. No DDP or prefetch. "
                "Wall time includes CPU input, H2D, forward, backward, SGD and final "
                "CUDA barrier. Setup, state reset and hashing excluded.",
            }
        )
        ready = work / "verified.json"
        ready.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        os.link(ready, out)
        print(out, result["inputs_sha256"], result["build_s"], result.get("median"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "factory", "vrl", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--expected-inputs")
    args = parser.parse_args()
    if not args.check_inputs and not args.expected_inputs:
        parser.error("provide --expected-inputs from the CPU-only validation")
    _execute(args)


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]))
    else:
        main()

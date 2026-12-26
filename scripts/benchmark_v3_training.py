"""Compare a projected VRL reader and native V3 TrainingView on identical Front3D truth."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

from benchmark_vision_training import _hash, _lease, _sources, _witness  # noqa: E402


def _arrow(factory):
    """Expose just an installed PyArrow package, without changing either environment."""
    import importlib.machinery
    import importlib.util

    try:
        import pyarrow
    except ModuleNotFoundError as exc:
        if exc.name != "pyarrow":
            raise
        site = (
            factory
            / ".venv/lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        spec = importlib.machinery.PathFinder.find_spec("pyarrow", [str(site)])
        if (
            spec is None
            or not spec.origin
            or not spec.loader
            or not Path(spec.origin).resolve().is_relative_to(site.resolve())
        ):
            raise RuntimeError(
                "Need PyArrow in training environment or a matching EnvMIMO Factory venv"
            ) from exc
        pyarrow = importlib.util.module_from_spec(spec)
        sys.modules["pyarrow"] = pyarrow
        spec.loader.exec_module(pyarrow)
    return {"version": pyarrow.__version__, "module": str(Path(pyarrow.__file__).resolve())}


def _files():
    files = _sources()
    package = PROJECT / "sionna_measurement_sim"
    for path in (
        Path(__file__).resolve(),
        *sorted((package / "training").glob("*.py")),
        *sorted((package / "io").glob("stage*.py")),
        package / "io/channel_source.py",
        package / "domain/channel_ops.py",
        package / "runtime/devices.py",
    ):
        files[str(path.relative_to(PROJECT))] = _hash(path)
    return files


def _worker(path):
    work = path.parent
    args = json.loads(path.read_bytes())
    gpu = args["gpu"]
    if gpu:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu[1] or list(_lease()) != gpu:
            raise RuntimeError("changed GPU assignment")
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU preflight must hide GPUs")

    def offline(event, _):
        if event == "socket.connect":
            raise RuntimeError("offline benchmark")

    sys.addaudithook(offline)
    arrow = _arrow(Path(args["factory"]))
    import torch

    from sionna_measurement_sim.benchmark import visionradioloc as pilot
    from sionna_measurement_sim.benchmark.vision_native_reader import NativeReader
    from sionna_measurement_sim.benchmark.vision_pair import compare_inputs, paired
    from sionna_measurement_sim.benchmark.vision_projection import ProjectedReader, make_projection
    from sionna_measurement_sim.benchmark.vision_training import Engine

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root, vrl, folder = map(Path, (args["root"], args["vrl"], args["cohort"]))
    cohort = json.loads((folder / "cohort.json").read_bytes())
    scenes = cohort["scenes"]
    projected = work / "projected"
    report = dict(
        torch=torch.__version__,
        python=sys.version.split()[0],
        arrow=arrow,
        physical_gpu=gpu,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        index_sha256=cohort["index_sha256"],
        cohort_sha256=args["cohort_pin"],
        plan_sha256=cohort["plan_sha256"],
        reference_sha256=cohort["reference_sha256"],
        scene_counts={s["scene_id"]: s["counts"] for s in scenes},
    )
    start = perf_counter()
    make_projection(projected, root, scenes)
    report["projection_s"] = perf_counter() - start
    report["projection_bytes"] = sum(p.stat().st_size for p in projected.rglob("*") if p.is_file())
    with ExitStack() as stack:
        readers = {}
        for split in ("train", "val"):
            readers[split] = dict(
                projected=stack.enter_context(ProjectedReader(projected, vrl, scenes, split)),
                native=stack.enter_context(NativeReader(folder, cohort, root, vrl, split)),
            )
        before = pilot._source(vrl)
        report.update(compare_inputs(readers, args["cohort_pin"]))
        if gpu and report["inputs_sha256"] != args["expected_inputs"]:
            raise ValueError("CPU preflight and worker inputs differ")
        print("verified all training and validation inputs", report["counts"], flush=True)
        engine = Engine(vrl, "cuda:0" if gpu else "cpu")
        if gpu:
            torch.cuda.init()
            torch.empty(1, device=engine.device)
            report.update(gpu=torch.cuda.get_device_name(0), binding=_witness(gpu[1]))
        report.update(paired(engine, readers))
        if gpu:
            report["end_binding"] = _witness(gpu[1])
        after = pilot._source(vrl)
        if any(after["loaded_files"].get(k) != v for k, v in before["loaded_files"].items()):
            raise ValueError("reader source changed")
        report["consumer"] = after
    report["worker_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (work / "result.json").write_text(json.dumps(report, allow_nan=False))


def _validate(args):
    from sionna_measurement_sim.benchmark.vision_cohort import TRAIN, VAL, require
    from sionna_measurement_sim.benchmark.vision_native import SCHEMA, _pinned
    from sionna_measurement_sim.io.envmimo_reference import check_scene, verify_reference

    cohort = _pinned(args.cohort / "cohort.json", args.cohort_pin)
    _pinned(args.cohort / "index/manifest.json", cohort["index_sha256"])
    require(
        cohort["schema"] == SCHEMA
        and cohort["reference_sha256"] == args.pin
        and cohort["source_root"] == str(args.root),
        "incorrect cohort source",
    )
    _, rows = verify_reference(args.reference, args.root, args.factory, args.pin)
    by_name = {r["scene_id"]: r for r in rows}
    for scene, name in zip(cohort["scenes"], TRAIN + VAL, strict=True):
        row = by_name[name]
        check_scene(args.root, row)
        require(
            scene["scene_id"] == name
            and scene["split"] == row["split"] == ("train" if name in TRAIN else "val")
            and len(scene["links"]) == scene["counts"]["both"] > 0
            and scene["global_start"] == row["global_start"]
            and all(
                k["global_link_id"] == row["global_start"] + k["local_link_index"]
                for k in scene["links"]
            ),
            "incorrect scene, split or historical ID",
        )
        for asset, pin in scene["assets"].items():
            require(_hash(args.root / "assets" / name / asset) == pin, "changed floorplan asset")


def _execute(args):
    from sionna_measurement_sim.benchmark.visionradioloc import _outside

    inputs = {}
    for key in ("root", "factory", "reference", "vrl", "cohort"):
        value = getattr(args, key).resolve(strict=True)
        setattr(args, key, value)
        inputs[key] = str(value)
    out = _outside(args.output, [PROJECT, *map(Path, inputs.values())])
    gpu = None if args.check_inputs else _lease()
    files = _files()
    _validate(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v3-comparison-", dir=out.parent) as tmp:
        work = Path(tmp)
        config = work / "config.json"
        config.write_text(
            json.dumps(
                dict(
                    **inputs,
                    gpu=gpu,
                    cohort_pin=args.cohort_pin,
                    expected_inputs=args.expected_inputs,
                )
            )
        )
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu[1] if gpu else "",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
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
                str(args.vrl / ".venv/bin/python"),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                str(config),
            ],
            cwd=tmp,
            env=env,
            check=True,
            timeout=240,
        )
        report = json.loads((work / "result.json").read_bytes())
        if gpu and (_lease() != gpu or report["inputs_sha256"] != args.expected_inputs):
            raise RuntimeError("GPU assignment or inputs changed")
        _validate(args)
        if files != _files():
            raise RuntimeError("comparison code changed")
        report.update(
            contract="v3_vrl_training_v1",
            check_inputs=args.check_inputs,
            project_files=files,
            measurement="One in-process reader, warm caches. Train wall includes load, transfer, "
            "forward, backward, SGD and final synchronization. Excludes projection, reset, "
            "validation and hashes. Both paths use newly solved V3 channels.",
        )
        ready = work / "verified.json"
        ready.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.link(ready, out)
        print(
            json.dumps(
                dict(
                    path=str(out),
                    sha256=_hash(out),
                    inputs_sha256=report["inputs_sha256"],
                    median=report["median"],
                )
            ),
            flush=True,
        )


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "factory", "reference", "vrl", "cohort", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--cohort-pin", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-inputs", action="store_true", help="CPU validation and two train steps per reader"
    )
    mode.add_argument(
        "--expected-inputs", help="Digest from --check-inputs. Requires a single Scheduler GPU."
    )
    args = parser.parse_args()
    _execute(args)


if __name__ == "__main__":
    main()

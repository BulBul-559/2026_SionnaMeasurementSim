"""Short Scheduler-only CPU/CUDA witness for the repository's two-UE fixture."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _worker(output, backend):
    """Run only after the DevicePool initializer has bound this worker."""
    from sionna_measurement_sim.app.simulate import _simulate
    from sionna_measurement_sim.config.stages import TruthSpec
    from sionna_measurement_sim.runtime.workers import current_device_report, require_worker_device

    binding = current_device_report()
    require_worker_device(backend, binding["physical_gpu_id"])
    raw = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
    raw["products"] = ["cfr", "cir", "paths", "labels"]
    if raw["input"]["max_bs"] != 1 or raw["input"]["max_ue"] != 2 or raw["grid"]["count"] != 48:
        raise ValueError("requires the original tiny test scene")
    cases = {
        "direct": dict(rt={"max_depth": 0}),
        "reflections": dict(rt={"max_depth": 1}),
        "cross": dict(
            rt={"max_depth": 0, "synthetic_array": False},
            bs={"num_cols": 2, "polarization": "cross"},
            ue={"polarization": "cross"},
        ),
    }
    paths = {}
    for name, fixture in cases.items():
        spec = TruthSpec.model_validate(dict(raw, **fixture))
        ref = _simulate(spec, output / name / backend, backend)
        paths[name] = ref.directory
    import mitsuba as mi

    binding["rt_backend"] = mi.variant()
    prefix = "cuda_" if backend == "cuda" else "llvm_"
    if not mi.variant().startswith(prefix):
        raise RuntimeError(f"unexpected RT backend: {binding}")
    if backend == "cuda":
        import torch

        torch.cuda.synchronize()
        binding["torch_allocated_peak_bytes"] = torch.cuda.max_memory_allocated()
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        )
        mine = [
            line.split(",")
            for line in rows.splitlines()
            if len(line.split(",")) == 3 and line.split(",")[1].strip() == str(os.getpid())
        ]
        if not mine or {r[0].strip() for r in mine} != {binding["gpu_uuid"]}:
            raise RuntimeError("worker PID and assigned UUID differ")
        binding["process_memory_sample_mib"] = max(int(r[2]) for r in mine)
    return binding, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir.resolve()
    os.chdir(ROOT)
    from sionna_measurement_sim.io.stage_store import write_record
    from sionna_measurement_sim.postprocess.device_witness import device_witness
    from sionna_measurement_sim.runtime.devices import resolve_device_plan, run_on_device

    gpu = resolve_device_plan("cuda", require_gpu=True, torch_deterministic=True)
    if (
        not gpu.managed
        or len(gpu.devices) != 1
        or os.environ.get("BASELINE_ASSIGNED_GPU_COUNT") != "1"
        or os.environ.get("BASELINE_ASSIGNED_GPU_INDICES") != str(gpu.gpu_ids[0])
    ):
        raise RuntimeError("one exclusive Scheduler GPU assignment required")
    cpu = resolve_device_plan("cpu", torch_deterministic=True)
    output.mkdir(parents=True, exist_ok=False)
    gpu_binding, candidate = run_on_device(gpu, _worker, output, "cuda")
    cpu_binding, reference = run_on_device(cpu, _worker, output, "cpu")
    details = {"plan": gpu.summary(), "cpu": cpu_binding, "cuda": gpu_binding, "cases": {}}
    for name, directory in reference.items():
        report = device_witness(directory, candidate[name])
        write_record(output / name / "comparison.json", report)
        details["cases"][name] = {
            key: report.get(key)
            for key in ("status", "numerical_failures", "discrete", "path_alignment")
        }
    write_record(output / "validation.json", details)
    print(json.dumps(details, ensure_ascii=False), flush=True)
    return int(any(s["status"] != "passed" for s in details["cases"].values()))


if __name__ == "__main__":
    raise SystemExit(main())

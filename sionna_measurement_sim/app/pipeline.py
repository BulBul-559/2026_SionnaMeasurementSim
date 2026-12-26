"""Minimal independent entry points for propagation, observations and scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

COMMANDS = ("simulate", "observe", "evaluate")


def add_stage_parsers(subparsers) -> None:
    for name in COMMANDS:
        stage = subparsers.add_parser(name)
        if name != "evaluate":
            stage.add_argument("--config", default=argparse.SUPPRESS, help="stage-specific YAML")
        stage.add_argument("--output-dir", type=Path, required=True)
        if name == "simulate":
            stage.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
            stage.add_argument("--gpu-ids", nargs="+", type=int, default=[])
        else:
            stage.add_argument("--truth", type=Path, required=True)
            stage.add_argument(
                "--block-frames",
                type=int,
                default=64,
                help="maximum number of receive frames per computation block",
            )
        if name == "observe":
            stage.add_argument(
                "--work-dir", type=Path, help="reuse verified whole observation frame blocks"
            )
            stage.add_argument("--replay", type=Path, help="published clean observation to replay")
        if name == "evaluate":
            stage.add_argument("--obs", type=Path, required=True)
            stage.add_argument(
                "--details", action="store_true", help="write per-member Parquet and HTML"
            )


def run_stage(args: argparse.Namespace) -> int:
    if args.command == "evaluate":
        from sionna_measurement_sim.app.evaluate import evaluate

        if args.config:
            raise ValueError("evaluation uses published manifests and accepts no simulation config")
        print(
            json.dumps(
                evaluate(
                    args.truth,
                    args.obs,
                    args.output_dir,
                    block_frames=args.block_frames,
                    details=args.details,
                ),
                allow_nan=False,
            )
        )
        return 0
    if not args.config:
        raise ValueError(f"{args.command} requires a stage-specific --config")
    recipe = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.command == "simulate":
        from sionna_measurement_sim.app.simulate import simulate
        from sionna_measurement_sim.config.truth_spec import TruthSpec

        ref = simulate(
            TruthSpec.model_validate(recipe),
            args.output_dir,
            device=args.device,
            gpu_ids=tuple(args.gpu_ids),
        )
    else:
        from sionna_measurement_sim.app.observe import observe
        from sionna_measurement_sim.config.stages import parse_observation

        ref = observe(
            parse_observation(recipe),
            args.truth,
            args.output_dir,
            replay=args.replay,
            work_dir=args.work_dir,
            block_frames=args.block_frames,
        )
    print(ref.directory / "manifest.json")
    return 0

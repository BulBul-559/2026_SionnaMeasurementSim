"""Build a V3 training index without creating channel copies or launching RT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sionna_measurement_sim.training.stage_index import MODES, build_batch_index, build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path, help="V3 truth QA plan with splits")
    source.add_argument("--batch", type=Path, help="Verified B batch index")
    parser.add_argument("--batch-pin", help="External SHA-256 of B batch index")
    parser.add_argument(
        "--recipe-id", action="append", help="Select a full recipe column (repeatable)"
    )
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--obs",
        type=Path,
        action="append",
        default=[],
        help="Explicit observation directory (repeatable)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch is not None:
        if not args.batch_pin or args.obs or args.mode == "truth":
            parser.error("--batch needs --batch-pin, obs or paired mode, and no --obs")
        pin = build_batch_index(
            args.batch,
            args.batch_pin,
            args.output,
            mode=args.mode,
            recipe_ids=tuple(args.recipe_id) if args.recipe_id else None,
        )
    else:
        if args.batch_pin or args.recipe_id:
            parser.error("--batch-pin and --recipe-id require --batch")
        pin = build_index(args.plan, args.obs, args.output, mode=args.mode)
    print(json.dumps({"index": str(args.output.resolve()), "manifest_sha256": pin}))


if __name__ == "__main__":
    main()

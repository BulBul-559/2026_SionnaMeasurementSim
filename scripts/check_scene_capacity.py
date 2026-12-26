"""Plan unique CFR rows from two pinned metadata files. Never opens scene files."""

import argparse
import json
import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sionna_measurement_sim.benchmark.scene_capacity import (
        DEFAULT_ROWS,
        DEFAULT_SEED,
        build_plan,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, required=True, help="independent version directory"
    )
    parser.add_argument("--pin", required=True, help="externally verified reference.json SHA-256")
    parser.add_argument("--target-rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--full", action="store_true", help="include per-scene quotas on stdout")
    args = parser.parse_args()
    try:
        plan = build_plan(args.reference, args.pin, target_rows=args.target_rows, seed=args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.full:
        del plan["allocation"]
    print(json.dumps(plan, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

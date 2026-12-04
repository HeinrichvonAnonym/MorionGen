#!/usr/bin/env python3
"""Compare a native and reconstructed OpenSim model."""

import argparse
import json
from pathlib import Path
import sys

import opensim as osim


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "utils"))

from motiogen.kx.model_audit import compare_models


def main() -> None:
    osim.Logger.setLevelString("error")
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-label")
    parser.add_argument("--principal-axis-relative-tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--skip-fk-response",
        action="store_true",
        help="Skip the default +/-1 degree/mm central FK response comparison",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {args.output}")
    result = compare_models(
        args.reference,
        args.candidate,
        reference_label=args.reference_label,
        principal_axis_relative_tolerance=args.principal_axis_relative_tolerance,
        include_fk_response=not args.skip_fk_response,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(args.output)


if __name__ == "__main__":
    main()

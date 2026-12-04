import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.optical_pig_combined_review import run, compare

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    experiment = sub.add_parser('run')
    experiment.add_argument('--config', type=Path, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    report = sub.add_parser('compare')
    report.add_argument('--index', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'run': run(args.config.resolve(), args.output.resolve(), ROOT)
    else: compare(args.index.resolve(), args.output.resolve())

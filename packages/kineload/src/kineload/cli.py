import argparse
import glob
import json
import sys
from .config import load_config
from .runner import run
from .registry import default_modules
from .ledger import aggregate_ledgers


def main():
    p = argparse.ArgumentParser(prog="kineload")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--set", action="append", default=[])
    sub.add_parser("list-modules")
    a = sub.add_parser("aggregate")
    a.add_argument("ledger_glob", nargs="+")
    args = p.parse_args()
    try:
        if args.command == "list-modules":
            value = default_modules().describe()
        elif args.command == "aggregate":
            paths = sorted(
                {p for pattern in args.ledger_glob for p in glob.glob(pattern)}
            )
            if not paths:
                raise ValueError("no ledgers matched")
            value = aggregate_ledgers(paths)
        else:
            value = run(load_config(args.config, args.set), args.out)
            print(
                json.dumps(
                    {
                        "run_id": value["run_id"],
                        "ledger": args.out + "/run_ledger.json",
                        "modules": {
                            k: r["status"] for k, r in value["modules"].items()
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return int(
                any(
                    r["status"] == "failed"
                    or (
                        r["status"] == "unsupported_load_type"
                        and value["external_loads"]["policy"] == "error"
                    )
                    for r in value["modules"].values()
                )
                or any(s["status"] == "failed" for s in value["stages"].values())
            )
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0
    except Exception as e:
        print(type(e).__name__ + ": " + str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

"""Parent imports stdlib only; all C++ heaps live in the single fork child."""

import os
import sys
import time
import traceback
from pathlib import Path
from .io import read_json, write_json
from .runtime import THREAD_ENV


def main():
    for k, v in THREAD_ENV.items():
        if os.environ.get(k) != v:
            raise RuntimeError("thread discipline not established before import")
    path = Path(sys.argv[1])
    job = read_json(path)
    out = Path(job["output"])
    result = path.with_name(job["name"] + ".result.json")
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        exitcode = 1
        try:
            from .security import install_guard

            evaluation = job["config"].get("extensions", {}).get("evaluation")
            if evaluation is not None:
                from .security import authorize_evaluation
                authorize_evaluation(evaluation, out, job["config"])
            state = install_guard(
                out,
                out / "logs" / (job["name"] + ".access.jsonl"),
                job.get("mounts", []),
            )
            from .provenance import verify_source, install_import_verifier
            from .io import verify

            for ref in (
                job["config"]["extensions"]
                .get("kineload_build", {})
                .get("source_assets", [])
            ):
                verify(ref)
            root = job["config"]["runtime"][job["source"] + "_root"]
            sys.path[:0] = [
                root + "/utils",
                root + "/utils/motiogen",
                root + "/python/scripts",
            ]
            frozen = verify_source(job["source"], root, job.get("plugin_id"))
            imported = install_import_verifier(job["source"], root)
            import importlib

            module, func = job["backend"].split(":")
            loaded = importlib.import_module(module)
            call = getattr(loaded, func)
            from .io import asset

            backend_asset = asset(loaded.__file__)
            data = call(job)
            write_json(
                result,
                {
                    "status": data.pop("status", "ok"),
                    "data": data,
                    "frozen_assets": frozen,
                    "imported_code": imported,
                    "backend_code": backend_asset,
                    "runtime_versions": {
                        name: getattr(sys.modules.get(name), "__version__", None)
                        for name in ("numpy", "scipy", "opensim")
                    },
                    "python_version": sys.version,
                    "access": state,
                },
            )
            exitcode = 0
        except BaseException as e:
            traceback.print_exc()
            try:
                write_json(
                    result,
                    {
                        "status": "failed",
                        "reason": type(e).__name__ + ": " + str(e),
                        "traceback": traceback.format_exc(),
                    },
                )
            except BaseException:
                pass
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exitcode)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())

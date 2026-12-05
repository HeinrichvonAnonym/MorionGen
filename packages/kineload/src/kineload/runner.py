from pathlib import Path
from .specs import RunConfig
from .io import write_json, read_json, asset
from .runtime import launch_supervisor
from .security import checked_path, deny_name


def run(config, out_dir):
    config = RunConfig.from_dict(
        config if isinstance(config, dict) else config.to_dict()
    )
    config.validate()
    evaluation = config.extensions.get("evaluation")
    if evaluation is not None:
        from .security import authorize_evaluation
        from .runtime import require_evaluation_budget

        require_evaluation_budget()
        authorize_evaluation(evaluation, out_dir, config.to_dict())
        from .evaluation import inputs_for, manifest
        from .io import verify

        doc = manifest(evaluation["manifest"], evaluation["sha256"])
        for record in inputs_for(doc, doc["clips"][evaluation["id"]]):
            verify(record)
    deny_name(config.actor.actor_id)
    deny_name(config.motion.motion_id)
    out = checked_path(out_dir)
    # Exclusive run directory is the append-only transaction boundary.
    out.mkdir(parents=True, exist_ok=False)
    for d in ("tmp", "logs"):
        (out / d).mkdir()
    import subprocess

    package = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=package,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    config.extensions["kineload_build"] = {
        "commit": commit,
        "source_assets": [asset(p) for p in sorted(package.rglob("*.py"))]
        + [asset(p) for p in sorted((package / "data").glob("*.json"))],
    }
    path = out / "run_config.json"
    write_json(path, config.to_dict())
    if evaluation is None:
        rc = launch_supervisor(path, out, config.runtime.python)
    else:
        from .runtime import environment

        rc = subprocess.run([config.runtime.python, "-B", "-m", "kineload.supervisor",
                             str(path), str(out)], env=environment(out), check=False).returncode
    ledger = out / "run_ledger.json"
    if ledger.exists():
        return read_json(ledger)
    raise RuntimeError(f"isolated supervisor failed ({rc}); inspect {out}")

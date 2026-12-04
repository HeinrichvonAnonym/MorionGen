import copy
import json
import os
from pathlib import Path
from .io import read_json
from .security import checked_path
from .specs import RunConfig, ConfigurationError


def apply_overrides(data, overrides):
    data = copy.deepcopy(data)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ConfigurationError("--set expects dotted.path=JSON")
        parts = key.split(".")
        target = data
        for part in parts[:-1]:
            if isinstance(target, list):
                target = target[int(part)]
            else:
                target = target.setdefault(part, {})
        last = int(parts[-1]) if isinstance(target, list) else parts[-1]
        target[last] = json.loads(value)
    return data


def load_config(path, overrides=()):
    p = checked_path(path)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(p.read_text())
    else:
        data = read_json(p)
    data = apply_overrides(data, overrides)

    # All user-supplied relative paths are relative to the config, never cwd.
    def resolve(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if isinstance(x, str) and (
                    k.endswith("_path")
                    or k
                    in (
                        "mk_osim",
                        "mx_osim",
                        "scaled_fbls_osim",
                        "canonical_mapping",
                        "asset_manifest",
                        "python",
                        "akx_root",
                        "m_root",
                    )
                ):
                    declared = p.parent / x if not Path(x).is_absolute() else Path(x)
                    resolved = checked_path(declared)
                    # Validate the symlink target, but preserve the venv entry
                    # point: Python discovers pyvenv.cfg relative to this name.
                    v[k] = os.path.abspath(declared) if k == "python" else str(resolved)
                elif k == "read_paths":
                    v[k] = [
                        str(
                            checked_path(
                                p.parent / y if not Path(y).is_absolute() else y
                            )
                        )
                        for y in x
                    ]
                else:
                    resolve(x)
        elif isinstance(v, list):
            for x in v:
                resolve(x)

    # M3-only paths are deliberately not resolved here: L4 runs before M3 I/O.
    for k in ("actor", "motion", "runtime", "x"):
        resolve(data.get(k, {}))
    for module in data.get("modules", []):
        if module.get("config_path") and not Path(module["config_path"]).is_absolute():
            module["config_path"] = str(p.parent / module["config_path"])
    return RunConfig.from_dict(data)

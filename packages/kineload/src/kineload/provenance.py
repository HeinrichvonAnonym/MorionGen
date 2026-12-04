import importlib
import json
import sys
from pathlib import Path
from .io import asset, verify, read_json, digest
from .specs import ConfigurationError

AKX_COMMIT = "296365389b0fa5e5810d7042c2ef98381208be4d"
M_COMMIT = "320c7d42a7bb6333b7b8eac5c3bfaeb5a815fd63"
DATA = Path(__file__).parent / "data"


def lock():
    return read_json(DATA / "frozen_assets.json")


def verify_source(source, root, plugin=None):
    records = []
    for ref in lock()["sources"][source]:
        if source == "m" and plugin and ref.get("module") not in ("common", plugin):
            continue
        if (
            source == "akx"
            and not (plugin and ref.get("module") == plugin)
            and ref["relative_path"]
            not in (
                "config/evalkit_osim_alignment_v1/protocol_d_v2.json",
                "config/evalkit_osim_alignment_v1/s6_projection_v3_3.json",
            )
        ):
            continue
        current = {
            "path": str(Path(root) / ref["relative_path"]),
            "sha256": ref["sha256"],
        }
        verify(current)
        records.append(current)
    return records


def module_config(plugin, spec, root):
    if not plugin.config_name:
        return {}, None
    entries = [
        r
        for r in lock()["sources"]["m"]
        if r["relative_path"].endswith("/" + plugin.config_name)
    ]
    expected = entries[0]["sha256"]
    if spec.config_sha256 is not None and spec.config_sha256 != expected:
        raise ConfigurationError("frozen config SHA cannot be overridden")
    ref = {
        "path": spec.config_path
        or str(Path(root) / "config/evalkit_osim_alignment_v1" / plugin.config_name),
        "sha256": expected,
    }
    verify(ref)
    cfg = read_json(ref["path"])
    params = cfg["frozen_solver_parameters"]
    for k, v in spec.params_override.items():
        if k not in params or params[k] != v:
            raise ConfigurationError("frozen scientific parameter override: " + k)
    return cfg, ref


def verify_imports(source, root):
    known = {
        str(Path(root) / r["relative_path"]): r["sha256"]
        for r in lock()["sources"][source]
    }
    receipts = []
    for name, m in list(sys.modules.items()):
        p = getattr(m, "__file__", None)
        if not p:
            continue
        if name.startswith("motiogen") or p.startswith(
            str(Path(root) / "python/scripts") + "/"
        ):
            if p.endswith(".pyc"):
                p = importlib.util.source_from_cache(p)
            if p not in known:
                raise RuntimeError("unlocked imported source: " + str((name, p)))
            ref = {"path": p, "sha256": known[p]}
            verify(ref)
            receipts.append(ref)
    return receipts


def install_import_verifier(source, root):
    import importlib.abc
    import importlib.machinery

    known = {
        str(Path(root) / r["relative_path"]): r["sha256"]
        for r in lock()["sources"][source]
    }
    receipts = []

    class PinnedLoader(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            import hashlib

            data = Path(self.path).read_bytes()
            if hashlib.sha256(data).hexdigest() != known[self.path]:
                raise ImportError("source changed during import: " + self.path)
            return compile(data, self.path, "exec", dont_inherit=True)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None:
                return None
            p = spec.origin
            if fullname.startswith("motiogen") or (
                p and p.startswith(str(Path(root) / "python/scripts") + "/")
            ):
                if p not in known:
                    raise ImportError("source outside frozen import lock: " + str(p))
                ref = {"path": p, "sha256": known[p]}
                verify(ref)
                receipts.append(ref)
                spec.loader = PinnedLoader(fullname, p)
            return spec

    sys.meta_path.insert(0, Finder())
    return receipts

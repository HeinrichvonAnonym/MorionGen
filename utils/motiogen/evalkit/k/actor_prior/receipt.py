"""actor-prior-v1: frozen actor model, its contract and per-format observation mappings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import contract as contracts
from .model import body_digest, sha256

SCHEMA = "actor-prior-v1"
CONDITIONS = ("declared_body", "native_model", "template", "calibrated")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def digest(receipt):
    return _digest({k: v for k, v in receipt.items() if k != "actor_prior_sha256"})


def create(path, *, actor_id, dataset, condition, model, contract_path, mappings, provenance, build=None):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown actor-prior condition: {condition}")
    contract = contracts.load(contract_path)
    issues = contracts.verify_model(model, contract)
    if issues:
        raise ValueError(f"Actor model violates contract {contract['name']}: {issues[:3]}")
    for name, mapping in mappings.items():
        if set(mapping) != {"source", "source_sha256", "markers"}:
            raise ValueError(f"Mapping {name} must declare source, source_sha256 and markers")
    receipt = {
        "schema": SCHEMA, "actor_id": actor_id, "dataset": dataset, "condition": condition,
        "model": {"path": str(Path(model).resolve()), "sha256": sha256(model), "body_digest": body_digest(model)},
        "contract": {"name": contract["name"], "path": str(Path(contract_path).resolve()),
                     "file_sha256": sha256(contract_path), "contract_sha256": contract["contract_sha256"]},
        "mappings": mappings, "provenance": provenance, "build": build or {},
        "contract_issues": issues,
        "rule": "The actor model is shared by every clip and format of this actor; solvers may not change it",
    }
    receipt["actor_prior_sha256"] = digest(receipt)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(receipt, indent=1, allow_nan=False) + "\n")
    return receipt


def load(path):
    receipt = json.loads(Path(path).read_text())
    if receipt.get("schema") != SCHEMA:
        raise ValueError("Unknown actor-prior schema")
    if digest(receipt) != receipt["actor_prior_sha256"]:
        raise ValueError("Actor-prior receipt content does not match its digest")
    if sha256(receipt["model"]["path"]) != receipt["model"]["sha256"]:
        raise ValueError("Actor model file changed")
    if sha256(receipt["contract"]["path"]) != receipt["contract"]["file_sha256"]:
        raise ValueError("Contract file changed")
    contract = contracts.load(receipt["contract"]["path"])
    if contract["contract_sha256"] != receipt["contract"]["contract_sha256"]:
        raise ValueError("Contract identity changed")
    return receipt, contract


def mapping(receipt, method):
    if method not in receipt["mappings"]:
        raise ValueError(f"Actor prior {receipt['actor_id']} declares no observation mapping for {method}")
    return receipt["mappings"][method]


def identity(receipt, method):
    return {"actor_id": receipt["actor_id"], "actor_prior_sha256": receipt["actor_prior_sha256"],
            "model_sha256": receipt["model"]["sha256"], "body_digest": receipt["model"]["body_digest"],
            "contract_sha256": receipt["contract"]["contract_sha256"],
            "mapping_sha256": _digest(mapping(receipt, method))}

from .specs import (
    ActorSpec,
    MotionSpec,
    ExternalLoadSpec,
    XSpec,
    ModuleSpec,
    RunConfig,
    RuntimeSpec,
    ModuleResult,
    RunLedger,
    AggregateReport,
)
from .registry import ModuleRegistry, XRegistry, InputAdapterRegistry, Plugin
from .ledger import aggregate_ledgers


def run(config, out_dir):
    from .runner import run as execute

    return execute(config, out_dir)


__version__ = "0.1.0"

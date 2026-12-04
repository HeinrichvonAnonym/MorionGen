"""K/X alignment utilities with environment-local optional dependencies."""

__all__ = ["audit_model", "compare_models"]


def __getattr__(name):
    if name in __all__:
        from .model_audit import audit_model, compare_models
        return {"audit_model": audit_model, "compare_models": compare_models}[name]
    raise AttributeError(name)

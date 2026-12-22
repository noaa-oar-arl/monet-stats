"""Optional native engine discovery and scheduler integration."""

from __future__ import annotations

import os
from functools import cache
from importlib import import_module
from typing import Any

_ENGINE = os.environ.get("MONET_STATS_ENGINE", "python").lower()
if _ENGINE not in {"python", "rust", "auto"}:
    raise ValueError("MONET_STATS_ENGINE must be python, rust, or auto.")


@cache
def _load_native():
    try:
        module = import_module("monet_stats_rust._core")
    except ModuleNotFoundError as exc:
        if exc.name not in {"monet_stats_rust", "monet_stats_rust._core"}:
            raise
        raise ImportError("Install a matching MONET-Stats Rust wheel on the client and every worker.") from exc
    if getattr(module, "binding_version", lambda: None)() != 4:
        raise ImportError("The MONET-Stats Rust wheel uses an incompatible binding version.")
    return module


class _NativeCore:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        # Resolve on the worker so distributed graphs never serialize a native module.
        return getattr(_load_native(), name)


rust_core = _NativeCore()


def has_rust_core() -> bool:
    """Return whether the configured native backend is available."""
    if _ENGINE == "python":
        return False
    try:
        _load_native()
    except ImportError:
        if _ENGINE == "rust":
            raise
        return False
    return True


def allow_rayon_in_task(is_dask: bool) -> bool:
    """Use Rayon in eager calls and in explicitly configured Dask workers."""
    return not is_dask or os.environ.get("MONET_STATS_DASK_RAYON") == "1"


def smart_compute(obj: Any) -> Any:
    """Compute using the scheduler selected by Xarray and Dask."""
    return obj.compute() if hasattr(obj, "compute") else obj

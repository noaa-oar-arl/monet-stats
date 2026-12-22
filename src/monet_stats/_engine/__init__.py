"""Internal Rust-backed execution planner and runtime helpers."""

from .planner import ALL_RUST_PLAN_METRICS, compile_layout, execute_plan
from .runtime import allow_rayon_in_task, has_rust_core, rust_core, smart_compute

__all__ = [
    "ALL_RUST_PLAN_METRICS",
    "allow_rayon_in_task",
    "compile_layout",
    "execute_plan",
    "has_rust_core",
    "rust_core",
    "smart_compute",
]

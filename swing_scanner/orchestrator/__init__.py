"""
swing_scanner.orchestrator
==========================
System Orchestrator — unified pipeline connecting all layers.

Lazy imports: nothing is loaded until explicitly imported.
"""
from __future__ import annotations

__all__ = ["SystemOrchestrator", "OrchestratorResult"]


def __getattr__(name):
    if name in ("SystemOrchestrator", "OrchestratorResult"):
        from swing_scanner.orchestrator.orchestrator import (
            SystemOrchestrator,
            OrchestratorResult,
        )
        return locals()[name]
    raise AttributeError(f"module 'swing_scanner.orchestrator' has no attribute {name!r}")

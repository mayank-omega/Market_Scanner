"""
orchestrator/exceptions.py
===========================
Orchestrator-specific exception hierarchy.
Wraps lower-layer errors to give callers a single catch point.
"""
from swing_scanner.core.exceptions import SwingScannerError


class OrchestratorError(SwingScannerError):
    """Base for all orchestrator errors."""


class PipelineStageError(OrchestratorError):
    """Raised when a specific pipeline stage fails."""

    def __init__(self, stage: int, stage_name: str, cause: Exception) -> None:
        super().__init__(f"Stage {stage} ({stage_name}) failed: {cause}")
        self.stage      = stage
        self.stage_name = stage_name
        self.cause      = cause

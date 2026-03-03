"""
services/evaluation/__init__.py
================================
Public surface for the Evaluation Engine.

    from swing_scanner.services.evaluation import EvaluationService
    from swing_scanner.services.evaluation import DatabaseManager
"""

from swing_scanner.services.evaluation.database_manager import DatabaseManager
from swing_scanner.services.evaluation.evaluation_service import EvaluationService

__all__ = ["EvaluationService", "DatabaseManager"]

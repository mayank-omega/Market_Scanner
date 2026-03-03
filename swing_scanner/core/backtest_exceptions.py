"""
core/backtest_exceptions.py
============================
Typed exceptions for the Backtesting Engine.
"""
from __future__ import annotations


class BacktestError(Exception):
    """Base exception for the backtesting layer."""


class InsufficientDataError(BacktestError):
    """Raised when the price series is too short for a meaningful backtest."""


class SignalDataMissingError(BacktestError):
    """Raised when no signals exist for the requested backtest period."""


class PriceDataMissingError(BacktestError):
    """Raised when required price data is unavailable."""


class ConfigurationError(BacktestError):
    """Raised when BacktestConfig contains invalid or conflicting values."""

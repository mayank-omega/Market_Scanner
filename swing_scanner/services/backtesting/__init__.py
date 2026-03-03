"""
services/backtesting/__init__.py
=================================
    from swing_scanner.services.backtesting import Backtester, SignalGenerator
"""
from swing_scanner.services.backtesting.backtester import Backtester
from swing_scanner.services.backtesting.signal_generator import SignalGenerator, SignalRecord
from swing_scanner.services.backtesting.metrics_calculator import MetricsCalculator

__all__ = ["Backtester", "SignalGenerator", "SignalRecord", "MetricsCalculator"]

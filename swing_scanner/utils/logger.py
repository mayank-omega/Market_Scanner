"""
utils/logger.py
===============
Centralised logging factory.  Every module obtains a logger via
``get_logger(__name__)`` — this keeps handler registration in one place
and avoids duplicate handlers in long-running processes.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from swing_scanner.config.settings import app_config

_HANDLER_REGISTERED: bool = False


def _bootstrap_root_logger() -> None:
    """
    Configure the root logger exactly once.
    Adds:
      • StreamHandler  → stdout (coloured where supported)
      • RotatingFileHandler → logs/swing_scanner.log (10 MB × 5 backups)
    """
    global _HANDLER_REGISTERED
    if _HANDLER_REGISTERED:
        return

    root = logging.getLogger()
    root.setLevel(app_config.log_level)

    fmt = logging.Formatter(app_config.log_format, datefmt="%Y-%m-%d %H:%M:%S")

    # ── Console handler ──────────────────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    # ── Rotating file handler ────────────────────────────────────────────────
    log_file: Path = app_config.log_dir / "swing_scanner.log"
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    _HANDLER_REGISTERED = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger, bootstrapping root handlers on first call.

    Usage::

        from swing_scanner.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Service started")
    """
    _bootstrap_root_logger()
    return logging.getLogger(name)

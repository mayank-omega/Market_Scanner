"""
run_api.py
==========
Entry point for the Swing Scanner FastAPI backend.

Usage:
    python run_api.py                   # default host/port from config
    python run_api.py --port 9000
    python run_api.py --reload          # dev mode with auto-reload
"""
from __future__ import annotations

import argparse
import sys

import uvicorn

from swing_scanner.api.config import get_api_settings


def main() -> None:
    settings = get_api_settings()

    parser = argparse.ArgumentParser(description="Swing Scanner API Server")
    parser.add_argument("--host",   default=settings.host,  help="Bind host")
    parser.add_argument("--port",   default=settings.port,  type=int, help="Bind port")
    parser.add_argument("--reload", action="store_true",    help="Enable auto-reload (dev)")
    parser.add_argument("--workers",default=1,              type=int, help="Worker processes")
    args = parser.parse_args()

    print(f"\n  {settings.title} v{settings.version}")
    print(f"  http://{args.host}:{args.port}")
    print(f"  Docs: http://{args.host}:{args.port}/docs\n")

    uvicorn.run(
        "swing_scanner.api.app:app",
        host    = args.host,
        port    = args.port,
        reload  = args.reload,
        workers = args.workers if not args.reload else 1,
        log_level = "info",
    )


if __name__ == "__main__":
    main()

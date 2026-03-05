"""
api/client.py
=============
HTTP client for the FastAPI backend.
All API calls go through this module - never call requests directly from pages.
"""
import os
import logging
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
TIMEOUT        = 120   # scan can trigger live yfinance download (~60s)
SCAN_TIMEOUT   = 120


def _get(endpoint: str, params: Dict = None, timeout: int = None) -> Optional[Dict]:
    try:
        r = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=timeout or TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        logger.error("Cannot connect to API at %s", BASE_URL)
        return None
    except requests.exceptions.HTTPError as e:
        logger.error("API error %s: %s", endpoint, e)
        return None
    except Exception as e:
        logger.error("Unexpected error %s: %s", endpoint, e)
        return None


def get_health() -> Optional[Dict]:
    return _get("/health")


def get_scan(
    top_n: int = 20,
    min_confidence: float = 0.55,
    sort_by: str = "confidence",
    direction: Optional[str] = None,
) -> Optional[Dict]:
    params = {"top_n": top_n, "min_confidence": min_confidence, "sort_by": sort_by}
    if direction:
        params["direction"] = direction
    return _get("/scan", params, timeout=SCAN_TIMEOUT)


def get_prediction(symbol: str) -> Optional[Dict]:
    return _get(f"/predict/{symbol}")


def get_performance() -> Optional[Dict]:
    return _get("/performance")

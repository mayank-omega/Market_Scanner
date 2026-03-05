"""
api/client.py
=============
All HTTP calls to the FastAPI backend go through here.
Field names match schemas.py exactly:
  - bullish_probability  (NOT bull / bearish_probability)
  - confidence_level     (NOT confidence)
  - confidence_score
  - expected_move_pct    (NOT expected_move_percent)
  - hold_days            (NOT horizon_days)
  - symbol               (NOT stock)
  - direction            (SignalDirection enum)
"""
from __future__ import annotations
import os, logging, time
from typing import Dict, List, Optional
import requests

logger   = logging.getLogger(__name__)
BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
TIMEOUT  = 120   # scan may trigger live yfinance download (~60s cold start)
FAST     = 8


def _get(path: str, params: Dict = None, timeout: int = None) -> Optional[Dict]:
    try:
        r = requests.get(f"{BASE_URL}{path}", params=params, timeout=timeout or TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        logger.error("API offline: %s", BASE_URL)
        return None
    except requests.exceptions.Timeout:
        logger.error("Timeout on %s after %ss", path, timeout or TIMEOUT)
        return None
    except requests.exceptions.HTTPError as e:
        logger.error("HTTP %s %s: %s", e.response.status_code, path, e.response.text[:200])
        return None
    except Exception as e:
        logger.error("Error %s: %s", path, e)
        return None


def get_health() -> Optional[Dict]:
    return _get("/health", timeout=FAST)


def get_scan(top_n: int = 20, min_confidence: float = 0.0,
             sort_by: str = "confidence",
             direction: Optional[str] = None) -> Optional[Dict]:
    p = {"top_n": top_n, "min_confidence": min_confidence, "sort_by": sort_by}
    if direction:
        p["direction"] = direction
    return _get("/scan", p, timeout=TIMEOUT)


def get_prediction(symbol: str) -> Optional[Dict]:
    """symbol can be 'RELIANCE' or 'RELIANCE.NS' — both work."""
    clean = symbol.upper().replace(".NS", "")
    return _get(f"/predict/{clean}", timeout=TIMEOUT)


def get_performance() -> Optional[Dict]:
    return _get("/performance", timeout=FAST)

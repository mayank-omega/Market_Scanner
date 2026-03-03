import sys
from unittest.mock import MagicMock
if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = MagicMock()

"""
core/exceptions.py
==================
Domain-specific exception hierarchy for the Swing Scanner system.

Defining exceptions centrally:
  • prevents circular imports
  • makes error handling consistent across layers
  • allows callers to catch at the right granularity
"""


class SwingScannerError(Exception):
    """Base exception for all Swing Scanner errors."""


# ---------------------------------------------------------------------------
# Ingestion layer exceptions
# ---------------------------------------------------------------------------

class IngestionError(SwingScannerError):
    """Raised when the data ingestion pipeline encounters a fatal error."""


class TickerFetchError(IngestionError):
    """Raised when a specific ticker cannot be fetched after all retries."""

    def __init__(self, ticker: str, reason: str) -> None:
        self.ticker = ticker
        self.reason = reason
        super().__init__(f"Failed to fetch '{ticker}': {reason}")


class InsufficientDataError(IngestionError):
    """
    Raised when a fetched symbol has fewer rows than the configured
    minimum required for downstream processing.
    """

    def __init__(self, ticker: str, rows: int, required: int) -> None:
        self.ticker = ticker
        self.rows = rows
        self.required = required
        super().__init__(
            f"'{ticker}' returned only {rows} rows (minimum: {required})"
        )


class DataAlignmentError(IngestionError):
    """Raised when date alignment across data sources fails."""


class DataQualityError(IngestionError):
    """Raised when data quality checks fail beyond acceptable thresholds."""


# ---------------------------------------------------------------------------
# Feature Engineering layer exceptions
# ---------------------------------------------------------------------------

class FeatureEngineeringError(SwingScannerError):
    """Raised when the feature engineering pipeline encounters a fatal error."""


class InsufficientHistoryError(FeatureEngineeringError):
    """
    Raised when a symbol has too few rows to compute a meaningful feature.
    e.g. MACD slow period is 26 — we need at least 26 rows.
    """

    def __init__(self, symbol: str, available: int, required: int, feature: str) -> None:
        self.symbol = symbol
        self.available = available
        self.required = required
        self.feature = feature
        super().__init__(
            f"'{symbol}' has only {available} rows — "
            f"need {required} to compute '{feature}'"
        )


class FeatureColumnMissingError(FeatureEngineeringError):
    """Raised when a required source column is absent from the unified DataFrame."""

    def __init__(self, column: str, context: str = "") -> None:
        self.column = column
        msg = f"Required column '{column}' not found in DataFrame"
        if context:
            msg += f" ({context})"
        super().__init__(msg)

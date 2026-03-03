"""ML layer exceptions."""


class MLError(Exception):
    """Base exception for ML layer."""


class ModelTrainingError(MLError):
    """Raised when model training fails."""


class ModelPredictionError(MLError):
    """Raised when prediction fails."""


class InsufficientDataError(MLError):
    """Raised when there is not enough data to train/predict."""


class ModelNotFoundError(MLError):
    """Raised when a saved model cannot be located on disk."""


class FeatureValidationError(MLError):
    """Raised when the input feature DataFrame fails validation."""

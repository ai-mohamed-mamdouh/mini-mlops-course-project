class MLServiceError(Exception):
    """
    Base exception for ML service errors.
    """


class ModelLoadError(MLServiceError):
    """
    Raised when loading the ML model fails.
    """


class PredictionError(MLServiceError):
    """
    Raised when model inference fails.
    """


class PreprocessingError(MLServiceError):
    """
    Raised when input preprocessing fails.
    """


class PostprocessingError(MLServiceError):
    """
    Raised when output postprocessing fails.
    """

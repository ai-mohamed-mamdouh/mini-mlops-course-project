from abc import abstractmethod
from typing import Protocol

import numpy as np


class Model(Protocol):
    """Abstract interface for all model implementations in the project."""

    @abstractmethod
    def predict(self, input_data: np.ndarray) -> dict[str, np.ndarray]:
        ...
        """Run inference for a given input payload and return a model output."""


class ModelLoader(Protocol):
    """Abstract interface for all model loader implementations in the project."""

    @abstractmethod
    def load_model(self) -> Model:
        """Load and return a model instance."""

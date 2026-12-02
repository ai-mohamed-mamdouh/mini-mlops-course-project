from abc import abstractmethod
from typing import Any, Protocol

from mini_mlopscourse_project.schemas.input_schema import InputSchema


class Model(Protocol):
    """Abstract interface for all model implementations in the project."""

    @abstractmethod
    def predict(self, input_data: InputSchema) -> Any:
        """Run inference for a given input payload and return a model output."""


class ModelLoader(Protocol):
    """Abstract interface for all model loader implementations in the project."""

    @abstractmethod
    def load_model(self) -> Model:
        """Load and return a model instance."""

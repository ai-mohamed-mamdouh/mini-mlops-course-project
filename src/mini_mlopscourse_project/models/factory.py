from mini_mlopscourse_project.config.settings import settings
from mini_mlopscourse_project.models.loader import (
    LocalModelLoader,
    MLflowModelLoader,
)
from mini_mlopscourse_project.models.model import ONNXModel
from mini_mlopscourse_project.models.protocol import Model


class ModelFactory:
    """Create models based on the configured source."""

    @staticmethod
    def create(source: str)-> Model:

        if source == "local":
            session = LocalModelLoader(
                settings.LOCAL_MODEL_PATH
            ).load_model()

        elif source == "mlflow":
            session = MLflowModelLoader(
                settings.MLFLOW_MODEL_URI
            ).load_model()

        else:
            raise ValueError(f"Unsupported model source: {source}")

        return ONNXModel(session)
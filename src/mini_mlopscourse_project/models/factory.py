from mini_mlopscourse_project.config.settings import settings
from mini_mlopscourse_project.models.loader import loader
from mini_mlopscourse_project.models.model import IrisModel


class ModelFactory:
    """Create configured model instances for supported project models."""

    @staticmethod
    def create(name):
        """Instantiate and return a model by its registered name."""
        
        if name == "iris":
            session = loader(settings.IRIS_MODEL_PATH)
            return IrisModel(session)

        raise ValueError(f"Unsupported model name: {name}")
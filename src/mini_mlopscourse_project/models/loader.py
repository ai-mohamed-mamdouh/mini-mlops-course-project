from pathlib import Path

import mlflow.onnx
import onnxruntime as ort

from mini_mlopscourse_project.core.exceptions import ModelLoadError
from mini_mlopscourse_project.core.logging import get_logger


class LocalModelLoader:
    """Loader for ONNX models stored locally on the filesystem."""

    def __init__(self, model_path: Path):
        self.model_path = model_path

    def load_model(self):
        """Load an ONNX model from a given path and return its inference session."""

        try:
            logger = get_logger(__name__)
            logger.info(
                f"Loading model from {self.model_path}"
            )
            session = ort.InferenceSession(self.model_path)
            logger.info(
                "Model loaded successfully"
            )
            return session

        except Exception as e:
            logger.exception(
                'load model failed'
            )
            raise ModelLoadError(
                "Cannot load model"
            ) from e
        



class MLflowModelLoader:
    """Loader for ONNX models stored in MLflow."""

    def __init__(self, model_uri: str):
        self.model_uri = model_uri

    def load_model(self) -> ort.InferenceSession:

        logger = get_logger(__name__)

        try:
            logger.info(f"Loading model from {self.model_uri}")

            model = mlflow.onnx.load_model(self.model_uri)

            session = ort.InferenceSession(
                model.SerializeToString(),
                providers=["CPUExecutionProvider"]
            )

            logger.info("Model loaded successfully")

            return session

        except Exception as e:
            logger.exception("Model loading failed")

            raise ModelLoadError(
                "Cannot load model"
            ) from e
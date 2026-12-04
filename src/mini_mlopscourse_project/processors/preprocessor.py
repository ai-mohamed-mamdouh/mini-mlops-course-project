import numpy as np

from mini_mlopscourse_project.core.exceptions import PreprocessingError
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.input_schema import InputSchema


class IrisPreprocessingStep(PipelineStep):
    """Normalize Iris features using training statistics."""

    def __init__(self):
        self.mean = np.load("artifacts/iris/mean.npy")
        self.std = np.load("artifacts/iris/std.npy")

    def run(self, input_data: InputSchema) -> np.ndarray:
        try:
            features = np.asarray(input_data.features, dtype=np.float32)

            features = (features - self.mean) / self.std

            return features.astype(np.float32)

        except Exception as e:
            raise PreprocessingError("Iris preprocessing failed") from e

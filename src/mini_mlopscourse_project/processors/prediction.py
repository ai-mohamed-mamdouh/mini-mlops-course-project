import numpy as np

from mini_mlopscourse_project.models.protocol import Model
from mini_mlopscourse_project.processors.protocol import PipelineStep


class PredictionStep(PipelineStep[np.ndarray, dict[str, np.ndarray]]):
    def __init__(self, model: Model):
        self.model = model

    def run(self, input_data: np.ndarray) -> dict[str, np.ndarray]:
        return self.model.predict(input_data)

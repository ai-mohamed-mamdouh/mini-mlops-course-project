import numpy as np

from mini_mlopscourse_project.models.protocol import Model
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.input_schema import InputSchema


class ModelPredictionStep(PipelineStep) :

    def __init__(self, model: Model) :
        self.model = model

    def run(self, input_data: InputSchema) -> np.ndarray : 
        logits = self.model.predict(input_data)

        return logits

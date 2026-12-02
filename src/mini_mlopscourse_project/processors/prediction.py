import numpy as np

from mini_mlopscourse_project.models.model import IrisModel
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.input_schema import InputSchema


class ModelPredictionStep(PipelineStep) :

    def __init__(self, iris_model: IrisModel) :
        self.iris_model = iris_model

    def run(self, input_data: InputSchema) -> np.ndarray : 
        logits = self.iris_model.predict(input_data)

        return logits

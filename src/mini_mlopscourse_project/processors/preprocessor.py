import numpy as np

from mini_mlopscourse_project.core.exceptions import (
    PreprocessingError,
)
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.input_schema import InputSchema


class PreprocessingStep(PipelineStep) :
    def __init__(self):

        self.mean = np.load('artifacts/iris/mean.npy')
        self.std = np.load('artifacts/iris/std.npy')


    def run(
        self,
        input_data: InputSchema
    ) -> InputSchema:
        """
        Normalize Iris features using training statistics.
        """
        try:
            features = np.array(
                input_data.features,
                dtype=np.float32
            )
            features = (features - self.mean) / self.std
            return InputSchema(features=features)
        
        except Exception as e:
            raise PreprocessingError(
                "Cannot make PreProcessing"
            ) from e
from onnxruntime import InferenceSession

from mini_mlopscourse_project.core.exceptions import PredictionError
from mini_mlopscourse_project.schemas.input_schema import InputSchema


class ONNXModel:
    """Generic wrapper for ONNX model inference."""

    def __init__(self, session: InferenceSession):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    def predict(self, input_data: InputSchema):
        try:
            outputs = self.session.run(
                [self.output_name],
                {self.input_name: input_data.features},
            )

            return outputs[0]

        except Exception as e:
            raise PredictionError("Prediction failed") from e

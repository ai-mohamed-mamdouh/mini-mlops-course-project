import numpy as np
from onnxruntime import InferenceSession

from mini_mlopscourse_project.core.exceptions import PredictionError


class ONNXModel:
    """Generic wrapper for ONNX model inference."""

    def __init__(self, session: InferenceSession):
        self.session = session
        self.input_name: str = session.get_inputs()[0].name
        self.output_names: list[str] = [output.name for output in session.get_outputs()]

    def predict(self, input_data: np.ndarray) -> dict[str, np.ndarray]:
        try:
            outputs = self.session.run(
                self.output_names,
                {self.input_name: input_data},
            )

            result: dict[str, np.ndarray] = {}

            for name, output in zip(self.output_names, outputs, strict=True):
                if not isinstance(output, np.ndarray):
                    raise TypeError(f"Unsupported output type: {type(output)}")

                result[name] = output

            return result

        except Exception as e:
            raise PredictionError("Prediction failed") from e

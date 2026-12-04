import numpy as np

from mini_mlopscourse_project.core.exceptions import PostprocessingError
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.output_schema import CNNOutputSchema, OutputSchema


class IrisPostprocessingStep(PipelineStep):
    """Convert classification logits into prediction responses."""

    def __init__(self, output_name: str):
        self.output_name = output_name

    def run(self, input_data: dict[str, np.ndarray]) -> list[OutputSchema]:
        try:
            logits = input_data[self.output_name]

            if logits.ndim != 2 or logits.shape[1] == 0:
                raise ValueError("Expected logits with shape (batch_size, num_classes)")

            if not np.isfinite(logits).all():
                raise ValueError("Logits must contain finite values")

            exp_x = np.exp(logits - np.max(logits, axis=1, keepdims=True))

            proba = exp_x / np.sum(exp_x, axis=1, keepdims=True)

            preds = np.argmax(proba, axis=1)

            results = []

            for pred, prob in zip(preds, proba, strict=True):
                results.append(
                    OutputSchema(
                        preds=[int(pred)],
                        proba=[prob.tolist()],
                    )
                )

            return results

        except Exception as e:
            raise PostprocessingError("Classification postprocessing failed") from e


class CNNPostprocessingStep(PipelineStep[dict[str, np.ndarray], list[CNNOutputSchema]]):
    """Convert CNN logits into classification responses."""

    def __init__(
        self,
        output_name: str,
        class_names: list[str],
        confidence_threshold: float = 0.5,
    ):
        self.output_name = output_name
        self.class_names = class_names
        self.confidence_threshold = confidence_threshold

    def run(self, input_data: dict[str, np.ndarray]) -> list[CNNOutputSchema]:
        try:
            logits = input_data[self.output_name]

            if logits.ndim != 2:
                raise ValueError("Expected 2D classification logits")

            if logits.shape[1] != len(self.class_names):
                raise ValueError("Invalid number of classes")

            if not np.isfinite(logits).all():
                raise ValueError("Logits must contain finite values")

            exp_x = np.exp(logits - np.max(logits, axis=1, keepdims=True))

            probabilities = exp_x / np.sum(exp_x, axis=1, keepdims=True)

            predictions = np.argmax(probabilities, axis=1)

            results: list[CNNOutputSchema] = []

            for pred, prob in zip(predictions, probabilities, strict=True):
                confidence = float(prob[pred])

                predicted_class = (
                    self.class_names[int(pred)]
                    if confidence >= self.confidence_threshold
                    else "unknown"
                )

                results.append(
                    CNNOutputSchema(
                        predicted_class=predicted_class,
                        confidence=confidence,
                    )
                )

            return results

        except Exception as e:
            raise PostprocessingError("CNN postprocessing failed") from e

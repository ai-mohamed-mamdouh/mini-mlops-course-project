import numpy as np

from mini_mlopscourse_project.core.exceptions import PostprocessingError
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.output_schema import OutputSchema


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

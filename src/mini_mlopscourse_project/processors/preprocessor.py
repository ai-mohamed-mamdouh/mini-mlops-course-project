from io import BytesIO

import numpy as np
from PIL import Image

from mini_mlopscourse_project.core.exceptions import PreprocessingError
from mini_mlopscourse_project.processors.protocol import PipelineStep
from mini_mlopscourse_project.schemas.input_schema import InputSchema


class IrisPreprocessingStep(PipelineStep[InputSchema, np.ndarray]):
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


class CNNPreprocessingStep(PipelineStep[bytes, np.ndarray]):
    """Prepare images for MobileNetV2 inference."""

    def __init__(self):
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)

        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def run(self, input_data: bytes) -> np.ndarray:
        try:
            with Image.open(BytesIO(input_data)) as image:
                image = image.convert("RGB")

                image = image.resize((224, 224), Image.Resampling.BICUBIC)

                image = image.resize((232, 232), Image.Resampling.BILINEAR)

                image = image.crop((4, 4, 228, 228))

                features = np.asarray(image, dtype=np.float32) / 255.0

            features = (features - self.mean) / self.std

            features = features.transpose(2, 0, 1)

            features = np.expand_dims(features, axis=0)

            return np.ascontiguousarray(features, dtype=np.float32)

        except Exception as e:
            raise PreprocessingError("CNN preprocessing failed") from e

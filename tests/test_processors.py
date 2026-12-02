from unittest.mock import Mock

import numpy as np
import pytest

from mini_mlopscourse_project.core.exceptions import (
    PostprocessingError,
    PredictionError,
    PreprocessingError,
)
from mini_mlopscourse_project.processors import (
    PostprocessingStep,
    PredictionStep,
    PreprocessingStep,
)
from mini_mlopscourse_project.schemas import InputSchema, OutputSchema


def test_preprocessing_normalizes_batch(stats, features):
    mean, std = stats
    raw = InputSchema(features=features)
    result = PreprocessingStep().run(raw)
    assert isinstance(result, InputSchema)
    np.testing.assert_allclose(
        result.features, (np.asarray(features, dtype=np.float32) - mean) / std
    )
    assert raw.features == features


def test_preprocessing_mean_maps_to_zero(stats):
    mean, _ = stats
    result = PreprocessingStep().run(InputSchema(features=[mean.tolist()]))
    np.testing.assert_array_equal(result.features, [[0.0, 0.0, 0.0, 0.0]])


def test_preprocessing_invalid_shape(stats):
    data = InputSchema.model_construct(features=[[1.0, 2.0, 3.0]])

    with pytest.raises(PreprocessingError):
        PreprocessingStep().run(data)


def test_preprocessing_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        PreprocessingStep()


def test_prediction_step_delegates(features):
    model = Mock()
    logits = np.array([[2.0, 1.0, 0.0]])
    model.predict.return_value = logits
    data = InputSchema(features=features)
    assert PredictionStep(model).run(data) is logits
    model.predict.assert_called_once_with(data)


def test_prediction_step_propagates_error(features):
    error = PredictionError("failed")
    model = Mock()
    model.predict.side_effect = error
    with pytest.raises(PredictionError) as exc:
        PredictionStep(model).run(InputSchema(features=features))
    assert exc.value is error


def test_postprocessing_softmax_batch():
    logits = np.array([[0.0, np.log(2), np.log(3)], [4.0, 0.0, 0.0]])
    results = PostprocessingStep.run(logits)
    assert all(isinstance(item, OutputSchema) for item in results)
    assert [item.preds for item in results] == [[2], [0]]
    np.testing.assert_allclose(results[0].proba, [[1 / 6, 2 / 6, 3 / 6]])
    for item in results:
        np.testing.assert_allclose(np.sum(item.proba, axis=1), [1.0])


def test_postprocessing_numerically_stable_and_ties():
    result = PostprocessingStep.run(
        np.array([[10000.0, 10000.0, 10000.0], [-10000.0, -10001.0, -10002.0]])
    )
    assert result[0].preds == [0]
    np.testing.assert_allclose(result[0].proba, [[1 / 3] * 3])
    assert np.isfinite(result[1].proba).all()
    assert result[1].preds == [0]


@pytest.mark.parametrize("logits", [np.array([1.0, 2.0, 3.0]), np.empty((1, 0)), None])
def test_postprocessing_invalid_logits(logits):
    with pytest.raises(PostprocessingError, match="Cannot make PostProcessing") as exc:
        PostprocessingStep.run(logits)
    assert exc.value.__cause__ is not None


def test_postprocessing_empty_batch():
    assert PostprocessingStep.run(np.empty((0, 3))) == []

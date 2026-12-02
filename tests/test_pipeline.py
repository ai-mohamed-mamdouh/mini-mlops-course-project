from unittest.mock import Mock, call

import numpy as np
import pytest

from mini_mlopscourse_project.core.exceptions import PredictionError
from mini_mlopscourse_project.models.model import ONNXModel
from mini_mlopscourse_project.processors import (
    PostprocessingStep,
    PredictionStep,
    PreprocessingStep,
)
from mini_mlopscourse_project.schemas import InputSchema
from mini_mlopscourse_project.services import Pipeline


def test_pipeline_order_and_data_flow():
    first, second, third = Mock(), Mock(), Mock()
    trace = Mock()
    trace.attach_mock(first, "first")
    trace.attach_mock(second, "second")
    trace.attach_mock(third, "third")
    first.run.return_value = "normalized"
    second.run.return_value = "logits"
    third.run.return_value = "response"
    raw = InputSchema(features=[[1.0, 2.0, 3.0, 4.0]])
    assert Pipeline([first, second, third]).run(raw) == "response"
    assert trace.mock_calls == [
        call.first.run(raw),
        call.second.run("normalized"),
        call.third.run("logits"),
    ]


def test_empty_pipeline_returns_input():
    raw = InputSchema(features=[[1.0, 2.0, 3.0, 4.0]])
    assert Pipeline([]).run(raw) is raw


def test_pipeline_stops_on_error():
    first, second = Mock(), Mock()
    error = PredictionError("failed")
    first.run.side_effect = error
    with pytest.raises(PredictionError) as exc:
        Pipeline([first, second]).run(InputSchema(features=[[1.0, 2.0, 3.0, 4.0]]))
    assert exc.value is error
    second.run.assert_not_called()


def test_full_pipeline_with_mock_runtime(stats, session, features):
    mean, std = stats
    session.run.return_value = [np.array([[3.0, 1.0, 0.0], [0.0, 1.0, 3.0]])]
    pipeline = Pipeline(
        [PreprocessingStep(), PredictionStep(ONNXModel(session)), PostprocessingStep()]
    )
    result = pipeline.run(InputSchema(features=features))
    assert [value.preds for value in result] == [[0], [2]]
    sent = session.run.call_args.args[1]["features_v2"]
    np.testing.assert_allclose(
        sent, (np.asarray(features, dtype=np.float32) - mean) / std
    )
    for value in result:
        np.testing.assert_allclose(np.sum(value.proba), 1.0)

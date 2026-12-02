import numpy as np
import pytest

from mini_mlopscourse_project.core.exceptions import PredictionError
from mini_mlopscourse_project.models.model import ONNXModel
from mini_mlopscourse_project.schemas import InputSchema


def test_discovers_input_output_names(session):
    model = ONNXModel(session)
    assert model.input_name == "features_v2"
    assert model.output_name == "logits_v2"
    session.get_inputs.assert_called_once_with()
    session.get_outputs.assert_called_once_with()


def test_predict(session, features):
    model = ONNXModel(session)
    data = InputSchema(features=features[:1])
    result = model.predict(data)
    session.run.assert_called_once_with(["logits_v2"], {"features_v2": data.features})
    np.testing.assert_array_equal(result, [[4.0, 1.0, -1.0]])


def test_predict_error(session):
    error = RuntimeError("runtime failure")
    session.run.side_effect = error
    with pytest.raises(PredictionError, match="Prediction failed") as exc:
        ONNXModel(session).predict(InputSchema(features=[[1.0, 2.0, 3.0, 4.0]]))
    assert exc.value.__cause__ is error


def test_empty_outputs_wrapped(session):
    session.run.return_value = []
    with pytest.raises(PredictionError) as exc:
        ONNXModel(session).predict(InputSchema(features=[[1.0, 2.0, 3.0, 4.0]]))
    assert isinstance(exc.value.__cause__, IndexError)

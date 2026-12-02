import pytest
from pydantic import ValidationError

from mini_mlopscourse_project.schemas import InputSchema, OutputSchema


def test_input_schema_valid(features):
    assert InputSchema(features=features).model_dump() == {"features": features}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"features": None},
        {"features": [1.0, 2.0, 3.0, 4.0]},
        {"features": [["bad", 2.0, 3.0, 4.0]]},
        {"features": "abc"},
    ],
)
def test_input_schema_invalid(payload):
    with pytest.raises(ValidationError):
        InputSchema.model_validate(payload)


def test_output_schema_valid():
    value = {"preds": [2], "proba": [[0.1, 0.2, 0.7]]}
    assert OutputSchema.model_validate(value).model_dump() == value


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"preds": ["bad"], "proba": [[0.1]]},
        {"preds": [1], "proba": [0.5]},
        {"preds": [1]},
    ],
)
def test_output_schema_invalid(payload):
    with pytest.raises(ValidationError):
        OutputSchema.model_validate(payload)

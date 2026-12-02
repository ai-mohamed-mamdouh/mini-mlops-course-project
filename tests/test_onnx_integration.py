"""Exercise real ONNX Runtime using a generated model, without a registry server."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper

from mini_mlopscourse_project.models import factory, loader
from mini_mlopscourse_project.processors import (
    PostprocessingStep,
    PredictionStep,
    PreprocessingStep,
)
from mini_mlopscourse_project.schemas import InputSchema
from mini_mlopscourse_project.services import Pipeline


@pytest.fixture
def tiny_onnx(tmp_path):
    # Four inputs, three logits; dynamic batch size. Fixed weights for reproducibility.
    weights = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "weights"], ["logits"])],
        "test_iris_classifier",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 3])],
        initializer=[numpy_helper.from_array(weights, name="weights")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model)
    path = tmp_path / "test_model.onnx"
    onnx.save(model, path)
    return path, model


@pytest.mark.parametrize("source", ["local", "mlflow"])
def test_real_onnx_pipeline(source, tiny_onnx, stats, monkeypatch, features):
    path, proto = tiny_onnx
    mean, std = stats
    if source == "local":
        monkeypatch.setattr(factory.settings, "MODEL_PATH", path)
    else:
        # Only remote download is mocked; protobuf and runtime are real.
        monkeypatch.setattr(loader.mlflow.onnx, "load_model", lambda uri: proto)
    model = factory.ModelFactory.create(source)
    pipeline = Pipeline(
        [PreprocessingStep(), PredictionStep(model), PostprocessingStep()]
    )
    results = pipeline.run(InputSchema(features=features))
    expected_logits = ((np.asarray(features, dtype=np.float32) - mean) / std)[:, :3]
    exp = np.exp(expected_logits - np.max(expected_logits, axis=1, keepdims=True))
    expected_probs = exp / exp.sum(axis=1, keepdims=True)
    assert [row.preds[0] for row in results] == np.argmax(
        expected_logits, axis=1
    ).tolist()
    np.testing.assert_allclose(
        [row.proba[0] for row in results], expected_probs, rtol=1e-6
    )


def test_real_local_loader_missing_file(tmp_path):
    from mini_mlopscourse_project.core.exceptions import ModelLoadError

    with pytest.raises(ModelLoadError):
        loader.LocalModelLoader(tmp_path / "missing.onnx").load_model()

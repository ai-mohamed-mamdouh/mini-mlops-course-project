import logging
from unittest.mock import Mock

import pytest

from mini_mlopscourse_project.core.exceptions import ModelLoadError
from mini_mlopscourse_project.models import loader


def test_local_loader(monkeypatch, tmp_path, session, caplog):
    path = tmp_path / "iris.onnx"
    runtime = Mock(return_value=session)
    monkeypatch.setattr(loader.ort, "InferenceSession", runtime)
    with caplog.at_level(logging.INFO):
        assert loader.LocalModelLoader(path).load_model() is session
    runtime.assert_called_once_with(path)
    assert "Model loaded successfully" in caplog.text


def test_local_loader_failure(monkeypatch, tmp_path):
    error = FileNotFoundError("missing model")
    monkeypatch.setattr(loader.ort, "InferenceSession", Mock(side_effect=error))
    with pytest.raises(ModelLoadError, match="Cannot load model") as exc:
        loader.LocalModelLoader(tmp_path / "missing.onnx").load_model()
    assert exc.value.__cause__ is error


def test_mlflow_loader(monkeypatch, session):
    uri = "models:/iris_onnx@production"
    proto = Mock()
    proto.SerializeToString.return_value = b"onnx-model"
    download = Mock(return_value=proto)
    runtime = Mock(return_value=session)
    monkeypatch.setattr(loader.mlflow.onnx, "load_model", download)
    monkeypatch.setattr(loader.ort, "InferenceSession", runtime)
    assert loader.MLflowModelLoader(uri).load_model() is session
    download.assert_called_once_with(uri)
    proto.SerializeToString.assert_called_once_with()
    runtime.assert_called_once_with(b"onnx-model", providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("stage", ["download", "serialize", "session"])
def test_mlflow_loader_failure(monkeypatch, stage):
    error = RuntimeError(stage)
    proto = Mock()
    download = Mock(return_value=proto)
    runtime = Mock()
    target = {
        "download": download,
        "serialize": proto.SerializeToString,
        "session": runtime,
    }[stage]
    target.side_effect = error
    monkeypatch.setattr(loader.mlflow.onnx, "load_model", download)
    monkeypatch.setattr(loader.ort, "InferenceSession", runtime)
    with pytest.raises(ModelLoadError, match="Cannot load model") as exc:
        loader.MLflowModelLoader("models:/iris_onnx@production").load_model()
    assert exc.value.__cause__ is error

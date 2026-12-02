import importlib
import json

import pytest
from pydantic import ValidationError

config = importlib.import_module("mini_mlopscourse_project.config.settings")


@pytest.fixture
def sources(tmp_path, monkeypatch):
    fields = ("MODEL_SOURCE", "MODEL_PATH", "MODEL_URI", "MLFLOW_TRACKING_URI")
    for field in fields:
        monkeypatch.delenv(field, raising=False)
        monkeypatch.delenv(field.lower(), raising=False)
    json_path = tmp_path / "settings.json"
    env_path = tmp_path / ".env"
    data = {
        "MODEL_SOURCE": "mlflow",
        "MODEL_PATH": "artifacts/iris/iris.onnx",
        "MODEL_URI": "models:/iris_onnx@production",
        "MEAN_PATH": "artifacts/iris/mean.npy",
        "STD_PATH": "artifacts/iris/std.npy",
    }
    json_path.write_text(json.dumps(data))
    env_path.write_text("MLFLOW_TRACKING_URI=http://localhost:5000\n")
    monkeypatch.setitem(config.Settings.model_config, "json_file", json_path)
    monkeypatch.setitem(config.Settings.model_config, "env_file", env_path)
    return json_path, env_path, data


def test_json_and_dotenv(sources):
    value = config.Settings()
    assert value.MODEL_SOURCE == "mlflow"
    assert value.MODEL_URI == "models:/iris_onnx@production"
    assert value.MLFLOW_TRACKING_URI == "http://localhost:5000"
    assert value.MODEL_PATH == config.BASE_DIR / "artifacts/iris/iris.onnx"
    assert "MEAN_PATH" not in value.model_dump()
    assert "STD_PATH" not in value.model_dump()


def test_source_priority(sources, monkeypatch):
    _, env, _ = sources
    env.write_text("MODEL_SOURCE=local\nMLFLOW_TRACKING_URI=http://localhost:5000\n")
    assert config.Settings().MODEL_SOURCE == "local"
    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    assert config.Settings().MODEL_SOURCE == "mlflow"
    assert config.Settings(MODEL_SOURCE="local").MODEL_SOURCE == "local"


def test_absolute_model_path_unchanged(sources, tmp_path):
    path = tmp_path / "model.onnx"
    assert config.Settings(MODEL_PATH=path).MODEL_PATH == path


def test_invalid_source(sources):
    with pytest.raises(ValidationError, match="MODEL_SOURCE"):
        config.Settings(MODEL_SOURCE="s3")


@pytest.mark.parametrize(
    "field", ["MODEL_SOURCE", "MODEL_PATH", "MODEL_URI", "MLFLOW_TRACKING_URI"]
)
def test_missing_required_settings(sources, field):
    json_path, env_path, data = sources
    if field == "MLFLOW_TRACKING_URI":
        env_path.write_text("")
    else:
        data.pop(field)
        json_path.write_text(json.dumps(data))
    with pytest.raises(ValidationError) as exc:
        config.Settings()
    assert any(
        error["loc"] == (field,) and error["type"] == "missing"
        for error in exc.value.errors()
    )

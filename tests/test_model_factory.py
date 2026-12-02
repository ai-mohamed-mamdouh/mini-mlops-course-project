from unittest.mock import Mock

import pytest

from mini_mlopscourse_project.core.exceptions import ModelLoadError
from mini_mlopscourse_project.models import factory
from mini_mlopscourse_project.models.model import ONNXModel


@pytest.mark.parametrize(
    "source,setting", [("local", "MODEL_PATH"), ("mlflow", "MODEL_URI")]
)
def test_factory_selects_correct_loader(monkeypatch, session, source, setting):
    local, remote = Mock(), Mock()
    local.return_value.load_model.return_value = session
    remote.return_value.load_model.return_value = session
    monkeypatch.setattr(factory, "LocalModelLoader", local)
    monkeypatch.setattr(factory, "MLflowModelLoader", remote)
    model = factory.ModelFactory.create(source)
    assert isinstance(model, ONNXModel)
    assert model.session is session
    chosen, unused = (local, remote) if source == "local" else (remote, local)
    chosen.assert_called_once_with(getattr(factory.settings, setting))
    chosen.return_value.load_model.assert_called_once_with()
    unused.assert_not_called()


@pytest.mark.parametrize("source", ["s3", "", "MLFLOW"])
def test_factory_rejects_unknown_source(source):
    with pytest.raises(ValueError, match="Unsupported model source"):
        factory.ModelFactory.create(source)


def test_factory_propagates_load_error(monkeypatch):
    fake = Mock()
    error = ModelLoadError("offline")
    fake.return_value.load_model.side_effect = error
    monkeypatch.setattr(factory, "MLflowModelLoader", fake)
    with pytest.raises(ModelLoadError) as exc:
        factory.ModelFactory.create("mlflow")
    assert exc.value is error

import logging
from unittest.mock import Mock

import pytest

from mini_mlopscourse_project.core import exceptions
from mini_mlopscourse_project.core import logging as app_logging


@pytest.mark.parametrize(
    "error_type",
    [
        exceptions.ModelLoadError,
        exceptions.PredictionError,
        exceptions.PreprocessingError,
        exceptions.PostprocessingError,
    ],
)
def test_exception_hierarchy(error_type):
    assert issubclass(error_type, exceptions.MLServiceError)
    with pytest.raises(exceptions.MLServiceError, match="message"):
        raise error_type("message")


def test_get_logger():
    assert app_logging.get_logger("test-logger") is logging.getLogger("test-logger")


def test_setup_logging(monkeypatch):
    configure = Mock()
    monkeypatch.setattr(app_logging.logging, "basicConfig", configure)
    app_logging.setup_logging()
    configure.assert_called_once()
    kwargs = configure.call_args.kwargs
    assert kwargs["level"] == logging.INFO
    assert "%(message)s" in kwargs["format"]
    assert isinstance(kwargs["handlers"][0], logging.StreamHandler)

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    JsonConfigSettingsSource,
    SettingsConfigDict,
)

BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application configuration."""

    MODEL_PATH: Path

    MODEL_NAME: Literal["local", "iris", "yolo", "cnn"]

    IRIS_MODEL_URI: str

    YOLO_MODEL_URI: str

    CNN_MODEL_URI: str
    CNN_CLASS_NAMES: list[str]
    CNN_OUTPUT_NAME: str
    CNN_CONFIDENCE_THRESHOLD: float = 0.5

    MLFLOW_TRACKING_URI: str

    model_config = SettingsConfigDict(
        json_file=BASE_DIR / "configs/settings.json",
        env_file=BASE_DIR / ".env",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            JsonConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    @field_validator("MODEL_PATH")
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        return BASE_DIR / value


settings = Settings()  # pyright: ignore[reportCallIssue]

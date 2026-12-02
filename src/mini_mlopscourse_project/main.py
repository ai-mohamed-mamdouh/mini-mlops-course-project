import os
from contextlib import asynccontextmanager

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI

from src.mini_mlopscourse_project import (
    ModelFactory,
    Pipeline,
    PostprocessingStep,
    PredictionError,
    PredictionStep,
    PreprocessingStep,
    iris_router,
    prediction_error_handler,
    settings,
    setup_logging,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))

    # Load model once when application starts
    model = ModelFactory.create(settings.MODEL_SOURCE)

    iris_service = Pipeline(
        [PreprocessingStep(), PredictionStep(model=model), PostprocessingStep()]
    )

    # redis_service = RedisService( RedisClient( host=os.getenv("REDIS_HOST", "redis"), port=int( os.getenv("REDIS_PORT", 6379) )) )

    # app.state.redis_service = redis_service
    app.state.iris_service = iris_service

    yield

    # Cleanup if needed
    model = None
    iris_service = None
    # app.state.redis_service = None


setup_logging()

app = FastAPI(
    title="ML Inference API",
    lifespan=lifespan,
)

app.add_exception_handler(PredictionError, prediction_error_handler)

app.include_router(iris_router)

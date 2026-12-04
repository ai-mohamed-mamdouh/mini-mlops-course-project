import os
from contextlib import asynccontextmanager

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI

from mini_mlopscourse_project import (
    IrisPostprocessingStep,
    IrisPreprocessingStep,
    ModelFactory,
    Pipeline,
    PredictionError,
    PredictionStep,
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
        [
            IrisPreprocessingStep(),
            PredictionStep(model=model),
            IrisPostprocessingStep("output"),
        ]
    )

    app.state.iris_service = iris_service

    try:
        yield
    finally:
        app.state.iris_service = None


setup_logging()

app = FastAPI(
    title="ML Inference API",
    lifespan=lifespan,
)

app.add_exception_handler(PredictionError, prediction_error_handler)

app.include_router(iris_router)

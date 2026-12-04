import os
from contextlib import asynccontextmanager

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI

from mini_mlopscourse_project import (
    CNNPostprocessingStep,
    CNNPreprocessingStep,
    IrisPostprocessingStep,
    IrisPreprocessingStep,
    ModelFactory,
    Pipeline,
    PredictionError,
    PredictionStep,
    cnn_router,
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
    iris_model = ModelFactory.create(source="iris")
    cnn_model = ModelFactory.create(source="cnn")

    iris_service = Pipeline(
        [
            IrisPreprocessingStep(),
            PredictionStep(model=iris_model),
            IrisPostprocessingStep("output"),
        ]
    )
    cnn_service = Pipeline(
        steps=[
            CNNPreprocessingStep(),
            PredictionStep(model=cnn_model),
            CNNPostprocessingStep(
                output_name=settings.CNN_OUTPUT_NAME,
                class_names=settings.CNN_CLASS_NAMES,
                confidence_threshold=settings.CNN_CONFIDENCE_THRESHOLD,
            ),
        ]
    )

    app.state.iris_service = iris_service
    app.state.cnn_service = cnn_service
    try:
        yield
    finally:
        app.state.iris_service = None
        app.state.cnn_service = None


setup_logging()

app = FastAPI(
    title="Garbage Classification API",
    lifespan=lifespan,
)

app.add_exception_handler(PredictionError, prediction_error_handler)

app.include_router(iris_router)
app.include_router(cnn_router)

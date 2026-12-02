import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from mini_mlopscourse_project.api.exception_handlers import prediction_error_handler
from mini_mlopscourse_project.api.routes import iris_router
from mini_mlopscourse_project.core.exceptions import PredictionError
from mini_mlopscourse_project.core.logging import setup_logging
from mini_mlopscourse_project.memory.cache.redis_client import RedisClient
from mini_mlopscourse_project.memory.cache.redis_service import RedisService
from mini_mlopscourse_project.models.factory import ModelFactory
from mini_mlopscourse_project.processors.postprocessor import PostprocessingStep
from mini_mlopscourse_project.processors.prediction import ModelPredictionStep
from mini_mlopscourse_project.processors.preprocessor import PreprocessingStep
from mini_mlopscourse_project.services.inference_service import IrisPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once when application starts
    model = ModelFactory.create("iris")

    iris_service = IrisPipeline(
        [
        PreprocessingStep(),
        ModelPredictionStep(iris_model=model),
        PostprocessingStep()
        ]
        )

    redis_service = RedisService( RedisClient( host=os.getenv("REDIS_HOST", "redis"), port=int( os.getenv("REDIS_PORT", 6379) )) )

    app.state.redis_service = redis_service
    app.state.iris_service = iris_service


    yield

    # Cleanup if needed
    model = None
    iris_service = None
    app.state.redis_service = None
    

setup_logging()

app = FastAPI(
    title="ML Inference API",
    lifespan=lifespan, 
    
)

app.add_exception_handler(
    PredictionError,
    prediction_error_handler
)

app.include_router(iris_router)

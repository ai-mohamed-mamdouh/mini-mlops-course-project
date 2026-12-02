import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from mini_mlopscourse_project.api.exception_handlers import prediction_error_handler
from mini_mlopscourse_project.api.routes import iris_router
from mini_mlopscourse_project.core.exceptions import PredictionError
from mini_mlopscourse_project.memory.cache.redis_client import RedisClient
from mini_mlopscourse_project.memory.cache.redis_service import RedisService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once when application starts
    model = ModelFactory.create(settings.MODEL_SOURCE)

    iris_service = IrisPipeline(
        [
        PreprocessingStep(),
        ModelPredictionStep(model=model),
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

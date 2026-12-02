from fastapi import APIRouter, Request

from mini_mlopscourse_project.schemas import InputSchema, OutputSchema

iris_router = APIRouter(prefix="/predict", tags=["Prediction"])


@iris_router.get("/")
def health():
    return "hello from iris router"


@iris_router.post("/iris/predict")
async def predict(
    input_data: InputSchema,
    request: Request,
    # x: int = Header()
) -> list[OutputSchema]:
    iris_service = request.app.state.iris_service

    result = iris_service.run(input_data=input_data)

    return result

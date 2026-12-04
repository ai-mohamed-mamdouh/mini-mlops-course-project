from fastapi import APIRouter, Request

from mini_mlopscourse_project.schemas import InputSchema, OutputSchema

iris_router = APIRouter(
    prefix="/predict/iris",
    tags=["Iris"],
)


@iris_router.post("/")
def predict(
    input_data: InputSchema,
    request: Request,
) -> list[OutputSchema]:

    iris_service = request.app.state.iris_service

    return iris_service.run(input_data=input_data)

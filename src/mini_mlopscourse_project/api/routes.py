from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from mini_mlopscourse_project.schemas.input_schema import InputSchema
from mini_mlopscourse_project.schemas.output_schema import CNNOutputSchema, OutputSchema

iris_router = APIRouter(
    prefix="/predict/iris",
    tags=["Iris"],
)
cnn_router = APIRouter(
    prefix="/predict/cnn",
    tags=["Cnn"],
)


@iris_router.post("/")
def iris_predict(
    input_data: InputSchema,
    request: Request,
) -> list[OutputSchema]:

    iris_service = request.app.state.iris_service

    return iris_service.run(input_data=input_data)


@cnn_router.post("/")
def cnn_predict(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> list[CNNOutputSchema]:

    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format",
        )

    image = file.file.read()

    if not image:
        raise HTTPException(
            status_code=400,
            detail="Empty image file",
        )

    cnn_service = request.app.state.cnn_service

    return cnn_service.run(input_data=image)

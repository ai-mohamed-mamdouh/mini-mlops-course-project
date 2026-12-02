from pydantic import BaseModel


class InputSchema(BaseModel):
    """Schema describing the normalized Iris feature matrix for inference."""

    features: list[list[float]]

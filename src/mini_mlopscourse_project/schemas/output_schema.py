
from pydantic import BaseModel


class OutputSchema(BaseModel):
    """Schema describing predicted classes and class probabilities."""

    preds: list[int]
    proba: list[list[float]]
from pydantic import BaseModel, Field


class OutputSchema(BaseModel):
    """Schema describing predicted classes and class probabilities."""

    preds: list[int]
    proba: list[list[float]]


class CNNOutputSchema(BaseModel):
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)

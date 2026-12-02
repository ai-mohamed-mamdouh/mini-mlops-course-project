from typing import Annotated

from pydantic import BaseModel, Field, FiniteFloat

IrisFeatures = Annotated[
    list[FiniteFloat],
    Field(min_length=4, max_length=4),
]


class InputSchema(BaseModel):
    """Schema for Iris model inference input."""

    features: Annotated[
        list[IrisFeatures],
        Field(min_length=1),
    ]

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: Literal["Healthy"] = Field(default="Healthy", serialization_alias="200")


@router.get("")
async def health_check() -> HealthResponse:
    return HealthResponse()

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, Field

from paper_trail.dependencies import DatabaseDep, SettingsDep
from paper_trail.healthcheck.readiness import (
    ReadinessChecker,
    ReadinessResponse,
    ReadinessSettings,
    create_readiness_checker,
    get_readiness_settings,
)

router = APIRouter(tags=["Health"])

ReadinessSettingsDep = Annotated[ReadinessSettings, Depends(get_readiness_settings)]


def get_readiness_checker(
    settings: SettingsDep,
    database: DatabaseDep,
    readiness_settings: ReadinessSettingsDep,
) -> ReadinessChecker:
    return create_readiness_checker(
        database=database,
        provider_url=str(settings.provider_url),
        provider_key=settings.provider_key.get_secret_value(),
        timeout_seconds=readiness_settings.readiness_timeout_seconds,
    )


ReadinessCheckerDep = Annotated[ReadinessChecker, Depends(get_readiness_checker)]


class HealthResponse(BaseModel):
    status: Literal["Healthy"] = Field(default="Healthy", serialization_alias="200")


@router.get("")
async def health_check() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/ready",
    summary="Check service readiness",
    responses={
        200: {"model": ReadinessResponse, "description": "Storage and model provider are reachable"},
        503: {"model": ReadinessResponse, "description": "One or more dependencies are unavailable"},
    },
)
async def readiness_check(response: Response, check_readiness: ReadinessCheckerDep) -> ReadinessResponse:
    result = await check_readiness()
    if result.status != "ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result

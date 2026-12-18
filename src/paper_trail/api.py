from fastapi import APIRouter
from starlette.responses import JSONResponse

from src.paper_trail.healthcheck.router import router as health_check_router

api_router = APIRouter(prefix="/v1", default_response_class=JSONResponse)

api_router.include_router(health_check_router, prefix="/healthcheck")

from fastapi import APIRouter
from starlette.responses import JSONResponse

from paper_trail.conversations.router import router as conversations_router
from paper_trail.healthcheck.router import router as health_check_router

api_router = APIRouter(prefix="/v1", default_response_class=JSONResponse)

api_router.include_router(health_check_router, prefix="/healthcheck")
api_router.include_router(conversations_router, prefix="/chat")

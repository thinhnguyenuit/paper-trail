from fastapi import APIRouter
from starlette.responses import JSONResponse

from paper_trail.conversations.router import router as conversations_router
from paper_trail.healthcheck.router import router as health_check_router

api_router = APIRouter(default_response_class=JSONResponse)

api_router.include_router(health_check_router, prefix="/health")
api_router.include_router(conversations_router, prefix="/v1/chat")

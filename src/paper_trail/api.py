from fastapi import APIRouter

from paper_trail.conversations.router import router as conversations_router
from paper_trail.healthcheck.router import router as health_check_router
from paper_trail.protection.router import router as protection_router

api_router = APIRouter()

api_router.include_router(health_check_router, prefix="/health")
api_router.include_router(conversations_router, prefix="/v1/chat")
api_router.include_router(protection_router, prefix="/v1/conversations")

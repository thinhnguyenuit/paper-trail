from fastapi import FastAPI

from src.paper_trail.api import api_router

api = FastAPI()

api.include_router(api_router)

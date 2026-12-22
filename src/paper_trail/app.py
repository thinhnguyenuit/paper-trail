from fastapi import FastAPI

from paper_trail.api import api_router

api = FastAPI()

api.include_router(api_router)

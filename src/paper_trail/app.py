from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from paper_trail.api import api_router
from paper_trail.integrations.llm.exceptions import LLMError, LLMTimeout, LLMUnavailable

api = FastAPI(title="Paper Trail", description="Financial document retrieval and conversational analysis.")

api.include_router(api_router)


@api.exception_handler(LLMError)
async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
    if isinstance(exc, LLMTimeout):
        return JSONResponse({"detail": "Model request timed out"}, status_code=504)
    if isinstance(exc, LLMUnavailable):
        return JSONResponse({"detail": "Model unavailable"}, status_code=503)
    return JSONResponse({"detail": "Invalid model response"}, status_code=502)

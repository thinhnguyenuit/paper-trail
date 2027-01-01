from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from paper_trail.api import api_router
from paper_trail.integrations.llm.exceptions import LLMError, LLMTimeout, LLMUnavailable
from paper_trail.observability import (
    configure_observability,
    extract_request_metadata,
    get_metrics_registry,
    log_structured_error,
    record_span_error,
)

api = FastAPI(title="Paper Trail", description="Financial document retrieval and conversational analysis.")

api.include_router(api_router)
configure_observability(api)


@api.exception_handler(LLMError)
async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
    if isinstance(exc, LLMTimeout):
        status_code, detail, error_category = 504, "Model request timed out", "llm_timeout"
    elif isinstance(exc, LLMUnavailable):
        status_code, detail, error_category = 503, "Model unavailable", "llm_unavailable"
    else:
        status_code, detail, error_category = 502, "Invalid model response", "llm_invalid_response"

    method, route = extract_request_metadata(request)
    error_type = type(exc).__name__
    get_metrics_registry().record_error(method=method, route=route, error_category=error_category)
    log_structured_error(
        event="llm_error",
        error_type=error_type,
        error_category=error_category,
        method=method,
        path=route,
        status_code=status_code,
    )
    record_span_error(error_type=error_type, status_code=status_code)
    return JSONResponse({"detail": detail}, status_code=status_code)

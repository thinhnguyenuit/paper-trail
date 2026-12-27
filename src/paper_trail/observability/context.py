import re
from contextvars import ContextVar, Token
from uuid import uuid4

REQUEST_ID_HEADER = "X-Request-ID"
MAX_REQUEST_ID_LENGTH = 64

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_request_id_var: ContextVar[str | None] = ContextVar("paper_trail_request_id", default=None)


def get_request_id() -> str | None:
    """Return the active request ID for the current execution context."""
    return _request_id_var.get()


def set_request_id(request_id: str | None) -> Token[str | None]:
    """Bind a request ID to the current execution context."""
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the previous request ID context using the token from set_request_id."""
    _request_id_var.reset(token)


def is_valid_request_id(value: str | None) -> bool:
    """Return True when a candidate inbound request ID is safe to propagate."""
    return bool(value and _REQUEST_ID_PATTERN.fullmatch(value))


def normalize_request_id(candidate: str | None) -> str:
    """Return the inbound request ID if valid, otherwise generate a new UUID4."""
    if candidate is not None and is_valid_request_id(candidate):
        return candidate
    return str(uuid4())

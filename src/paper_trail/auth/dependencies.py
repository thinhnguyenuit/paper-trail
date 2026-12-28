from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool

from paper_trail.auth.verifier import AuthenticatedUser, AuthenticationError, JWTTokenVerifier, TokenVerifier
from paper_trail.dependencies import SettingsDep

_bearer_scheme = HTTPBearer(auto_error=False)
_WWW_AUTHENTICATE_HEADERS = {"WWW-Authenticate": "Bearer"}


def get_token_verifier(settings: SettingsDep) -> TokenVerifier:
    return JWTTokenVerifier.from_settings(settings)


TokenVerifierDep = Annotated[TokenVerifier, Depends(get_token_verifier, scope="lifespan")]


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    verifier: TokenVerifierDep,
) -> AuthenticatedUser:
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials.strip():
        raise HTTPException(status_code=401, detail="Not authenticated", headers=_WWW_AUTHENTICATE_HEADERS)
    try:
        return await run_in_threadpool(verifier.verify, credentials.credentials)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication credentials",
            headers=_WWW_AUTHENTICATE_HEADERS,
        ) from exc


CurrentUserDep = Annotated[AuthenticatedUser, Depends(get_current_user)]

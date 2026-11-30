"""FastAPI dependencies: application services and the authenticated principal."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

from eip.agents.deps import Services
from eip.security.auth import InvalidTokenError, decode_access_token
from eip.security.principal import Principal
from eip.services import QueryService

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_query_service(request: Request) -> QueryService:
    return request.app.state.query_service


async def get_principal(
    token: str = Depends(oauth2_scheme), svc: Services = Depends(get_services)
) -> Principal:
    try:
        return decode_access_token(token, svc.settings)
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

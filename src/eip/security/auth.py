"""OAuth2 password flow + JWT bearer tokens.

Tokens carry the tenant, roles and ABAC attributes so every downstream component
(retrieval filters, SQL agent, MCP tools) can make authorisation decisions without
another database round-trip.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt

from eip.config import Settings
from eip.security.principal import Clearance, Principal


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


def create_access_token(principal: Principal, settings: Settings) -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": principal.user_id,
        "tid": principal.tenant_id,
        "roles": principal.roles,
        "dept": principal.department,
        "clr": int(principal.clearance),
        "attrs": principal.attributes,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=settings.access_token_ttl_minutes),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), settings.jwt_algorithm)


class InvalidTokenError(Exception):
    pass


def decode_access_token(token: str, settings: Settings) -> Principal:
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "sub", "tid", "iss", "aud"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(str(exc)) from exc
    return Principal(
        user_id=claims["sub"],
        tenant_id=claims["tid"],
        roles=list(claims.get("roles", [])),
        department=claims.get("dept"),
        clearance=Clearance(int(claims.get("clr", Clearance.INTERNAL))),
        attributes=dict(claims.get("attrs", {})),
    )

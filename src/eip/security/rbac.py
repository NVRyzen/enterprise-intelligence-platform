"""Role-based access control: roles map to coarse-grained permissions."""

from __future__ import annotations

from enum import StrEnum

from fastapi import HTTPException, status

from eip.security.principal import Principal


class Permission(StrEnum):
    QUERY = "query"
    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_WRITE = "documents:write"
    DOCUMENTS_DELETE = "documents:delete"
    SQL_QUERY = "sql:query"
    SQL_SENSITIVE = "sql:sensitive"
    RESEARCH_WEB = "research:web"
    TOOLS_EXTERNAL = "tools:external"
    PII_VIEW = "pii:view"
    APPROVALS_REVIEW = "approvals:review"
    AUDIT_READ = "audit:read"
    USAGE_READ = "usage:read"
    ADMIN = "admin"


ROLE_PERMISSIONS: dict[str, set[Permission]] = {
    "viewer": {Permission.QUERY, Permission.DOCUMENTS_READ},
    "analyst": {
        Permission.QUERY,
        Permission.DOCUMENTS_READ,
        Permission.SQL_QUERY,
        Permission.RESEARCH_WEB,
        Permission.TOOLS_EXTERNAL,
    },
    "editor": {
        Permission.QUERY,
        Permission.DOCUMENTS_READ,
        Permission.DOCUMENTS_WRITE,
    },
    "compliance": {
        Permission.QUERY,
        Permission.DOCUMENTS_READ,
        Permission.AUDIT_READ,
        Permission.APPROVALS_REVIEW,
        Permission.PII_VIEW,
        Permission.USAGE_READ,
    },
    "admin": set(Permission),
}


def permissions_for(principal: Principal) -> set[Permission]:
    perms: set[Permission] = set()
    for role in principal.roles:
        perms |= ROLE_PERMISSIONS.get(role, set())
    return perms


def has_permission(principal: Principal, permission: Permission) -> bool:
    perms = permissions_for(principal)
    return Permission.ADMIN in perms or permission in perms


def require(principal: Principal, permission: Permission) -> None:
    if not has_permission(principal, permission):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Missing permission: {permission.value}",
        )

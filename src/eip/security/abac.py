"""Attribute-based, document-level access control.

A principal may read a document only if **all** of the following hold:

1. Same tenant (hard tenant isolation; checked first and never bypassed).
2. Document is ``active`` in its lifecycle.
3. Principal clearance >= document classification.
4. For CONFIDENTIAL+ documents with a department, the principal's department matches
   (admins and compliance are exempt).
5. If the document restricts ``allowed_roles``, the principal holds one of them.

The same predicate is applied as a *pre-filter* inside retrieval, so unauthorised
chunks are never scored, ranked, or shown to the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from eip.security.principal import Clearance, Principal

_DEPARTMENT_EXEMPT_ROLES = {"admin", "compliance"}


@dataclass(frozen=True)
class DocumentACL:
    tenant_id: str
    classification: Clearance = Clearance.INTERNAL
    department: str | None = None
    allowed_roles: frozenset[str] = field(default_factory=frozenset)
    status: str = "active"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def evaluate(principal: Principal, acl: DocumentACL) -> Decision:
    if principal.tenant_id != acl.tenant_id:
        return Decision(False, "tenant_mismatch")
    if acl.status != "active":
        return Decision(False, f"document_{acl.status}")
    if principal.clearance < acl.classification:
        return Decision(False, "insufficient_clearance")
    exempt = bool(_DEPARTMENT_EXEMPT_ROLES & set(principal.roles))
    if (
        acl.classification >= Clearance.CONFIDENTIAL
        and acl.department
        and not exempt
        and principal.department != acl.department
    ):
        return Decision(False, "department_mismatch")
    if acl.allowed_roles and not (acl.allowed_roles & set(principal.roles)) and not exempt:
        return Decision(False, "role_not_allowed")
    return Decision(True, "allowed")


def can_read(principal: Principal, acl: DocumentACL) -> bool:
    return evaluate(principal, acl).allowed

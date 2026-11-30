"""Tamper-evident audit logging.

Each entry stores ``hash = sha256(prev_hash || canonical(entry))`` per tenant, so any
edit or deletion of a historical row breaks the chain and is detected by ``verify_chain``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from eip.storage.models import AuditLog

GENESIS = "0" * 64


def _digest(
    prev_hash: str,
    tenant_id: str,
    actor: str,
    action: str,
    resource: str | None,
    details: dict,
    created_at: datetime,
) -> str:
    payload = json.dumps(
        {
            "tenant_id": tenant_id,
            "actor": actor,
            "action": action,
            "resource": resource,
            "details": details,
            "created_at": created_at.replace(tzinfo=None).isoformat(),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256((prev_hash + payload).encode()).hexdigest()


async def record(
    session: AsyncSession,
    *,
    tenant_id: str,
    actor: str,
    action: str,
    resource: str | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    details = details or {}
    last = (
        await session.execute(
            select(AuditLog.hash)
            .where(AuditLog.tenant_id == tenant_id)
            .order_by(AuditLog.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    prev = last or GENESIS
    created_at = datetime.now(UTC)
    entry = AuditLog(
        tenant_id=tenant_id,
        actor=actor,
        action=action,
        resource=resource,
        details=details,
        created_at=created_at,
        prev_hash=prev,
        hash=_digest(prev, tenant_id, actor, action, resource, details, created_at),
    )
    session.add(entry)
    await session.flush()
    return entry


async def verify_chain(session: AsyncSession, tenant_id: str) -> tuple[bool, int | None]:
    """Return (ok, first_bad_id)."""
    rows = (
        await session.execute(
            select(AuditLog).where(AuditLog.tenant_id == tenant_id).order_by(AuditLog.id)
        )
    ).scalars()
    prev = GENESIS
    for row in rows:
        expected = _digest(
            prev, row.tenant_id, row.actor, row.action, row.resource, row.details, row.created_at
        )
        if row.prev_hash != prev or row.hash != expected:
            return False, row.id
        prev = row.hash
    return True, None

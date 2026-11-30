"""Auditable document lifecycle management.

    pending -> processing -> active <-> archived -> deleted
                         \\-> failed -> deleted

* ``archived`` documents stay stored but are excluded from retrieval.
* ``deleted`` purges chunks (text + embeddings) from the DB and the search index; the
  document row is kept as a tombstone so the audit trail stays resolvable.
* ``enforce_retention`` deletes documents whose ``retention_until`` has passed.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import delete, select

from eip.governance import audit
from eip.retrieval.index import SearchIndex
from eip.storage.db import Database
from eip.storage.models import Chunk, Document

TRANSITIONS: dict[str, set[str]] = {
    "pending": {"processing", "failed", "deleted"},
    "processing": {"active", "failed"},
    "active": {"archived", "deleted"},
    "archived": {"active", "deleted"},
    "failed": {"deleted"},
    "deleted": set(),
}


class InvalidTransition(ValueError):
    pass


class NotFound(LookupError):
    pass


async def transition(
    db: Database,
    index: SearchIndex,
    *,
    tenant_id: str,
    document_id: str,
    target: str,
    actor: str,
    reason: str | None = None,
) -> Document:
    async with db.session() as s:
        doc = await s.get(Document, document_id)
        if doc is None or doc.tenant_id != tenant_id:
            raise NotFound(document_id)
        if target not in TRANSITIONS.get(doc.status, set()):
            raise InvalidTransition(f"{doc.status} -> {target} is not allowed")
        previous = doc.status
        doc.status = target
        if target == "deleted":
            await s.execute(delete(Chunk).where(Chunk.document_id == doc.id))
        await audit.record(
            s,
            tenant_id=tenant_id,
            actor=actor,
            action=f"document.{target}",
            resource=doc.id,
            details={"from": previous, "reason": reason},
        )

    if target == "deleted":
        await index.remove_document(tenant_id, document_id)
    else:
        await index.set_status(tenant_id, document_id, target)
    return doc


async def enforce_retention(db: Database, index: SearchIndex, now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    async with db.session() as s:
        expired = (
            await s.execute(
                select(Document.id, Document.tenant_id, Document.retention_until).where(
                    Document.retention_until.is_not(None),
                    Document.status.in_(["active", "archived", "failed"]),
                )
            )
        ).all()
    purged = 0
    for doc_id, tenant_id, until in expired:
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
        if until <= now:
            await transition(
                db,
                index,
                tenant_id=tenant_id,
                document_id=doc_id,
                target="deleted",
                actor="system:retention",
                reason="retention_expired",
            )
            purged += 1
    return purged

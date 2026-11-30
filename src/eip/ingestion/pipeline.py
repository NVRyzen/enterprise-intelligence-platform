"""Asynchronous document ingestion.

``submit`` validates and registers the document (status ``pending``) and returns
immediately; background workers then run:

    load -> PII scan/redact -> semantic chunk -> injection scan -> embed
         -> encrypt + persist chunks -> index -> status ``active``

``ingest_sync`` runs the same pipeline inline (seeding, tests, CLI).
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from eip.config import Settings
from eip.governance import audit
from eip.ingestion.chunking import SemanticChunker, contextualize
from eip.ingestion.loaders import load_text, mime_for
from eip.observability.tracing import log, span
from eip.retrieval.embeddings import Embedder
from eip.retrieval.index import IndexedChunk, SearchIndex
from eip.security import injection, pii
from eip.security.abac import DocumentACL
from eip.security.crypto import FieldCipher
from eip.security.principal import Clearance, Principal
from eip.storage.db import Database
from eip.storage.models import Chunk, Document


class DuplicateDocumentError(ValueError):
    def __init__(self, existing_id: str) -> None:
        super().__init__(f"Identical document already ingested: {existing_id}")
        self.existing_id = existing_id


@dataclass
class IngestRequest:
    filename: str
    data: bytes
    title: str | None = None
    classification: Clearance = Clearance.INTERNAL
    department: str | None = None
    allowed_roles: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    retention_days: int | None = None
    replaces_document_id: str | None = None


@dataclass
class _Job:
    document_id: str
    tenant_id: str
    actor: str
    request: IngestRequest


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        index: SearchIndex,
        embedder: Embedder,
        cipher: FieldCipher,
        workers: int = 2,
    ) -> None:
        self.settings = settings
        self.db = db
        self.index = index
        self.embedder = embedder
        self.cipher = cipher
        self.chunker = SemanticChunker(
            embedder,
            max_words=settings.chunk_max_words,
            min_words=settings.chunk_min_words,
            breakpoint_percentile=settings.chunk_breakpoint_percentile,
        )
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._n_workers = workers
        self._workers: list[asyncio.Task] = []
        # Callbacks fired with the tenant id whenever a tenant's corpus changes
        # (e.g. semantic-cache invalidation).
        self.on_change: list[Callable[[str], None]] = []

    # ----------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        self._workers = [asyncio.create_task(self._worker(i)) for i in range(self._n_workers)]

    async def stop(self) -> None:
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)

    async def drain(self) -> None:
        await self._queue.join()

    # ----------------------------------------------------------------- API
    async def submit(self, principal: Principal, req: IngestRequest) -> str:
        doc_id = await self._register(principal, req)
        await self._queue.put(_Job(doc_id, principal.tenant_id, principal.user_id, req))
        return doc_id

    async def ingest_sync(self, principal: Principal, req: IngestRequest) -> str:
        doc_id = await self._register(principal, req)
        await self._process(_Job(doc_id, principal.tenant_id, principal.user_id, req))
        return doc_id

    # ----------------------------------------------------------------- internals
    async def _register(self, principal: Principal, req: IngestRequest) -> str:
        content_hash = hashlib.sha256(req.data).hexdigest()
        async with self.db.session() as s:
            existing = (
                await s.execute(
                    select(Document.id).where(
                        Document.tenant_id == principal.tenant_id,
                        Document.content_hash == content_hash,
                        Document.status.in_(["pending", "processing", "active"]),
                    )
                )
            ).scalar_one_or_none()
            if existing:
                raise DuplicateDocumentError(existing)

            version = 1
            if req.replaces_document_id:
                prev = await s.get(Document, req.replaces_document_id)
                if prev is None or prev.tenant_id != principal.tenant_id:
                    raise ValueError("replaces_document_id not found")
                version = prev.version + 1

            doc = Document(
                tenant_id=principal.tenant_id,
                title=req.title or req.filename,
                source=req.filename,
                mime_type=mime_for(req.filename),
                classification=int(req.classification),
                department=req.department,
                allowed_roles=req.allowed_roles,
                tags=req.tags,
                owner_id=principal.user_id,
                status="pending",
                version=version,
                content_hash=content_hash,
                retention_until=(
                    datetime.now(UTC) + timedelta(days=req.retention_days)
                    if req.retention_days
                    else None
                ),
            )
            s.add(doc)
            await s.flush()
            await audit.record(
                s,
                tenant_id=principal.tenant_id,
                actor=principal.user_id,
                action="document.submitted",
                resource=doc.id,
                details={
                    "title": doc.title,
                    "version": version,
                    "classification": doc.classification,
                },
            )
            return doc.id

    async def _worker(self, n: int) -> None:
        while True:
            job = await self._queue.get()
            try:
                await self._process(job)
            except Exception as exc:  # already recorded on the document; keep worker alive
                log.error("ingestion_worker_error", worker=n, error=str(exc))
            finally:
                self._queue.task_done()

    async def _set_status(self, doc_id: str, status: str, error: str | None = None) -> None:
        async with self.db.session() as s:
            doc = await s.get(Document, doc_id)
            if doc:
                doc.status = status
                doc.error = error

    async def _process(self, job: _Job) -> None:
        req = job.request
        with span("ingestion", tenant=job.tenant_id, document=job.document_id):
            await self._set_status(job.document_id, "processing")
            try:
                raw_text = load_text(req.filename, req.data)
                if not raw_text.strip():
                    raise ValueError("Document contains no extractable text")

                pii_matches = pii.detect(raw_text)
                text = (
                    pii.redact(raw_text, pii_matches)
                    if self.settings.redact_pii_on_ingest and pii_matches
                    else raw_text
                )

                pieces = await self.chunker.chunk(text)
                title = req.title or req.filename
                ctx_texts = [contextualize(title, p.section, p.text) for p in pieces]
                vectors = await self.embedder.embed_passages(ctx_texts)
                scans = [injection.scan(p.text) for p in pieces]

                acl = DocumentACL(
                    tenant_id=job.tenant_id,
                    classification=req.classification,
                    department=req.department,
                    allowed_roles=frozenset(req.allowed_roles),
                    status="active",
                )
                indexed: list[IndexedChunk] = []
                async with self.db.session() as s:
                    doc = await s.get(Document, job.document_id)
                    for piece, ctx, vec, sc in zip(pieces, ctx_texts, vectors, scans, strict=True):
                        row = Chunk(
                            document_id=doc.id,
                            tenant_id=job.tenant_id,
                            ordinal=piece.ordinal,
                            text_encrypted=self.cipher.encrypt(piece.text),
                            embedding=vec.astype("float32").tobytes(),
                            section=piece.section,
                            injection_score=sc.score,
                        )
                        s.add(row)
                        await s.flush()
                        indexed.append(
                            IndexedChunk(
                                chunk_id=row.id,
                                document_id=doc.id,
                                tenant_id=job.tenant_id,
                                title=title,
                                text=ctx,
                                ordinal=piece.ordinal,
                                acl=acl,
                                section=piece.section,
                                tags=tuple(req.tags),
                                source=req.filename,
                                injection_score=sc.score,
                            )
                        )
                    doc.status = "active"
                    doc.pii_summary = pii.summarize(pii_matches)
                    doc.injection_flags = sum(1 for sc in scans if sc.flagged)

                    if req.replaces_document_id:
                        prev = await s.get(Document, req.replaces_document_id)
                        if prev:
                            prev.status = "archived"
                    await audit.record(
                        s,
                        tenant_id=job.tenant_id,
                        actor=job.actor,
                        action="document.ingested",
                        resource=doc.id,
                        details={
                            "chunks": len(pieces),
                            "pii": doc.pii_summary,
                            "pii_redacted": bool(pii_matches)
                            and self.settings.redact_pii_on_ingest,
                            "injection_flagged_chunks": doc.injection_flags,
                        },
                    )

                await self.index.add(job.tenant_id, indexed, vectors)
                if req.replaces_document_id:
                    await self.index.set_status(job.tenant_id, req.replaces_document_id, "archived")
                for callback in self.on_change:
                    callback(job.tenant_id)
                log.info("document_ingested", document=job.document_id, chunks=len(indexed))
            except Exception as exc:
                await self._set_status(job.document_id, "failed", str(exc)[:2000])
                async with self.db.session() as s:
                    await audit.record(
                        s,
                        tenant_id=job.tenant_id,
                        actor=job.actor,
                        action="document.failed",
                        resource=job.document_id,
                        details={"error": str(exc)[:500]},
                    )
                raise


async def rehydrate_index(db: Database, index: SearchIndex, cipher: FieldCipher) -> int:
    """Rebuild the in-memory index from encrypted chunks in the database."""
    import numpy as np

    count = 0
    async with db.session() as s:
        docs = (
            (await s.execute(select(Document).where(Document.status.in_(["active", "archived"]))))
            .scalars()
            .all()
        )
        for doc in docs:
            rows = (
                (
                    await s.execute(
                        select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.ordinal)
                    )
                )
                .scalars()
                .all()
            )
            if not rows:
                continue
            acl = DocumentACL(
                tenant_id=doc.tenant_id,
                classification=Clearance(doc.classification),
                department=doc.department,
                allowed_roles=frozenset(doc.allowed_roles or []),
                status=doc.status,
            )
            chunks, vecs = [], []
            for r in rows:
                text = cipher.decrypt(r.text_encrypted)
                chunks.append(
                    IndexedChunk(
                        chunk_id=r.id,
                        document_id=doc.id,
                        tenant_id=doc.tenant_id,
                        title=doc.title,
                        text=contextualize(doc.title, r.section, text),
                        ordinal=r.ordinal,
                        acl=acl,
                        section=r.section,
                        tags=tuple(doc.tags or []),
                        source=doc.source,
                        injection_score=r.injection_score,
                    )
                )
                vecs.append(np.frombuffer(r.embedding, dtype=np.float32))
            await index.add(doc.tenant_id, chunks, np.vstack(vecs))
            count += len(chunks)
    return count

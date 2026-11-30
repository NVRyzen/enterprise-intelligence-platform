"""HTTP API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import PurePath
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from eip.agents.deps import Services
from eip.api.deps import get_principal, get_query_service, get_services
from eip.governance import audit, lifecycle
from eip.ingestion.loaders import SUPPORTED, UnsupportedFileType
from eip.ingestion.pipeline import DuplicateDocumentError, IngestRequest
from eip.security.abac import DocumentACL, can_read
from eip.security.auth import create_access_token, verify_password
from eip.security.principal import Clearance, Principal
from eip.security.rbac import Permission, permissions_for, require
from eip.services import QueryService
from eip.storage.models import AuditLog, Document, UsageRecord, User

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

router = APIRouter()


# ----------------------------------------------------------------------------- auth
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


@router.post("/auth/token", response_model=TokenResponse, tags=["auth"])
async def login(
    form: OAuth2PasswordRequestForm = Depends(), svc: Services = Depends(get_services)
) -> TokenResponse:
    async with svc.db.session() as s:
        user = (
            await s.execute(select(User).where(User.username == form.username))
        ).scalar_one_or_none()
        if (
            user is None
            or not user.active
            or not verify_password(form.password, user.password_hash)
        ):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect username or password")
        principal = Principal(
            user_id=user.id,
            tenant_id=user.tenant_id,
            roles=list(user.roles),
            department=user.department,
            clearance=Clearance(user.clearance),
            attributes=dict(user.attributes or {}),
        )
        await audit.record(s, tenant_id=user.tenant_id, actor=user.id, action="auth.login")
    return TokenResponse(
        access_token=create_access_token(principal, svc.settings),
        expires_in=svc.settings.access_token_ttl_minutes * 60,
    )


@router.get("/auth/me", tags=["auth"])
async def me(p: Principal = Depends(get_principal)) -> dict[str, Any]:
    return {**p.model_dump(mode="json"), "permissions": sorted(x.value for x in permissions_for(p))}


# ----------------------------------------------------------------------------- documents
def _acl(d: Document) -> DocumentACL:
    return DocumentACL(
        tenant_id=d.tenant_id,
        classification=Clearance(d.classification),
        department=d.department,
        allowed_roles=frozenset(d.allowed_roles or []),
        status="active",
    )


def _doc_view(d: Document) -> dict[str, Any]:
    return {
        "id": d.id,
        "title": d.title,
        "source": d.source,
        "status": d.status,
        "version": d.version,
        "classification": Clearance(d.classification).name.lower(),
        "department": d.department,
        "allowed_roles": d.allowed_roles,
        "tags": d.tags,
        "pii_detected": d.pii_summary,
        "injection_flagged_chunks": d.injection_flags,
        "error": d.error,
        "retention_until": d.retention_until,
        "created_at": d.created_at,
        "updated_at": d.updated_at,
    }


@router.post("/documents", status_code=status.HTTP_202_ACCEPTED, tags=["documents"])
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(None),
    classification: str = Form("internal"),
    department: str | None = Form(None),
    allowed_roles: str = Form("", description="Comma-separated roles"),
    tags: str = Form("", description="Comma-separated tags"),
    retention_days: int | None = Form(None),
    replaces_document_id: str | None = Form(None),
    p: Principal = Depends(get_principal),
    svc: Services = Depends(get_services),
) -> dict[str, Any]:
    require(p, Permission.DOCUMENTS_WRITE)
    try:
        level = Clearance.parse(classification)
    except KeyError as exc:
        raise HTTPException(
            422, "classification must be public|internal|confidential|restricted"
        ) from exc
    if level > p.clearance:
        raise HTTPException(403, "Cannot upload a document above your own clearance")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large")
    req = IngestRequest(
        filename=file.filename or "upload.txt",
        data=data,
        title=title,
        classification=level,
        department=department,
        allowed_roles=[r.strip() for r in allowed_roles.split(",") if r.strip()],
        tags=[t.strip() for t in tags.split(",") if t.strip()],
        retention_days=retention_days,
        replaces_document_id=replaces_document_id,
    )
    try:
        if PurePath(req.filename).suffix.lower() not in SUPPORTED:
            raise UnsupportedFileType(PurePath(req.filename).suffix)
        doc_id = await svc.ingestion.submit(p, req)
    except DuplicateDocumentError as exc:
        raise HTTPException(409, {"message": str(exc), "existing_id": exc.existing_id}) from exc
    except UnsupportedFileType as exc:
        raise HTTPException(415, f"Unsupported file type {exc}") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"document_id": doc_id, "status": "pending"}


@router.get("/documents", tags=["documents"])
async def list_documents(
    status_filter: str | None = None,
    p: Principal = Depends(get_principal),
    svc: Services = Depends(get_services),
) -> list[dict[str, Any]]:
    require(p, Permission.DOCUMENTS_READ)
    async with svc.db.session() as s:
        q = select(Document).where(Document.tenant_id == p.tenant_id, Document.status != "deleted")
        if status_filter:
            q = q.where(Document.status == status_filter)
        docs = (await s.execute(q.order_by(Document.created_at.desc()))).scalars().all()
    return [_doc_view(d) for d in docs if can_read(p, _acl(d))]


async def _get_doc(svc: Services, p: Principal, doc_id: str) -> Document:
    async with svc.db.session() as s:
        d = await s.get(Document, doc_id)
    if d is None or d.tenant_id != p.tenant_id or not can_read(p, _acl(d)):
        raise HTTPException(404, "Document not found")
    return d


@router.get("/documents/{doc_id}", tags=["documents"])
async def get_document(
    doc_id: str, p: Principal = Depends(get_principal), svc: Services = Depends(get_services)
) -> dict[str, Any]:
    require(p, Permission.DOCUMENTS_READ)
    return _doc_view(await _get_doc(svc, p, doc_id))


class LifecycleAction(BaseModel):
    reason: str | None = None


async def _transition(
    svc: Services, p: Principal, doc_id: str, target: str, reason: str | None
) -> dict:
    d = await _get_doc(svc, p, doc_id)
    if d.owner_id != p.user_id and "admin" not in p.roles:
        raise HTTPException(403, "Only the owner or an admin can change this document's lifecycle")
    try:
        doc = await lifecycle.transition(
            svc.db,
            svc.index,
            tenant_id=p.tenant_id,
            document_id=doc_id,
            target=target,
            actor=p.user_id,
            reason=reason,
        )
    except lifecycle.InvalidTransition as exc:
        raise HTTPException(409, str(exc)) from exc
    svc.cache.invalidate_tenant(p.tenant_id)
    return {"document_id": doc.id, "status": doc.status}


@router.post("/documents/{doc_id}/archive", tags=["documents"])
async def archive_document(
    doc_id: str,
    body: LifecycleAction | None = None,
    p: Principal = Depends(get_principal),
    svc: Services = Depends(get_services),
):
    require(p, Permission.DOCUMENTS_WRITE)
    return await _transition(svc, p, doc_id, "archived", body.reason if body else None)


@router.post("/documents/{doc_id}/restore", tags=["documents"])
async def restore_document(
    doc_id: str,
    body: LifecycleAction | None = None,
    p: Principal = Depends(get_principal),
    svc: Services = Depends(get_services),
):
    require(p, Permission.DOCUMENTS_WRITE)
    return await _transition(svc, p, doc_id, "active", body.reason if body else None)


@router.delete("/documents/{doc_id}", tags=["documents"])
async def delete_document(
    doc_id: str,
    reason: str | None = None,
    p: Principal = Depends(get_principal),
    svc: Services = Depends(get_services),
):
    require(p, Permission.DOCUMENTS_DELETE)
    return await _transition(svc, p, doc_id, "deleted", reason)


# ----------------------------------------------------------------------------- query
class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional metadata filters: document_ids, tags_any, departments, title_contains",
    )
    use_cache: bool = True


@router.post("/query", tags=["query"])
async def query(
    body: QueryRequest,
    p: Principal = Depends(get_principal),
    qs: QueryService = Depends(get_query_service),
) -> dict[str, Any]:
    require(p, Permission.QUERY)
    limit = qs.svc.settings.daily_query_limit_per_user
    if limit:
        midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        async with qs.svc.db.session() as s:
            used = (
                await s.execute(
                    select(func.count()).where(
                        AuditLog.tenant_id == p.tenant_id,
                        AuditLog.actor == p.user_id,
                        AuditLog.action == "query",
                        AuditLog.created_at >= midnight,
                    )
                )
            ).scalar_one()
        if used >= limit:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Daily limit of {limit} questions reached; try again tomorrow (UTC).",
            )
    allowed = {"document_ids", "tags_any", "departments", "title_contains"}
    if body.filters and set(body.filters) - allowed:
        raise HTTPException(422, f"Unknown filters: {sorted(set(body.filters) - allowed)}")
    return await qs.ask(p, body.query, body.filters, body.use_cache)


@router.get("/query/{request_id}", tags=["query"])
async def query_result(
    request_id: str,
    p: Principal = Depends(get_principal),
    qs: QueryService = Depends(get_query_service),
) -> dict[str, Any]:
    result = await qs.get_result(p, request_id)
    if result is None:
        raise HTTPException(404, "Unknown request")
    return result


# ----------------------------------------------------------------------------- approvals
class Decision(BaseModel):
    approved: bool
    comment: str | None = None
    edited_answer: str | None = None


@router.get("/approvals", tags=["approvals"])
async def list_approvals(
    p: Principal = Depends(get_principal), qs: QueryService = Depends(get_query_service)
) -> list[dict[str, Any]]:
    require(p, Permission.APPROVALS_REVIEW)
    return [
        {
            "id": a.id,
            "type": a.reason,
            "requested_by": a.requested_by,
            "request_id": a.thread_id,
            "created_at": a.created_at,
            "payload": a.payload,
        }
        for a in await qs.pending_approvals(p)
    ]


@router.post("/approvals/{approval_id}/decision", tags=["approvals"])
async def decide(
    approval_id: str,
    body: Decision,
    p: Principal = Depends(get_principal),
    qs: QueryService = Depends(get_query_service),
) -> dict[str, Any]:
    require(p, Permission.APPROVALS_REVIEW)
    try:
        return await qs.resume(p, approval_id, body.approved, body.comment, body.edited_answer)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


# ----------------------------------------------------------------------------- admin
@router.get("/admin/audit", tags=["admin"])
async def audit_log(
    limit: int = 100,
    action: str | None = None,
    p: Principal = Depends(get_principal),
    svc: Services = Depends(get_services),
) -> list[dict[str, Any]]:
    require(p, Permission.AUDIT_READ)
    async with svc.db.session() as s:
        q = select(AuditLog).where(AuditLog.tenant_id == p.tenant_id)
        if action:
            q = q.where(AuditLog.action == action)
        rows = (await s.execute(q.order_by(AuditLog.id.desc()).limit(min(limit, 1000)))).scalars()
        return [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "resource": r.resource,
                "details": r.details,
                "created_at": r.created_at,
                "hash": r.hash,
            }
            for r in rows
        ]


@router.get("/admin/audit/verify", tags=["admin"])
async def audit_verify(
    p: Principal = Depends(get_principal), svc: Services = Depends(get_services)
):
    require(p, Permission.AUDIT_READ)
    async with svc.db.session() as s:
        ok, bad = await audit.verify_chain(s, p.tenant_id)
    return {"intact": ok, "first_tampered_id": bad}


@router.get("/admin/usage", tags=["admin"])
async def usage(p: Principal = Depends(get_principal), svc: Services = Depends(get_services)):
    require(p, Permission.USAGE_READ)
    async with svc.db.session() as s:
        by_model = (
            await s.execute(
                select(
                    UsageRecord.model,
                    func.count(),
                    func.sum(UsageRecord.input_tokens),
                    func.sum(UsageRecord.output_tokens),
                    func.sum(UsageRecord.cache_read_tokens),
                    func.sum(UsageRecord.cost_usd),
                )
                .where(UsageRecord.tenant_id == p.tenant_id)
                .group_by(UsageRecord.model)
            )
        ).all()
        by_purpose = (
            await s.execute(
                select(UsageRecord.purpose, func.count(), func.sum(UsageRecord.cost_usd))
                .where(UsageRecord.tenant_id == p.tenant_id)
                .group_by(UsageRecord.purpose)
            )
        ).all()
        requests = (
            await s.execute(
                select(func.count(func.distinct(UsageRecord.request_id))).where(
                    UsageRecord.tenant_id == p.tenant_id
                )
            )
        ).scalar_one()
        cache_hits = (
            await s.execute(
                select(func.count()).where(
                    UsageRecord.tenant_id == p.tenant_id,
                    UsageRecord.purpose == "semantic_cache_hit",
                )
            )
        ).scalar_one()
    return {
        "requests": requests,
        "semantic_cache_hits": cache_hits,
        "by_model": [
            {
                "model": m,
                "calls": c,
                "input_tokens": i or 0,
                "output_tokens": o or 0,
                "cache_read_tokens": cr or 0,
                "cost_usd": round(cost or 0, 6),
            }
            for m, c, i, o, cr, cost in by_model
        ],
        "by_purpose": [
            {"purpose": pu, "calls": c, "cost_usd": round(cost or 0, 6)}
            for pu, c, cost in by_purpose
        ],
        "semantic_cache": svc.cache.stats(),
    }


@router.post("/admin/retention/run", tags=["admin"])
async def run_retention(
    p: Principal = Depends(get_principal), svc: Services = Depends(get_services)
):
    require(p, Permission.ADMIN)
    purged = await lifecycle.enforce_retention(svc.db, svc.index)
    if purged:
        svc.cache.invalidate_tenant(p.tenant_id)
    return {"purged": purged}


@router.get("/admin/tools", tags=["admin"])
async def tools(p: Principal = Depends(get_principal), svc: Services = Depends(get_services)):
    return [
        {
            "name": t.name,
            "source": t.source,
            "permission": t.permission.value,
            "requires_approval": t.requires_approval,
        }
        for t in svc.tools.for_principal(p, include_approval_required=True)
    ]


@router.get("/health", tags=["ops"])
async def health(svc: Services = Depends(get_services)) -> dict[str, Any]:
    st = svc.settings
    if st.llm_provider == "openai":
        models = {
            "primary": st.openai_model_primary,
            "balanced": st.openai_model_balanced,
            "fast": st.openai_model_fast,
        }
    else:
        models = {"primary": st.model_primary, "balanced": st.model_balanced, "fast": st.model_fast}
    return {
        "status": "ok",
        "llm_provider": st.llm_provider,
        "models": models,
        "web_search_enabled": st.research_web_search_enabled,
        "demo": (
            {
                "users": ["bob", "carol", "alice", "dave", "erin", "zara"],
                # The password is only revealed while it is the public dev default.
                "password": st.demo_password.get_secret_value()
                if st.demo_password_is_default
                else None,
            }
            if st.show_demo_logins
            else None
        ),
        "index": svc.index.stats(),
        "cache": svc.cache.stats(),
    }

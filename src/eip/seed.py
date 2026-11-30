"""Seed demo data: two tenants, users with different roles/clearances, sample documents,
and a per-tenant analytics database.

    python -m eip.seed           # or: eip-seed
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from sqlalchemy import select

from eip.config import Settings, get_settings
from eip.ingestion.pipeline import DuplicateDocumentError, IngestRequest
from eip.observability.tracing import log
from eip.security.auth import hash_password
from eip.security.principal import Clearance, Principal
from eip.services import build_services
from eip.storage.models import Tenant, User


def _sample_dir() -> Path:
    """Sample documents: $EIP_SAMPLE_DOCS_DIR, else ./data/sample_docs (Docker WORKDIR),
    else the repository checkout this module lives in."""
    import os

    if os.environ.get("EIP_SAMPLE_DOCS_DIR"):
        return Path(os.environ["EIP_SAMPLE_DOCS_DIR"])
    cwd = Path.cwd() / "data" / "sample_docs"
    if cwd.is_dir():
        return cwd
    return Path(__file__).resolve().parents[2] / "data" / "sample_docs"


DEMO_PASSWORD = "ChangeMe!123"  # default; override with EIP_DEMO_PASSWORD

TENANTS = [("acme", "Acme Corporation"), ("globex", "Globex Industries")]

USERS = [
    # username, tenant, roles, department, clearance
    ("alice", "acme", ["admin"], "engineering", Clearance.RESTRICTED),
    ("bob", "acme", ["analyst"], "finance", Clearance.CONFIDENTIAL),
    ("carol", "acme", ["viewer"], "engineering", Clearance.INTERNAL),
    ("dave", "acme", ["compliance"], "legal", Clearance.RESTRICTED),
    ("erin", "acme", ["editor", "analyst"], "hr", Clearance.CONFIDENTIAL),
    ("zara", "globex", ["admin"], "operations", Clearance.RESTRICTED),
]

# filename -> (tenant, classification, department, allowed_roles, tags)
DOCUMENTS = {
    "acme_security_policy.md": ("acme", Clearance.INTERNAL, None, [], ["policy", "security"]),
    "acme_incident_runbook.md": ("acme", Clearance.INTERNAL, "engineering", [], ["runbook", "sre"]),
    "acme_expense_policy.md": ("acme", Clearance.INTERNAL, "finance", [], ["policy", "finance"]),
    "acme_q3_board_report.md": (
        "acme",
        Clearance.CONFIDENTIAL,
        "finance",
        [],
        ["report", "finance"],
    ),
    "acme_compensation_bands.md": (
        "acme",
        Clearance.RESTRICTED,
        "hr",
        ["admin", "compliance"],
        ["hr"],
    ),
    "acme_product_handbook.md": ("acme", Clearance.PUBLIC, None, [], ["product"]),
    "globex_remote_work_policy.md": ("globex", Clearance.INTERNAL, None, [], ["policy"]),
}


def build_analytics_db(path: Path, tenant: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE sales (region TEXT, product TEXT, quarter TEXT, revenue_usd REAL, units INTEGER);
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, segment TEXT, region TEXT, signup_quarter TEXT);
        CREATE TABLE support_tickets (ticket_id INTEGER PRIMARY KEY, customer_id INTEGER, priority TEXT, quarter TEXT, resolution_hours REAL);
        CREATE TABLE salaries (employee TEXT, department TEXT, level TEXT, salary_usd REAL);
        """
    )
    scale = 1.0 if tenant == "acme" else 0.4
    rows = []
    for q_i, q in enumerate(["2026-Q1", "2026-Q2", "2026-Q3"]):
        for r_i, region in enumerate(["NA", "EMEA", "APAC"]):
            for p_i, product in enumerate(["Atlas", "Beacon", "Comet"]):
                revenue = round(
                    (120_000 + 40_000 * p_i + 25_000 * r_i) * (1 + 0.08 * q_i) * scale, 2
                )
                rows.append((region, product, q, revenue, int(revenue // 950)))
    conn.executemany("INSERT INTO sales VALUES (?,?,?,?,?)", rows)
    conn.executemany(
        "INSERT INTO customers VALUES (?,?,?,?,?)",
        [
            (
                i,
                f"Customer {i}",
                ["Enterprise", "Mid-Market", "SMB"][i % 3],
                ["NA", "EMEA", "APAC"][i % 3],
                ["2026-Q1", "2026-Q2", "2026-Q3"][i % 3],
            )
            for i in range(1, 61)
        ],
    )
    conn.executemany(
        "INSERT INTO support_tickets VALUES (?,?,?,?,?)",
        [
            (
                i,
                (i % 60) + 1,
                ["P1", "P2", "P3"][i % 3],
                ["2026-Q1", "2026-Q2", "2026-Q3"][i % 3],
                round(2 + (i % 7) * 3.5, 1),
            )
            for i in range(1, 181)
        ],
    )
    conn.executemany(
        "INSERT INTO salaries VALUES (?,?,?,?)",
        [
            ("E-101", "engineering", "L4", 165000),
            ("E-102", "engineering", "L5", 198000),
            ("E-201", "finance", "L4", 142000),
            ("E-301", "hr", "L3", 118000),
        ],
    )
    conn.commit()
    conn.close()


async def seed_into(svc, settings: Settings, *, verbose: bool = True) -> None:
    """Idempotently create demo tenants/users/documents and (re)build missing analytics DBs."""
    say = print if verbose else (lambda *a, **k: None)
    password = settings.demo_password.get_secret_value()
    async with svc.db.session() as s:
        for tid, name in TENANTS:
            if await s.get(Tenant, tid) is None:
                s.add(Tenant(id=tid, name=name))
        await s.flush()
        for username, tenant, roles, dept, clr in USERS:
            exists = (
                await s.execute(select(User).where(User.username == username))
            ).scalar_one_or_none()
            if exists is None:
                s.add(
                    User(
                        username=username,
                        tenant_id=tenant,
                        password_hash=hash_password(password),
                        roles=roles,
                        department=dept,
                        clearance=int(clr),
                    )
                )

    for tid, _ in TENANTS:
        path = settings.analytics_db_dir / f"{tid}.db"
        if verbose or not path.exists():
            build_analytics_db(path, tid)

    for filename, (tenant, clr, dept, roles, tags) in DOCUMENTS.items():
        path = _sample_dir() / filename
        if not path.exists():
            continue
        seeder = Principal(
            user_id="system:seed",
            tenant_id=tenant,
            roles=["admin"],
            clearance=Clearance.RESTRICTED,
        )
        title = path.stem.replace(f"{tenant}_", "").replace("_", " ").title()
        try:
            await svc.ingestion.ingest_sync(
                seeder,
                IngestRequest(
                    filename=filename,
                    data=path.read_bytes(),
                    title=title,
                    classification=clr,
                    department=dept,
                    allowed_roles=roles,
                    tags=tags,
                ),
            )
            say(f"  ingested {filename}")
        except DuplicateDocumentError:
            say(f"  skipped  {filename} (already ingested)")
    if not any((_sample_dir() / f).exists() for f in DOCUMENTS):
        log.warning("sample_docs_missing", path=str(_sample_dir()))
    shown = password if settings.demo_password_is_default else "(value of EIP_DEMO_PASSWORD)"
    say(
        f"\nSeed complete. Demo users ({', '.join(u[0] for u in USERS)}) share the password: {shown}"
    )


async def seed(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    svc = await build_services(settings, start_workers=False)
    try:
        await seed_into(svc, settings)
    finally:
        await svc.db.dispose()


def main() -> None:
    asyncio.run(seed())


if __name__ == "__main__":
    main()

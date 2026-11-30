"""HTTP API tests through FastAPI's TestClient (runs the real lifespan)."""

import time

import pytest
from fastapi.testclient import TestClient

from eip.main import create_app
from eip.retrieval.embeddings import HashEmbedder
from eip.retrieval.rerank import NoopReranker
from eip.seed import DEMO_PASSWORD, seed


@pytest.fixture
def client(settings, fake_llm):
    import asyncio

    asyncio.run(seed(settings))
    app = create_app(settings, llm=fake_llm, embedder=HashEmbedder(), reranker=NoopReranker())
    with TestClient(app) as c:
        yield c


def login(client, user):
    r = client.post("/auth/token", data={"username": user, "password": DEMO_PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_auth_required(client):
    assert client.post("/query", json={"query": "hi"}).status_code == 401
    assert (
        client.post("/auth/token", data={"username": "alice", "password": "wrong"}).status_code
        == 401
    )


def test_me_reports_permissions(client):
    me = client.get("/auth/me", headers=login(client, "bob")).json()
    assert me["tenant_id"] == "acme" and "sql:query" in me["permissions"]


def test_query_flow(client):
    r = client.post(
        "/query",
        json={"query": "What uptime SLA does Atlas offer?"},
        headers=login(client, "carol"),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and body["citations"]
    assert (
        client.get(f"/query/{body['request_id']}", headers=login(client, "carol")).json()["status"]
        == "answered"
    )
    # another user cannot read someone else's result
    assert (
        client.get(f"/query/{body['request_id']}", headers=login(client, "bob")).status_code == 404
    )


def test_upload_rbac_and_async_ingestion(client):
    files = {
        "file": ("faq.md", b"# FAQ\n\nThe cafeteria opens at 07:30 on weekdays.", "text/markdown")
    }
    assert client.post("/documents", files=files, headers=login(client, "carol")).status_code == 403
    h = login(client, "erin")
    r = client.post(
        "/documents", files=files, data={"classification": "internal", "tags": "faq"}, headers=h
    )
    assert r.status_code == 202
    doc_id = r.json()["document_id"]
    for _ in range(50):
        if client.get(f"/documents/{doc_id}", headers=h).json()["status"] == "active":
            break
        time.sleep(0.1)
    assert client.get(f"/documents/{doc_id}", headers=h).json()["status"] == "active"
    assert client.post("/documents", files=files, headers=h).status_code == 409  # duplicate
    bad = {"file": ("x.exe", b"MZ", "application/octet-stream")}
    assert client.post("/documents", files=bad, headers=h).status_code == 415
    over = client.post(
        "/documents",
        files={"file": ("s.md", b"# S\n\nsecret", "text/markdown")},
        data={"classification": "restricted"},
        headers=h,
    )
    assert over.status_code == 403  # above uploader's clearance


def test_document_listing_is_access_filtered(client):
    titles_carol = {
        d["source"] for d in client.get("/documents", headers=login(client, "carol")).json()
    }
    titles_alice = {
        d["source"] for d in client.get("/documents", headers=login(client, "alice")).json()
    }
    assert "acme_compensation_bands.md" in titles_alice
    assert "acme_compensation_bands.md" not in titles_carol
    assert not any(t.startswith("globex") for t in titles_alice)


def test_admin_endpoints_rbac(client):
    assert client.get("/admin/audit", headers=login(client, "carol")).status_code == 403
    dave = login(client, "dave")
    assert client.get("/admin/audit", headers=dave).status_code == 200
    assert client.get("/admin/audit/verify", headers=dave).json()["intact"] is True
    client.post("/query", json={"query": "What is the meal allowance?"}, headers=dave)
    usage = client.get("/admin/usage", headers=dave).json()
    assert usage["requests"] >= 1 and usage["by_model"]


def test_approval_flow_over_http(client, fake_llm):
    from eip.agents.planner import Plan

    fake_llm.plan = Plan(
        use_retrieval=False,
        use_sql=True,
        use_research=False,
        retrieval_query="",
        sql_question="salaries",
        research_question="",
        reasoning="t",
    )
    fake_llm.sql = "SELECT department, AVG(salary_usd) FROM salaries GROUP BY department"
    r = client.post(
        "/query",
        json={"query": "average salary by department", "use_cache": False},
        headers=login(client, "alice"),
    ).json()
    assert r["status"] == "pending_approval"
    dave = login(client, "dave")
    pending = client.get("/approvals", headers=dave).json()
    assert pending and pending[0]["id"] == r["approval_id"]
    d = client.post(
        f"/approvals/{r['approval_id']}/decision", json={"approved": True}, headers=dave
    )
    assert d.status_code == 200 and d.json()["status"] == "answered"
    again = client.post(
        f"/approvals/{r['approval_id']}/decision", json={"approved": True}, headers=dave
    )
    assert again.status_code == 409


def test_web_ui_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200

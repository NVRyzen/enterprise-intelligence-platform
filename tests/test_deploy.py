"""Deployment-related behaviour (Render / public demo)."""

from fastapi.testclient import TestClient

from eip.config import Settings
from eip.main import create_app
from eip.retrieval.embeddings import HashEmbedder
from eip.retrieval.rerank import NoopReranker
from eip.security.crypto import FieldCipher


def test_postgres_url_normalized():
    s = Settings(database_url="postgres://u:p@host:5432/db")
    assert s.database_url == "postgresql+asyncpg://u:p@host:5432/db"
    s = Settings(database_url="postgresql://u:p@host/db")
    assert s.database_url == "postgresql+asyncpg://u:p@host/db"


def test_platform_generated_secret_works_as_encryption_key():
    c = FieldCipher(Settings(encryption_key="Zx9-not-a-fernet-key-but-random-enough"))
    assert c.decrypt(c.encrypt("secret text")) == "secret text"


def test_seed_on_startup_and_daily_limit(settings, fake_llm):
    s = settings.model_copy(update={"seed_on_startup": True, "daily_query_limit_per_user": 2})
    app = create_app(s, llm=fake_llm, embedder=HashEmbedder(), reranker=NoopReranker())
    with TestClient(app) as client:  # no separate seed step: startup seeds the demo data
        tok = client.post("/auth/token", data={"username": "bob", "password": "ChangeMe!123"})
        assert tok.status_code == 200
        h = {"Authorization": f"Bearer {tok.json()['access_token']}"}
        assert client.get("/health").json()["index"]["acme"] > 0
        for q in ("hotel limit London?", "meal allowance?"):
            assert client.post("/query", json={"query": q}, headers=h).status_code == 200
        blocked = client.post("/query", json={"query": "third question"}, headers=h)
        assert blocked.status_code == 429 and "Daily limit" in blocked.json()["detail"]
    # Restarting with the same DB doesn't duplicate anything.
    app2 = create_app(s, llm=fake_llm, embedder=HashEmbedder(), reranker=NoopReranker())
    with TestClient(app2) as client:
        docs = client.get(
            "/documents",
            headers={
                "Authorization": "Bearer "
                + client.post(
                    "/auth/token", data={"username": "alice", "password": "ChangeMe!123"}
                ).json()["access_token"]
            },
        ).json()
        assert len(docs) == 6

from __future__ import annotations

import pytest

from eip.config import Settings
from eip.retrieval.embeddings import HashEmbedder
from eip.retrieval.rerank import NoopReranker
from eip.security.principal import Clearance, Principal
from tests.fakes import FakeLLM


@pytest.fixture(autouse=True)
def _isolate_from_local_env(tmp_path, monkeypatch):
    """Never let tests read the developer's .env or call real LLM APIs."""
    monkeypatch.chdir(tmp_path)
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "EIP_LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        env="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'eip.db'}",
        analytics_db_dir=tmp_path / "analytics",
        embedding_provider="hash",
        reranker_provider="none",
        jwt_secret="test-secret-test-secret-test-secret-123",
        semantic_cache_enabled=True,
        query_rewriting_enabled=False,
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
async def services(settings, fake_llm):
    from eip.seed import seed
    from eip.services import build_services

    await seed(settings)
    svc = await build_services(
        settings,
        llm=fake_llm,
        embedder=HashEmbedder(),
        reranker=NoopReranker(),
        start_workers=False,
    )
    yield svc
    await svc.db.dispose()


def make_principal(**kw) -> Principal:
    base = dict(
        user_id="u1",
        tenant_id="acme",
        roles=["admin"],
        department="engineering",
        clearance=Clearance.RESTRICTED,
    )
    base.update(kw)
    return Principal(**base)


@pytest.fixture
def admin() -> Principal:
    return make_principal()

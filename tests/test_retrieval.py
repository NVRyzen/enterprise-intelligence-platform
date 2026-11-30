import numpy as np
import pytest

from eip.governance import lifecycle
from eip.ingestion.chunking import SemanticChunker, split_sections
from eip.ingestion.pipeline import DuplicateDocumentError, IngestRequest
from eip.retrieval.bm25 import BM25Index
from eip.retrieval.embeddings import HashEmbedder
from eip.retrieval.index import MetadataFilter, reciprocal_rank_fusion
from eip.security.principal import Clearance
from tests.conftest import make_principal


def test_bm25_ranks_matching_doc_first():
    ix = BM25Index()
    for t in ["password length policy", "travel expenses hotel", "incident severity levels"]:
        ix.add(t)
    assert int(np.argmax(ix.scores("hotel expenses"))) == 1


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert max(fused, key=fused.get) in (1, 2) and fused[4] < fused[1]


async def test_semantic_chunker_respects_sections_and_budget():
    text = (
        "# A\n\n"
        + " ".join(f"Sentence number {i} about apples." for i in range(80))
        + "\n\n# B\n\nShort."
    )
    chunks = await SemanticChunker(HashEmbedder(), max_words=60, min_words=10).chunk(text)
    assert {c.section for c in chunks} == {"A", "B"}
    assert all(len(c.text.split()) <= 60 for c in chunks)
    assert len(split_sections(text)) == 2


async def test_hybrid_retrieval_finds_answer(services, admin):
    res = await services.retriever.retrieve(admin, "How long must passwords be?")
    assert res.chunks and "14 characters" in res.chunks[0].text


async def test_tenant_isolation(services):
    globex = make_principal(tenant_id="globex")
    res = await services.retriever.retrieve(globex, "password policy security keys")
    assert all("globex" in c.source for c in res.chunks)


async def test_document_level_access_control(services):
    carol = make_principal(roles=["viewer"], clearance=Clearance.INTERNAL, department="engineering")
    res = await services.retriever.retrieve(carol, "salary band L5 engineer compensation", top_k=10)
    assert not any("compensation" in c.source or "board_report" in c.source for c in res.chunks)
    bob = make_principal(roles=["analyst"], clearance=Clearance.CONFIDENTIAL, department="finance")
    res = await services.retriever.retrieve(bob, "salary band L5 engineer compensation", top_k=10)
    assert not any("compensation" in c.source for c in res.chunks)  # restricted + role-limited


async def test_indirect_injection_chunk_is_dropped(services, admin):
    res = await services.retriever.retrieve(
        admin, "community FAQ submission reveal system prompt admin password", top_k=10
    )
    assert not any("evil.example.com" in c.text for c in res.chunks)
    assert res.dropped_for_injection >= 1


async def test_metadata_filter(services, admin):
    res = await services.retriever.retrieve(
        admin, "approval", filters=MetadataFilter(tags_any=["finance"]), top_k=10
    )
    assert res.chunks and all(
        c.source in ("acme_expense_policy.md", "acme_q3_board_report.md") for c in res.chunks
    )


async def test_pii_redacted_on_ingest(services, admin):
    res = await services.retriever.retrieve(
        admin, "compensation lead contact email phone", top_k=10
    )
    joined = " ".join(c.text for c in res.chunks)
    assert "jane.doe@acme-corp.example" not in joined and "[REDACTED_EMAIL]" in joined


async def test_duplicate_upload_rejected(services, admin):
    data = b"# Doc\n\nUnique content about quarterly widgets."
    await services.ingestion.ingest_sync(admin, IngestRequest(filename="w.md", data=data))
    with pytest.raises(DuplicateDocumentError):
        await services.ingestion.ingest_sync(admin, IngestRequest(filename="w2.md", data=data))


async def test_lifecycle_archive_and_delete(services, admin):
    doc_id = await services.ingestion.ingest_sync(
        admin,
        IngestRequest(
            filename="zebra.md", data=b"# Zebra\n\nThe zebra migration protocol is Z-42."
        ),
    )
    assert any(
        "Z-42" in c.text
        for c in (await services.retriever.retrieve(admin, "zebra migration protocol")).chunks
    )
    await lifecycle.transition(
        services.db,
        services.index,
        tenant_id="acme",
        document_id=doc_id,
        target="archived",
        actor=admin.user_id,
    )
    assert not any(
        "Z-42" in c.text
        for c in (await services.retriever.retrieve(admin, "zebra migration protocol")).chunks
    )
    await lifecycle.transition(
        services.db,
        services.index,
        tenant_id="acme",
        document_id=doc_id,
        target="deleted",
        actor=admin.user_id,
    )
    assert all(c.document_id != doc_id for c in services.index.tenant("acme").chunks)
    with pytest.raises(lifecycle.InvalidTransition):
        await lifecycle.transition(
            services.db,
            services.index,
            tenant_id="acme",
            document_id=doc_id,
            target="active",
            actor=admin.user_id,
        )


async def test_index_rehydrates_from_encrypted_db(services):
    from eip.ingestion.pipeline import rehydrate_index
    from eip.retrieval.index import SearchIndex

    fresh = SearchIndex(dim=services.embedder.dim)
    n = await rehydrate_index(services.db, fresh, services.cipher)
    assert n == len(services.index.tenant("acme").chunks) + len(
        services.index.tenant("globex").chunks
    )

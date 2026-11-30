"""Dependency container shared by agents, the API and the MCP server."""

from __future__ import annotations

from dataclasses import dataclass

from eip.cache.semantic_cache import SemanticCache
from eip.config import Settings
from eip.ingestion.pipeline import IngestionService
from eip.llm.client import LLM
from eip.mcp_integration.registry import ToolRegistry
from eip.retrieval.embeddings import Embedder
from eip.retrieval.index import SearchIndex
from eip.retrieval.retriever import Retriever
from eip.security.crypto import FieldCipher
from eip.storage.db import Database


@dataclass
class Services:
    settings: Settings
    db: Database
    llm: LLM
    embedder: Embedder
    index: SearchIndex
    retriever: Retriever
    cipher: FieldCipher
    ingestion: IngestionService
    cache: SemanticCache
    tools: ToolRegistry

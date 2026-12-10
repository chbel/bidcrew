"""Company document search, shared by the Retriever agent and the MCP server."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Protocol

from ..config import DATA_DIR
from ..schemas import Chunk
from ..textutil import overlap
from .chunking import load_corpus
from .embeddings import Embedder
from .store import VectorStore

log = logging.getLogger(__name__)

COMPANY_DOCS = DATA_DIR / "company_docs"


class DocSearch(Protocol):
    def search(self, query: str, k: int = 4) -> list[Chunk]: ...

    def get(self, chunk_id: str) -> Chunk | None: ...


class LocalDocSearch:
    """Hybrid search: vector similarity re-ranked with keyword overlap."""

    def __init__(self, store: VectorStore, embedder: Embedder, vector_weight: float = 0.6) -> None:
        self.store = store
        self.embedder = embedder
        self.vector_weight = vector_weight

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        k = max(1, min(int(k), 20))
        candidates = self.store.search(self.embedder.embed_query(query), k * 3, self.embedder.name)
        w = self.vector_weight
        scored = [
            c.model_copy(update={"score": round(w * c.score + (1 - w) * overlap(query, c.text), 4)})
            for c in candidates
        ]
        return sorted(scored, key=lambda c: c.score, reverse=True)[:k]

    def get(self, chunk_id: str) -> Chunk | None:
        return self.store.get(chunk_id)


class McpDocSearch:
    """Same interface, but calls the company-docs MCP server (URL or in-process server)."""

    def __init__(self, target: Any) -> None:
        self.target = target

    async def _call(self, tool: str, args: dict) -> Any:
        from mcp import Client

        async with Client(self.target) as client:
            result = await client.call_tool(tool, args)
        if result.is_error:
            raise RuntimeError(f"MCP tool {tool} failed")
        if result.structured_content is not None:
            return result.structured_content.get("result", result.structured_content)
        return json.loads(result.content[0].text) if result.content else None

    def _run(self, tool: str, args: dict) -> Any:
        return asyncio.run(self._call(tool, args))

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return [Chunk(**c) for c in self._run("search_company_docs", {"query": query, "k": k}) or []]

    def get(self, chunk_id: str) -> Chunk | None:
        data = self._run("get_chunk", {"chunk_id": chunk_id})
        return Chunk(**data) if data else None


def ensure_index(store: VectorStore, embedder: Embedder, docs_dir: Path = COMPANY_DOCS) -> int:
    """Idempotently (re)index the company documents. Returns the number of chunks."""
    chunks = load_corpus(docs_dir)
    store.upsert(chunks, embedder.embed_documents([f"{c.title}. {c.text}" for c in chunks]), embedder.name)
    store.prune({c.id for c in chunks}, embedder.name)
    log.info("indexed %d chunks with %s", len(chunks), embedder.name)
    return len(chunks)

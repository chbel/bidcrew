"""Vector stores: in-memory (tests, demo) and Supabase pgvector (production)."""

from __future__ import annotations

import hashlib
from typing import Protocol

import httpx

from ..schemas import Chunk


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))  # vectors are normalised


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], embedder: str) -> None: ...

    def search(self, vector: list[float], k: int, embedder: str) -> list[Chunk]: ...

    def get(self, chunk_id: str) -> Chunk | None: ...

    def count(self, embedder: str) -> int: ...

    def prune(self, keep_ids: set[str], embedder: str) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._rows: dict[str, tuple[Chunk, list[float], str]] = {}

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], embedder: str) -> None:
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._rows[chunk.id] = (chunk, vec, embedder)

    def search(self, vector: list[float], k: int, embedder: str) -> list[Chunk]:
        scored = [
            chunk.model_copy(update={"score": _cosine(vector, vec)})
            for chunk, vec, emb in self._rows.values()
            if emb == embedder
        ]
        return sorted(scored, key=lambda c: c.score, reverse=True)[:k]

    def get(self, chunk_id: str) -> Chunk | None:
        row = self._rows.get(chunk_id)
        return row[0] if row else None

    def count(self, embedder: str) -> int:
        return sum(1 for _, _, emb in self._rows.values() if emb == embedder)

    def prune(self, keep_ids: set[str], embedder: str) -> None:
        for cid in [
            cid for cid, (_, _, emb) in self._rows.items() if emb == embedder and cid not in keep_ids
        ]:
            del self._rows[cid]


class SupabaseStore:
    """pgvector table `doc_chunks` accessed through Supabase's REST API (see supabase/schema.sql)."""

    def __init__(self, url: str, service_key: str, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(
            base_url=url.rstrip("/") + "/rest/v1",
            timeout=30,
            transport=transport,
            headers={"apikey": service_key, "Authorization": f"Bearer {service_key}"},
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], embedder: str) -> None:
        rows = [
            {
                "id": c.id,
                "doc": c.doc,
                "title": c.title,
                "content": c.text,
                "embedder": embedder,
                "embedding": _vec_literal(v),
                "content_hash": hashlib.sha256(c.text.encode("utf-8")).hexdigest(),
            }
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(rows), 100):
            resp = self._client.post(
                "/doc_chunks",
                params={"on_conflict": "id"},
                json=rows[start : start + 100],
                headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
            )
            resp.raise_for_status()

    def search(self, vector: list[float], k: int, embedder: str) -> list[Chunk]:
        resp = self._client.post(
            "/rpc/match_doc_chunks",
            json={"query_embedding": _vec_literal(vector), "match_count": k, "filter_embedder": embedder},
        )
        resp.raise_for_status()
        return [
            Chunk(
                id=r["id"],
                doc=r["doc"],
                title=r.get("title") or "",
                text=r["content"],
                score=float(r["similarity"]),
            )
            for r in resp.json()
        ]

    def get(self, chunk_id: str) -> Chunk | None:
        resp = self._client.get(
            "/doc_chunks", params={"id": f"eq.{chunk_id}", "select": "id,doc,title,content"}
        )
        resp.raise_for_status()
        rows = resp.json()
        return (
            Chunk(id=rows[0]["id"], doc=rows[0]["doc"], title=rows[0]["title"] or "", text=rows[0]["content"])
            if rows
            else None
        )

    def count(self, embedder: str) -> int:
        resp = self._client.get(
            "/doc_chunks",
            params={"select": "id", "embedder": f"eq.{embedder}", "limit": "1"},
            headers={"Prefer": "count=exact"},
        )
        resp.raise_for_status()
        total = resp.headers.get("content-range", "*/0").split("/")[-1]
        return int(total) if total.isdigit() else 0

    def prune(self, keep_ids: set[str], embedder: str) -> None:
        quoted = ",".join(f'"{cid}"' for cid in sorted(keep_ids))
        params = {"embedder": f"eq.{embedder}"}
        if quoted:
            params["id"] = f"not.in.({quoted})"
        self._client.delete("/doc_chunks", params=params).raise_for_status()

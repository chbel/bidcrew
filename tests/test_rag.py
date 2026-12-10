import json

import httpx

from bidcrew.agents.retriever import rewrite_query, run_retriever
from bidcrew.rag.chunking import chunk_markdown, load_corpus
from bidcrew.rag.embeddings import DIM, HashingEmbedder
from bidcrew.rag.search import COMPANY_DOCS, LocalDocSearch, ensure_index
from bidcrew.rag.store import InMemoryStore, SupabaseStore
from bidcrew.schemas import Chunk, Requirement

from .helpers import fake_runtime


def test_chunks_have_stable_citable_ids():
    chunks = chunk_markdown("svc", "# Service\n\n## Availability\nWe offer 99.9%.\n\n## Desk\n24/7 desk.")
    assert [c.id for c in chunks] == ["svc#c1", "svc#c2"]
    assert chunks[0].title == "Service > Availability"
    corpus = load_corpus(COMPANY_DOCS)
    assert len({c.id for c in corpus}) == len(corpus) > 20
    assert not any(c.doc == "readme" for c in corpus)


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder()
    a, b = emb.embed_query("ISO 27001 certification"), emb.embed_query("ISO 27001 certification")
    assert a == b and len(a) == DIM
    assert abs(sum(x * x for x in a) - 1) < 1e-6


def test_search_finds_the_right_company_document():
    search = LocalDocSearch(InMemoryStore(), HashingEmbedder())
    ensure_index(search.store, search.embedder)
    assert search.search("valid ISO/IEC 27001 certification", 3)[0].doc == "security_and_certifications"
    assert search.search("professional indemnity insurance EUR", 3)[0].doc == "insurance_and_finance"
    assert search.get("service_levels#c1").doc == "service_levels"


def test_reindexing_is_idempotent_and_prunes_stale_chunks():
    store, emb = InMemoryStore(), HashingEmbedder()
    store.upsert([Chunk(id="old#c1", doc="old", text="stale")], [emb.embed_query("stale")], emb.name)
    n = ensure_index(store, emb)
    assert ensure_index(store, emb) == n == store.count(emb.name)
    assert store.get("old#c1") is None


def test_supabase_store_uses_rest_and_rpc():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, dict(req.url.params)))
        assert req.headers["apikey"] == "service-key"
        if req.url.path.endswith("/rpc/match_doc_chunks"):
            body = json.loads(req.content)
            assert body["match_count"] == 2 and body["filter_embedder"] == "hashing-v1"
            assert body["query_embedding"].startswith("[")
            return httpx.Response(
                200, json=[{"id": "a#c1", "doc": "a", "title": "A", "content": "x", "similarity": 0.9}]
            )
        if req.method == "GET":
            return httpx.Response(200, json=[], headers={"content-range": "0-0/7"})
        return httpx.Response(201)

    store = SupabaseStore("https://proj.supabase.co", "service-key", transport=httpx.MockTransport(handler))
    store.upsert([Chunk(id="a#c1", doc="a", text="x")], [[0.1] * DIM], "hashing-v1")
    hits = store.search([0.1] * DIM, 2, "hashing-v1")
    assert hits[0].id == "a#c1" and hits[0].score == 0.9
    assert store.count("hashing-v1") == 7
    store.prune({"a#c1"}, "hashing-v1")
    assert seen[0][2] == {"on_conflict": "id"}
    assert seen[-1][0] == "DELETE" and seen[-1][2]["id"] == 'not.in.("a#c1")'


def test_retriever_rewrites_query_when_evidence_is_insufficient():
    req = Requirement(
        id="R-01", clause="6.4", text="The tenderer shall provide references from two public sector clients."
    )
    script = {
        "retriever": {
            "results": [
                {
                    "requirement_id": "R-01",
                    "relevant": [],
                    "sufficient": False,
                    "rewritten_query": "public sector case studies residents portal",
                }
            ]
        }
    }
    rt = fake_runtime(script)
    evidence, warnings, stats = run_retriever(rt, [req])
    assert stats["rewrites"] == 1 and not warnings
    assert any(c.doc == "case_studies" for c in evidence["R-01"])


def test_retriever_ignores_ids_it_did_not_retrieve():
    req = Requirement(id="R-01", text="The supplier must hold a valid ISO/IEC 27001 certification.")
    rt = fake_runtime(
        {
            "retriever": {
                "results": [{"requirement_id": "R-01", "relevant": ["invented#c9"], "sufficient": True}]
            }
        }
    )
    evidence, _, _ = run_retriever(rt, [req])
    assert "invented#c9" not in {c.id for c in evidence["R-01"]}
    assert evidence["R-01"]


def test_rewrite_query_adds_synonyms():
    assert "indemnity" in rewrite_query("The tenderer must hold insurance of EUR 5 million.")

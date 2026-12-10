"""Embedding models. Both produce 384-dimensional, L2-normalised vectors."""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from ..textutil import content_words, words

DIM = 384


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedder:
    """Dependency-free lexical embedder (feature hashing of words and bigrams). Used in tests and CI."""

    name = "hashing-v1"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        toks = [w for w in words(text) if w in content_words(text)]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for feat in feats:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % DIM
            vec[idx] += 1.0 if digest[4] % 2 else -1.0
        return _normalise(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder:
    """Semantic embeddings with BAAI/bge-small-en-v1.5 via fastembed (ONNX, runs on CPU, no API calls)."""

    name = "bge-small-en-v1.5"

    def __init__(self, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_normalise(list(map(float, v))) for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return _normalise(list(map(float, next(iter(self._model.query_embed([text]))))))


def build_embedder(kind: str, cache_dir: str | None = None) -> Embedder:
    if kind == "fastembed":
        return FastEmbedEmbedder(cache_dir)
    if kind == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown EMBEDDER {kind!r} (use 'hashing' or 'fastembed')")

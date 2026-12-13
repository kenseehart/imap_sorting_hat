from __future__ import annotations

import numpy as np
import tiktoken
from openai import AuthenticationError, OpenAI

from fish.config import (
    DEEPINFRA_BASE_URL,
    EMBED_REQUEST_MAX_TOKENS,
    QWEN_QUERY_INSTRUCTION,
    deepinfra_api_key,
    embed_backend,
    embed_dim,
    embed_max_tokens,
    embedding_model,
    openai_api_key,
)

_client: OpenAI | None = None
_client_backend: str | None = None
_local_model = None
_encoding: tiktoken.Encoding | None = None


def reset_client() -> None:
    global _client, _client_backend
    _client = None
    _client_backend = None


def get_client(backend: str | None = None) -> OpenAI:
    """OpenAI-compatible client for a hosted backend (default: the configured one)."""
    global _client, _client_backend
    backend = backend or embed_backend()
    if _client is None or _client_backend != backend:
        if backend == "openai":
            _client = OpenAI(api_key=openai_api_key())
        elif backend == "deepinfra":
            _client = OpenAI(api_key=deepinfra_api_key(), base_url=DEEPINFRA_BASE_URL)
        else:
            raise RuntimeError(f"backend {backend!r} has no API client")
        _client_backend = backend
    return _client


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


def truncate_for_embed(text: str, *, max_tokens: int | None = None) -> str:
    limit = max_tokens if max_tokens is not None else embed_max_tokens()
    tokens = _get_encoding().encode(text)
    if len(tokens) <= limit:
        return text
    return _get_encoding().decode(tokens[:limit])


def token_count(text: str) -> int:
    return len(_get_encoding().encode(truncate_for_embed(text)))


def _is_qwen() -> bool:
    return embedding_model().startswith("Qwen/")


def _finish(vectors: list[list[float]]) -> list[list[float]]:
    """Check the size and, for Qwen, L2-normalize so hosted and local agree."""
    want = embed_dim()
    out: list[list[float]] = []
    for vec in vectors:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size != want:
            raise RuntimeError(
                f"{embedding_model()} returned a {arr.size}-dim vector, expected {want}"
            )
        if _is_qwen():
            norm = float(np.linalg.norm(arr))
            if norm == 0.0:
                raise RuntimeError("embedding came back all zeros")
            arr = arr / norm
        out.append(arr.tolist())
    return out


def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer

        _local_model = SentenceTransformer(embedding_model(), device="cpu")
        _local_model.max_seq_length = max(embed_max_tokens() * 2, 512)
    return _local_model


def _embed_api_batch(texts: list[str], backend: str | None = None) -> list[list[float]]:
    backend = backend or embed_backend()
    if backend == "local":
        vectors = _get_local_model().encode(texts, normalize_embeddings=False)
        return _finish([list(v) for v in vectors])
    client = get_client(backend)
    try:
        response = client.embeddings.create(
            input=texts,
            model=embedding_model(),
            encoding_format="float",
        )
    except AuthenticationError as exc:
        reset_client()
        raise exc
    return _finish([item.embedding for item in response.data])


def _token_batches(texts: list[str]) -> list[list[str]]:
    """Split texts into API batches that stay under EMBED_REQUEST_MAX_TOKENS."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for text in texts:
        n = token_count(text)
        if current and current_tokens + n > EMBED_REQUEST_MAX_TOKENS:
            batches.append(current)
            current = [text]
            current_tokens = n
        else:
            current.append(text)
            current_tokens += n
    if current:
        batches.append(current)
    return batches


def embed_text(text: str) -> list[float]:
    """Embed a document (mail, note, memory): no instruction prefix."""
    return _embed_api_batch([truncate_for_embed(text)])[0]


def embed_query(text: str) -> list[float]:
    """Embed a search query. Qwen3-Embedding expects an instruction prefix on
    queries (not documents); OpenAI models embed queries as plain text."""
    text = truncate_for_embed(text)
    if _is_qwen():
        text = f"Instruct: {QWEN_QUERY_INSTRUCTION}\nQuery: {text}"
    return _embed_api_batch([text])[0]


def embed_texts(texts: list[str], *, backend: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    truncated = [truncate_for_embed(t) for t in texts]
    vectors: list[list[float]] = []
    for batch in _token_batches(truncated):
        vectors.extend(_embed_api_batch(batch, backend))
    return vectors


def compare_backends(texts: list[str], first: str, second: str) -> list[float]:
    """Cosine similarity per text between two backends for the configured model.

    Hosted backfill and local new-mail vectors share one index, so they must
    agree (expect >= 0.99) before local embedding is trusted.
    """
    from fish.config import EMBED_BACKENDS

    for backend in (first, second):
        if backend not in EMBED_BACKENDS:
            raise RuntimeError(f"unknown backend {backend!r}")
    if first == second:
        raise RuntimeError("compare two different backends")
    a = embed_texts(texts, backend=first)
    b = embed_texts(texts, backend=second)
    sims = []
    for va, vb in zip(a, b):
        va, vb = np.asarray(va), np.asarray(vb)
        sims.append(float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))))
    return sims

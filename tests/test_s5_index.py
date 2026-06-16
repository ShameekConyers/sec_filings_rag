"""S5 golden tests: the index build, the dense/sparse split, and the row-alignment contract.

Cases A-D are offline (no Ollama, no key). A+B prove ``chunk_id`` is unique corpus-wide and stable
across a rebuild. C pins the BM25 tokenizer and the dense/sparse split (embed ``embedding_text``,
BM25 from ``body_text``, never crossed). D builds and reloads through an injected synthetic embedder
to check the serialize/load round-trip and row alignment with no network.

Case E is the integration test: it builds with the real ``nomic-embed-text`` model and checks
self-retrieval. It's skipped unless Ollama is up with the model pulled. A-D and E all write to a
temp dir, never the committed ``data/index/``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from fde_rag.config import CORPUS_DIR, EMBED_DIM, EMBED_MODEL, OLLAMA_HOST, Settings
from fde_rag.index import (
    _bm25_corpus,
    build_index,
    embed_query,
    load_index,
    tokenize_bm25,
)
from fde_rag.ingest import chunk_filing

_AAPL_10Q = CORPUS_DIR / "AAPL_10Q_2022Q1_2022-04-29_full.txt"
_MRK_10K = CORPUS_DIR / "MRK_10K_2025-02-25_full.txt"
# MS incorporates risk factors by reference, so chunk_filing returns [] (OD-3). Including it in a
# build proves the zero-chunk skip doesn't shift row alignment.
_MS_10K = sorted(CORPUS_DIR.glob("MS_10K_*_full.txt"))[0]


def _ollama_up(host: str) -> bool:
    """Probe whether Ollama is reachable on ``host`` with ``nomic-embed-text`` pulled.

    Args:
        host: The Ollama base URL.

    Returns:
        ``True`` if the tags endpoint answers and lists the embed model; ``False`` on any error.
    """
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return False
    return any(EMBED_MODEL in model.get("name", "") for model in tags.get("models", []))


def _all_corpus_ids() -> list[str]:
    """Chunk the full corpus once and return every ``chunk_id`` in document order.

    Returns:
        The ids across all 246 filings, in build/row order.
    """
    return [
        c.chunk_id
        for path in sorted(CORPUS_DIR.glob("*_full.txt"))
        for c in chunk_filing(path)
    ]


# --- Case A - chunk_id is unique across the whole corpus (the invariant #5 trap, corpus-wide).
def test_case_a_chunk_ids_unique_corpus_wide() -> None:
    """Every chunk_id across all ~44.7K chunks is distinct (KO's two 2022Q3 10-Qs don't collide)."""
    ids = _all_corpus_ids()
    assert len(ids) > 15000  # the S4 regression floor; guards a chunker that silently drops content
    assert len(ids) == len(set(ids))


# --- Case B - a rebuild from the same bytes reproduces the same ids (content-addressed stability).
def test_case_b_chunk_ids_rebuild_stable() -> None:
    """Chunk the corpus twice; the id sets are identical (sha1(body_text) is rebuild-stable)."""
    assert set(_all_corpus_ids()) == set(_all_corpus_ids())


# --- Case C - the BM25 tokenizer and the dense/sparse split (offline, no embedding).
def test_case_c_tokenizer_pinned() -> None:
    """The tokenizer drops pipes/punctuation, lowercases, and splits numbers on commas."""
    assert tokenize_bm25("Total net sales | $ | 383,285 | (3) | %") == [
        "total",
        "net",
        "sales",
        "383",
        "285",
        "3",
    ]


def test_case_c_dense_sparse_split_not_crossed() -> None:
    """BM25 is built from body_text, never embedding_text (the silent header-skew bug B5)."""
    chunk = chunk_filing(_AAPL_10Q)[0]
    assert _bm25_corpus([chunk])[0] == tokenize_bm25(chunk.body_text)
    # The bracketed header ([Apple Inc (AAPL) | 10-Q ... | ...]) only rides on embedding_text.
    assert _bm25_corpus([chunk])[0] != tokenize_bm25(chunk.embedding_text)


def _fake_embed(texts: list[str], settings: Settings) -> np.ndarray:
    """A deterministic offline embedder: seeded Gaussian rows, L2-normalized.

    Args:
        texts: The texts to "embed" (only the count matters here).
        settings: Unused; present to match the EmbedFn signature.

    Returns:
        A (len(texts), EMBED_DIM) unit-norm float32 array.
    """
    vectors = np.random.RandomState(0).randn(len(texts), EMBED_DIM).astype("float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# --- Case D - build + load round-trip and alignment, OFFLINE via an injected embedder.
def test_case_d_build_load_roundtrip_offline(tmp_path) -> None:
    """Build (synthetic vectors) + load: alignment, id_to_row, fp16 round-trip, MS skip, text store."""
    # Pin Settings so the dev's shell env (MODE/EMBED_BACKEND) can't change what gets built.
    settings = Settings(mode="live", embed_backend="ollama")
    assert chunk_filing(_MS_10K) == []  # the test's premise: MS is a real zero-chunk filing
    # Including MS proves the build skips it without shifting alignment.
    selection = [_AAPL_10Q.name, _MRK_10K.name, _MS_10K.name]
    expected = [c for p in (_AAPL_10Q, _MRK_10K) for c in chunk_filing(p)]

    build_index(selection=selection, index_dir=tmp_path, embed_fn=_fake_embed, settings=settings)
    bundle = load_index(index_dir=tmp_path, settings=settings)

    # Row alignment: the FAISS index, the chunk list, and BM25 all carry the same count.
    assert bundle.faiss_index.ntotal == len(bundle.chunks) == bundle.bm25.corpus_size
    assert len(bundle.chunks) == len(expected)  # MS contributed nothing
    assert bundle.faiss_index.d == EMBED_DIM
    assert all(bundle.chunks[bundle.id_to_row[c.chunk_id]].chunk_id == c.chunk_id for c in bundle.chunks)

    # The committed text store round-trips body + metadata + the reconstructed embedding_text.
    for original, loaded in zip(expected, bundle.chunks):
        assert loaded.chunk_id == original.chunk_id
        assert loaded.body_text == original.body_text
        assert loaded.embedding_text == original.embedding_text  # reconstructed, not stored

    # fp16 round-trip: a reconstructed vector is still unit-norm within tolerance.
    v = bundle.faiss_index.reconstruct(0)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-2

    # The manifest records the build facts; embedding_text is NOT in the committed chunk store.
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["embed_model"] == EMBED_MODEL
    assert manifest["dimensions"] == EMBED_DIM
    assert manifest["dtype"] == "float16"
    assert manifest["chunk_count"] == len(expected)
    assert not (tmp_path / "dense.faiss").exists()  # no FAISS file committed (OD-7)


def test_case_d_missing_index_errors_clearly(tmp_path) -> None:
    """load_index on an unbuilt dir fails with a build-it-first message, not a stray FileNotFound."""
    with pytest.raises(RuntimeError, match="Build it first"):
        load_index(index_dir=tmp_path)


# --- Case E - integration with the real embedder, gated on Ollama being up.
@pytest.mark.skipif(not _ollama_up(OLLAMA_HOST), reason="Ollama with nomic-embed-text not available")
def test_case_e_real_embedding_self_retrieval(tmp_path) -> None:
    """Real nomic embeddings: dim is 768, a chunk self-retrieves in dense top-k and tops BM25."""
    settings = Settings(mode="live", embed_backend="ollama")
    build_index(selection=[_AAPL_10Q.name, _MRK_10K.name], index_dir=tmp_path, settings=settings)
    bundle = load_index(index_dir=tmp_path, settings=settings)
    assert bundle.faiss_index.d == EMBED_DIM  # 768

    # Dense self-retrieval: the chunk's own (query-prefixed) text ranks its own row in the top-k.
    # Not exact top-1: the doc was embedded as "search_document: <embedding_text>" and the query is
    # "search_query: <body_text>", so nomic's asymmetric prefixes make these related, not identical.
    query = embed_query(bundle.chunks[0].body_text, settings).reshape(1, -1)
    _, idx = bundle.faiss_index.search(query, 3)
    assert 0 in idx[0]

    # BM25 self-retrieval: a chunk scores highest on its own tokens (the keyword half, C2).
    scores = bundle.bm25.get_scores(tokenize_bm25(bundle.chunks[0].body_text))
    assert int(np.argmax(scores)) == 0

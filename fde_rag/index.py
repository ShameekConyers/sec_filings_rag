"""S5 index build: the dense vector index plus BM25, and the committed ``data/index/`` artifact.

Turns the :class:`~fde_rag.config.Chunk` objects S4 emits into the two retrieval structures the
rest of the pipeline reads:

- a **dense** flat cosine index over each chunk's ``embedding_text`` (the bracketed
  entity/period/section header plus the body), embedded with local Ollama ``nomic-embed-text``;
- a **sparse** ``BM25Okapi`` index over each chunk's ``body_text`` (header-free, so the repeated
  bracket header can't skew keyword stats).

The split is load-bearing: embed ``embedding_text``, fit BM25 on ``body_text``, never cross them.

What gets committed (OD-7/8): the normalized vectors as a float16 ``dense_fp16.npy`` (rebuilt into
a flat ``IndexFlatIP`` at load, which keeps the file under git's limit without LFS), the chunk
text + metadata as gzipped ``chunks.jsonl.gz`` (so a fresh clone can assemble context and run the
numeric guard without re-embedding), and a small ``manifest.json``. No FAISS file and no BM25
pickle: the flat index is rebuilt and BM25 is re-fit from the committed bodies at load time.

S5 makes NO generation call (invariant #1) and reads no API key (invariant #2). The only non-stdlib
work is the Ollama embed call, which runs on ``localhost`` and needs no key. The ``MODE`` answer-model
switch (Claude live / Llama local) is declared in config but consumed in S8, not here.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Callable

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

# `python fde_rag/index.py` (the documented index build) puts fde_rag/ on sys.path, not the repo
# root, so `import fde_rag` fails. Put the repo root on the path first, the same bootstrap app.py and
# the eval runners use, so the direct-script build works as well as `python -m fde_rag.index`.
import sys  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fde_rag.config import (  # noqa: E402
    CHUNKS_PATH,
    CORPUS_DIR,
    DENSE_PATH,
    EMBED_CTX_TOKENS,
    EMBED_DIM,
    EMBED_MODEL,
    INDEX_DIR,
    MANIFEST_PATH,
    NOMIC_DOC_PREFIX,
    NOMIC_QUERY_PREFIX,
    Chunk,
    Settings,
)
from fde_rag.ingest import chunk_filing

_LOG = logging.getLogger(__name__)

# Artifact filenames, derived from a (possibly temp) index_dir so tests never touch data/index/.
_DENSE_NAME = DENSE_PATH.name
_CHUNKS_NAME = CHUNKS_PATH.name
_MANIFEST_NAME = MANIFEST_PATH.name

# Ollama embed tuning. The char budget is a deliberately conservative proxy for nomic's 8192-token
# window. Plain prose runs ~4 chars/token, but the dense financial tables here (digits, commas,
# pipes) tokenize at ~0.9 chars/token -- measured: the densest real table needs ~7250 chars to hit
# 8192 tokens. So 0.75 chars/token (~6144 chars) truncates those few giant tables' EMBED INPUT with
# margin, while the per-input fallback below catches anything denser. body_text is never touched, so
# BM25, citation, and the numeric guard still see the whole table; only its dense vector is a prefix.
_MAX_EMBED_CHARS: int = int(EMBED_CTX_TOKENS * 0.75)
_MIN_EMBED_CHARS: int = 256      # floor for the shrink-on-overflow fallback, so it can't loop to zero
_EMBED_BATCH: int = 64           # inputs per Ollama call; the client returns rows in input order
_EMBED_MAX_RETRIES: int = 4      # Ollama can be cold or loading the model on the first call
_EMBED_BACKOFF_S: float = 0.5    # base backoff, doubled each retry

# One Ollama client per host, built lazily and reused (the client opens a connection pool).
_OLLAMA_CLIENTS: dict[str, object] = {}

EmbedFn = Callable[[list[str], Settings], np.ndarray]
"""An embedder: maps a list of texts to a (len(texts), EMBED_DIM) unit-norm float32 array.

build_index defaults to embed_texts; tests inject a synthetic embedder to run fully offline.
"""


@dataclass
class IndexBundle:
    """The loaded index: the seam S6/S7 build retrieval on.

    A plain dataclass (not Pydantic) so the FAISS index and BM25 object don't need arbitrary-type
    ceremony. Row alignment is the contract: vector row ``i``, ``chunks[i]``, and BM25 document
    ``i`` are the same chunk, and ``id_to_row[chunk_id] == i``.

    Attributes:
        faiss_index: A flat ``IndexFlatIP`` over the unit-norm vectors (inner product == cosine).
        bm25: A ``BM25Okapi`` re-fit at load from ``tokenize_bm25(body_text)`` over ``chunks``.
        chunks: The chunks in build/row order.
        id_to_row: ``chunk_id -> row index`` for O(1) lookup from a citation back to its vector/row.
    """

    faiss_index: faiss.Index
    bm25: BM25Okapi
    chunks: list[Chunk]
    id_to_row: dict[str, int]


# ----------------------------------------------------------------------------------------------
# BM25 tokenization (pure, offline) -- the SAME function at index time and query time.
# ----------------------------------------------------------------------------------------------

# Word-boundary tokens: runs of ASCII letters/digits, lowercased. Drops punctuation and the pipe
# delimiters that hold table cells together, so "Total net sales | $ | 383,285" -> the words and
# the digit groups, not the symbols. Numbers split on commas ("383,285" -> "383","285"), which is
# fine because a query number tokenizes the same way, so they still match.
_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text for BM25, identically at index time and query time.

    Lowercases and keeps runs of ASCII letters/digits, dropping punctuation and the pipe cell
    delimiters. ``load_index`` builds BM25 from ``tokenize_bm25(body_text)``; S7 must query with
    this exact function or query terms won't line up with indexed terms.

    Args:
        text: Raw text (a chunk body at index time, a question at query time).

    Returns:
        The lowercased alphanumeric tokens in order.
    """
    return _BM25_TOKEN_RE.findall(text.lower())


def _bm25_corpus(chunks: list[Chunk]) -> list[list[str]]:
    """Tokenize every chunk's ``body_text`` for BM25 (the dense/sparse split, made testable).

    Factored out so the build/load tokenize identically and a reviewer can check the split with no
    embedding: ``_bm25_corpus([chunk])[0] == tokenize_bm25(chunk.body_text)`` and
    ``!= tokenize_bm25(chunk.embedding_text)``.

    Args:
        chunks: The chunks to tokenize, in row order.

    Returns:
        One token list per chunk, aligned to ``chunks``.
    """
    return [tokenize_bm25(c.body_text) for c in chunks]


# ----------------------------------------------------------------------------------------------
# Embedder seam: embed_texts / embed_query dispatch on settings.embed_backend.
# ----------------------------------------------------------------------------------------------


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each row to unit length so inner product equals cosine.

    A zero row (norm 0) is left as-is (divided by 1) rather than producing NaNs.

    Args:
        mat: A 2-D float array, one vector per row.

    Returns:
        A C-contiguous float32 copy with every nonzero row unit-norm.
    """
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def _ollama_client(host: str) -> object:
    """Return the cached Ollama client for ``host``, building it once.

    Imports the ``ollama`` package lazily so the offline tests and a future non-Ollama backend
    don't pay for it at import time.

    Args:
        host: The Ollama base URL (e.g. ``http://localhost:11434``).

    Returns:
        An ``ollama.Client`` bound to ``host``.
    """
    client = _OLLAMA_CLIENTS.get(host)
    if client is None:
        import ollama

        client = ollama.Client(host=host)
        _OLLAMA_CLIENTS[host] = client
    return client


def _is_context_length_error(exc: Exception) -> bool:
    """Is this the deterministic "input too long for the window" error (vs a transient one)?

    A context-length overflow won't fix on retry, so it routes to truncation instead of backoff.
    Detected by message substring to stay robust across Ollama client versions.

    Args:
        exc: The exception raised by an embed call.

    Returns:
        ``True`` if the message names a context-length overflow.
    """
    return "context length" in str(exc).lower()


def _embed_batch(client: object, host: str, batch: list[str]) -> list[list[float]]:
    """Embed one batch via Ollama, retrying transient/connection errors with backoff.

    Ollama may be cold or loading the model on the first call, so a transient failure is retried
    with exponential backoff. A context-length overflow is deterministic, so it propagates
    immediately for the caller to truncate. The batch endpoint returns rows in input order.

    Args:
        client: The Ollama client.
        host: The host string, for the error message only.
        batch: The (prefixed, pre-truncated) inputs for one call.

    Returns:
        One embedding (list of floats) per input, in order.

    Raises:
        RuntimeError: A transient call still fails after ``_EMBED_MAX_RETRIES`` attempts (Ollama
            unreachable, or the model isn't pulled).
        Exception: A context-length overflow, re-raised unchanged so the caller can truncate.
    """
    last_error: Exception | None = None
    for attempt in range(_EMBED_MAX_RETRIES):
        try:
            resp = client.embed(  # type: ignore[attr-defined]
                model=EMBED_MODEL,
                input=batch,
                options={"num_ctx": EMBED_CTX_TOKENS},
            )
            embeddings = resp["embeddings"] if isinstance(resp, dict) else resp.embeddings
            return [list(row) for row in embeddings]
        except Exception as exc:  # noqa: BLE001 - sorted into deterministic vs transient below
            if _is_context_length_error(exc):
                raise  # the caller shrinks this input; retrying the same bytes can't help
            last_error = exc
            if attempt < _EMBED_MAX_RETRIES - 1:
                time.sleep(_EMBED_BACKOFF_S * (2 ** attempt))
    raise RuntimeError(
        f"Ollama embed failed after {_EMBED_MAX_RETRIES} attempts via {host}. "
        f"Is Ollama running and '{EMBED_MODEL}' pulled (`ollama pull {EMBED_MODEL}`)? "
        f"Last error: {last_error}"
    )


def _embed_one_truncating(client: object, host: str, text: str) -> tuple[list[float], bool]:
    """Embed a single input, shrinking it 25% at a time until it fits the token window.

    The safety net behind the char pre-budget: even a table denser than the measured worst case
    embeds, because this shrinks the EMBED input (not the stored text) until Ollama accepts it.

    Args:
        client: The Ollama client.
        host: The host string, for error messages.
        text: The single (prefixed) input.

    Returns:
        ``(embedding, was_truncated)``.

    Raises:
        RuntimeError: It still overflows at the ``_MIN_EMBED_CHARS`` floor, or a transient failure.
    """
    budget = len(text)
    while True:
        try:
            return _embed_batch(client, host, [text[:budget]])[0], budget < len(text)
        except Exception as exc:  # noqa: BLE001
            if _is_context_length_error(exc) and budget > _MIN_EMBED_CHARS:
                budget = max(_MIN_EMBED_CHARS, budget * 3 // 4)
                continue
            raise


def _embed_ollama(texts: list[str], settings: Settings, prefix: str) -> np.ndarray:
    """Embed texts through Ollama: prefix, char pre-budget, batch, per-input fallback, normalize.

    Prepends ``prefix`` (nomic's asymmetric instruction prefix) and pre-truncates to a conservative
    char budget. Embeds in batches; if a batch overflows the token window (a denser input than the
    budget assumed), that batch falls back to per-input embedding with shrink-to-fit. Truncation
    only ever shortens the EMBED input, never the caller's text. L2-normalizes every row; output row
    ``i`` corresponds to input ``i``.

    Args:
        texts: The texts to embed.
        settings: Supplies ``ollama_host``.
        prefix: The nomic prefix to prepend (``search_document: `` or ``search_query: ``).

    Returns:
        A (len(texts), EMBED_DIM) unit-norm float32 array.

    Raises:
        RuntimeError: Ollama is unreachable / the model isn't pulled, or it returns the wrong
            row count or width.
    """
    client = _ollama_client(settings.ollama_host)
    inputs: list[str] = []
    truncated = 0
    for text in texts:
        prefixed = prefix + text
        if len(prefixed) > _MAX_EMBED_CHARS:
            prefixed = prefixed[:_MAX_EMBED_CHARS]
            truncated += 1
        inputs.append(prefixed)

    rows: list[list[float]] = []
    for start in range(0, len(inputs), _EMBED_BATCH):
        batch = inputs[start : start + _EMBED_BATCH]
        try:
            rows.extend(_embed_batch(client, settings.ollama_host, batch))
        except Exception as exc:  # noqa: BLE001
            if not _is_context_length_error(exc):
                raise
            # At least one input in the batch is still too long; isolate and shrink the offenders.
            for inp in batch:
                vec, was_truncated = _embed_one_truncating(client, settings.ollama_host, inp)
                rows.append(vec)
                truncated += int(was_truncated)

    if truncated:
        # Logged so a build's truncation count is visible ("0 truncated" is just no log line).
        _LOG.info("S5 embed: truncated %d/%d oversize input(s) for the embed call only", truncated, len(texts))

    mat = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, EMBED_DIM), dtype=np.float32)
    if mat.shape[0] != len(texts):
        raise RuntimeError(f"Ollama returned {mat.shape[0]} embeddings for {len(texts)} inputs")
    if mat.shape[0] and mat.shape[1] != EMBED_DIM:
        raise RuntimeError(f"Ollama returned {mat.shape[1]}-dim vectors, expected {EMBED_DIM}")
    return _l2_normalize(mat)


def embed_texts(texts: list[str], settings: Settings) -> np.ndarray:
    """Embed many texts via the configured backend, batched, normalized, order-preserving.

    Dispatches on ``settings.embed_backend`` (default ``"ollama"`` -- the only adapter built now;
    ``"openai"`` / ``"voyage"`` are the documented future migration adapters). The ``ollama``
    adapter prepends ``NOMIC_DOC_PREFIX``, embeds on ``settings.ollama_host`` in batches with
    backoff, L2-normalizes every row, and truncates an oversize input for the embed call only.

    Args:
        texts: The texts to embed (each chunk's ``embedding_text`` at build time).
        settings: Runtime settings; ``embed_backend`` and ``ollama_host`` are read here.

    Returns:
        A (len(texts), EMBED_DIM) float32 array, each row unit-norm, row ``i`` for input ``i``.

    Raises:
        RuntimeError: An unbuilt backend is configured, or Ollama fails after retries.
    """
    return _dispatch_embed(texts, settings, NOMIC_DOC_PREFIX)


def embed_query(text: str, settings: Settings) -> np.ndarray:
    """Embed one query the same way the index was built, with ``NOMIC_QUERY_PREFIX``.

    Must use the same model and dim as the index (``load_index`` asserts the index's model/dim), or
    retrieval is garbage. S7 reuses this verbatim so the query lands in the same space as the docs.

    Args:
        text: The natural-language question.
        settings: Runtime settings; same backend/host as the build.

    Returns:
        A unit-norm float32 vector of shape (EMBED_DIM,).

    Raises:
        RuntimeError: An unbuilt backend is configured, or Ollama fails after retries.
    """
    return _dispatch_embed([text], settings, NOMIC_QUERY_PREFIX)[0]


def _dispatch_embed(texts: list[str], settings: Settings, prefix: str) -> np.ndarray:
    """Route an embed call to the configured backend adapter.

    Args:
        texts: The texts to embed.
        settings: Supplies ``embed_backend`` and the host.
        prefix: The nomic prefix for this call (doc vs query).

    Returns:
        A (len(texts), EMBED_DIM) unit-norm float32 array.

    Raises:
        RuntimeError: ``embed_backend`` names an adapter that isn't built (only ``ollama`` exists).
    """
    backend = settings.embed_backend
    if backend == "ollama":
        return _embed_ollama(texts, settings, prefix)
    # "openai"/"voyage" are the OD-9 migration path: add an adapter here, flip EMBED_BACKEND,
    # rebuild the committed index once. Until then, only the keyless local adapter exists.
    raise RuntimeError(
        f"embed_backend={backend!r} has no adapter; only 'ollama' is built (OD-9 migration path)"
    )


# ----------------------------------------------------------------------------------------------
# Build + load.
# ----------------------------------------------------------------------------------------------


def _select_corpus_files(corpus_dir: Path, selection: list[str] | None) -> list[Path]:
    """Pick the corpus files to build over, in a fixed sorted (row) order.

    Args:
        corpus_dir: Directory of ``*_full.txt`` filings.
        selection: Filenames or filename prefixes (e.g. a ticker) to restrict the build; ``None``
            builds the full corpus.

    Returns:
        The matching files, sorted by name. Empty if nothing matches.
    """
    files = sorted(corpus_dir.glob("*_full.txt"))
    if selection is None:
        return files
    wanted = set(selection)
    return [
        p
        for p in files
        if p.name in wanted or p.stem in wanted or any(p.name.startswith(s) for s in wanted)
    ]


def _reconstruct_embedding_text(record: dict) -> str:
    """Rebuild ``embedding_text`` from the stored body + metadata (it isn't committed).

    ``embedding_text`` is reconstructable from ``body_text`` and the metadata fields, so committing
    it would nearly double the text store for no gain. This mirrors ``ingest._make_chunk`` exactly;
    if that header format changes, change it here too (the round-trip test guards the contract).

    Args:
        record: One parsed ``chunks.jsonl.gz`` line.

    Returns:
        The chunk's ``embedding_text``.
    """
    header = (
        f"[{record['company']} ({record['ticker']}) | "
        f"{record['filing_type']} {record['fiscal_label']} | {record['section_canonical']}]"
    )
    return f"{header}\n{record['body_text']}"


def build_index(
    selection: list[str] | None = None,
    index_dir: Path = INDEX_DIR,
    embed_fn: EmbedFn = embed_texts,
    settings: Settings | None = None,
) -> None:
    """Build and write the index: dense fp16 vectors, the gzipped chunk store, and the manifest.

    Chunks the selected corpus files in one fixed row order, embeds each chunk's ``embedding_text``
    via ``embed_fn``, and writes ``index_dir`` so vector row ``i`` == ``chunks.jsonl.gz`` line ``i``.
    A zero-chunk filing (MS) contributes nothing and shifts no alignment. BM25 is NOT written;
    ``load_index`` re-fits it from the committed bodies. The build re-loads and asserts alignment
    so a mismatch fails here, not at query time.

    Args:
        selection: Corpus filenames / prefixes to restrict the build (dev/tests). ``None`` =
            full corpus.
        index_dir: Where to write; tests pass a temp dir so they never clobber ``data/index/``.
        embed_fn: Defaults to :func:`embed_texts`; tests inject a synthetic embedder to run offline.
        settings: Defaults to :meth:`Settings.from_env`.

    Raises:
        RuntimeError: The embedder returns the wrong shape, or the reload alignment check fails.
    """
    settings = settings or Settings.from_env()
    files = _select_corpus_files(settings.corpus_dir, selection)
    chunks: list[Chunk] = [c for path in files for c in chunk_filing(path)]
    _LOG.info("S5 build: %d chunks from %d filings", len(chunks), len(files))

    vectors = embed_fn([c.embedding_text for c in chunks], settings)
    if vectors.shape[0] != len(chunks):
        raise RuntimeError(f"embed_fn returned {vectors.shape[0]} vectors for {len(chunks)} chunks")

    index_dir.mkdir(parents=True, exist_ok=True)
    # Vectors as float16 to fit git without LFS; upcast + renormalize happens at load.
    np.save(index_dir / _DENSE_NAME, vectors.astype(np.float16))
    # Chunk store: body + metadata, NO embedding_text (reconstructable), gzipped.
    with gzip.open(index_dir / _CHUNKS_NAME, "wt", encoding="utf-8") as fh:
        for chunk in chunks:
            record = chunk.model_dump(mode="json")
            record.pop("embedding_text", None)
            fh.write(json.dumps(record) + "\n")
    manifest = {
        "embed_backend": settings.embed_backend,
        "embed_model": EMBED_MODEL,
        "dimensions": EMBED_DIM,
        "dtype": "float16",
        "chunk_count": len(chunks),
        "metric": "ip",
        "doc_prefix": NOMIC_DOC_PREFIX,
        "rank_bm25_version": version("rank-bm25"),
    }
    (index_dir / _MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")

    # Fail loud at build time: reload and confirm the rebuilt index lines up with the chunks.
    bundle = load_index(index_dir=index_dir, settings=settings)
    if not (bundle.faiss_index.ntotal == len(chunks) == bundle.bm25.corpus_size):
        raise RuntimeError("post-build alignment check failed (ntotal / chunks / bm25 disagree)")
    if bundle.faiss_index.d != EMBED_DIM:
        raise RuntimeError(f"post-build dim check failed: {bundle.faiss_index.d} != {EMBED_DIM}")
    _LOG.info("S5 build: wrote %s (%d vectors, dim %d)", index_dir, bundle.faiss_index.ntotal, EMBED_DIM)


def load_index(index_dir: Path = INDEX_DIR, settings: Settings | None = None) -> IndexBundle:
    """Load the committed index and re-fit BM25 -- the S6/S7 seam.

    Reads ``dense_fp16.npy`` (upcast to float32, renormalize), rebuilds a flat ``IndexFlatIP``;
    gunzips + parses ``chunks.jsonl.gz`` into ``list[Chunk]`` (reconstructing ``embedding_text``);
    asserts ``manifest["embed_model"] == EMBED_MODEL`` and the width matches before use (a stale
    index or model swap fails loud, not silently wrong); re-fits ``BM25Okapi`` from the bodies;
    builds ``id_to_row``.

    Args:
        index_dir: Where the artifact lives; defaults to the committed ``data/index/``.
        settings: Unused by the load itself (kept for symmetry / future backends); defaults to env.

    Returns:
        An :class:`IndexBundle` with the FAISS index, BM25, chunks, and ``id_to_row``, all row-aligned.

    Raises:
        RuntimeError: An artifact file is missing (build the index first), or the manifest's
            model/dim doesn't match this build's config, or rows and chunks disagree.
    """
    settings = settings or Settings.from_env()
    dense_path = index_dir / _DENSE_NAME
    chunks_path = index_dir / _CHUNKS_NAME
    manifest_path = index_dir / _MANIFEST_NAME
    for path in (dense_path, chunks_path, manifest_path):
        if not path.exists():
            raise RuntimeError(
                f"Index artifact missing: {path}. Build it first: `.venv/bin/python -m fde_rag.index`."
            )

    manifest = json.loads(manifest_path.read_text())
    if manifest.get("embed_model") != EMBED_MODEL:
        raise RuntimeError(
            f"Index was built with embed_model={manifest.get('embed_model')!r} but config expects "
            f"{EMBED_MODEL!r}. Rebuild the index after changing the embedder."
        )

    vectors = np.load(dense_path).astype(np.float32)
    if vectors.shape[1] != manifest.get("dimensions") or vectors.shape[1] != EMBED_DIM:
        raise RuntimeError(
            f"Index dim {vectors.shape[1]} disagrees with manifest {manifest.get('dimensions')} "
            f"/ config {EMBED_DIM}. Rebuild the index."
        )
    vectors = _l2_normalize(vectors)  # the fp16 round-trip moves norms off 1.0; renormalize
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)

    chunks: list[Chunk] = []
    with gzip.open(chunks_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            record["embedding_text"] = _reconstruct_embedding_text(record)
            chunks.append(Chunk(**record))

    if faiss_index.ntotal != len(chunks):
        raise RuntimeError(
            f"Row misalignment: {faiss_index.ntotal} vectors vs {len(chunks)} chunks. Rebuild the index."
        )
    bm25 = BM25Okapi(_bm25_corpus(chunks))
    id_to_row = {chunk.chunk_id: i for i, chunk in enumerate(chunks)}
    return IndexBundle(faiss_index=faiss_index, bm25=bm25, chunks=chunks, id_to_row=id_to_row)


def main() -> None:
    """Build the committed full-corpus index, then print the artifact sizes and manifest.

    The one-time build that produces ``data/index/``. Needs Ollama running with ``nomic-embed-text``
    pulled; it's free (local) and makes no generation call.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_index()
    for name in (_DENSE_NAME, _CHUNKS_NAME, _MANIFEST_NAME):
        path = INDEX_DIR / name
        print(f"{name}: {path.stat().st_size / 1e6:.1f} MB")
    print((INDEX_DIR / _MANIFEST_NAME).read_text())


if __name__ == "__main__":
    main()

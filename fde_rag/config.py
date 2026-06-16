"""Data-model contracts and settings: the single source of truth for every phase.

These are the typed Pydantic models the later spine steps (S3-S8) read from and fill in. Only
:class:`FilingMetadata` does real work this phase (S1). :class:`Chunk`, :class:`Citation`, and
:class:`QueryPlan` are here now as stable contracts so later phases don't drift; their owning
phases (S3/S4, S8, S7) fill them in.

Note:
    The field names are deliberate and load-bearing. ``calendar_year`` (the year of the period
    of report), ``fiscal_label`` (the human label, e.g. ``"FY2023"``), and ``raw_quarter`` (the
    header ``Quarter:`` value, verbatim) are three separate fields. Don't conflate them; doing
    that corrupts temporal bucketing and citations.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

# Project paths. The corpus lives one level inside the build directory and is gitignored;
# the built index artifact is committed under data/index/ in later phases.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CORPUS_DIR: Path = PROJECT_ROOT / "edgar_corpus"
INDEX_DIR: Path = PROJECT_ROOT / "data" / "index"

# The answer prompt lives in a committed file, not a Python constant, so you can edit and re-run it
# without touching code (S10, OD-26). The default ships with the repo so a fresh clone just works;
# PROMPT_PATH (env) points the loader at a scratch file for prompt tuning in dev.
PROMPT_PATH: Path = PROJECT_ROOT / "prompts" / "answer_prompt.md"

# Embeddings (both modes): local Ollama, keyless, behind a swappable Embedder seam. Dropping
# OpenAI (OD-9) means the same embedder builds the index in every mode, so the committed index
# is mode-independent. "openai"/"voyage" are the documented future adapters: build one, flip
# EMBED_BACKEND, rebuild the index once, and nothing downstream changes.
EMBED_BACKEND: str = "ollama"                 # the seam; only the ollama adapter is built now
EMBED_MODEL: str = "nomic-embed-text"         # Ollama embed model, native 768-dim
EMBED_DIM: int = 768                          # committed as fp16 to fit git without LFS (OD-7)
EMBED_CTX_TOKENS: int = 8192                  # nomic's max window; embed input past it is truncated
# nomic was trained with asymmetric instruction prefixes. The installed Ollama template is bare
# ("{{ .Prompt }}", verified), so we prepend them here. Indexed text gets the doc prefix, the
# query gets the query prefix; skipping them measurably hurts retrieval.
NOMIC_DOC_PREFIX: str = "search_document: "
NOMIC_QUERY_PREFIX: str = "search_query: "

# Answer model (S8): the MODE switch. Declared here so the config has one home; consumed in S8.
# S5 makes no generation call, so these are deliberately unused this phase.
LIVE_GEN_MODEL: str = "claude-sonnet-4-6"      # MODE=live  (Anthropic Messages API)
LOCAL_GEN_MODEL: str = "llama3.1:8b"           # MODE=local (Ollama, keyless)
OLLAMA_HOST: str = "http://localhost:11434"    # Ollama host (embeddings now; local generation in S8)

# Assembled-context budget (S7, OD-12). The total token budget for the per-entity context handed to
# the single S8 call, split into equal per-entity shares. 48K is the mid of PHASE_PLAN's 40-60K band;
# it's a rehearsal-tuned constant, not a measured optimum (tune in S8 rehearsal if a 3-entity answer
# runs short or a run gets slow). The unit is chunk.token_count (the S4 count), never a re-tokenize.
CONTEXT_BUDGET_TOKENS: int = 48000

# Conversation memory (S10 Stage B). The most-recent turns are folded into the single call's user
# message as non-citable context for entity carry-forward. MEMORY_BUDGET_TOKENS is ADDITIVE to the
# 48K retrieval budget, never carved from it, so memory never starves multi-entity coverage; it's
# counted with the same o200k_base tokenizer as chunk.token_count so the two are one unit. Both are
# rehearsal-tunable caps, not measured optima.
MEMORY_MAX_TURNS: int = 3
MEMORY_BUDGET_TOKENS: int = 4000

# Committed index artifact set (OD-7/8): fp16 vectors + gzipped chunk store + manifest. No FAISS
# file (rebuilt at load), no BM25 pickle (re-fit at load).
DENSE_PATH: Path = INDEX_DIR / "dense_fp16.npy"
CHUNKS_PATH: Path = INDEX_DIR / "chunks.jsonl.gz"
MANIFEST_PATH: Path = INDEX_DIR / "manifest.json"


class Settings(BaseModel):
    """Runtime settings, sourced from the environment (secrets are never hardcoded).

    S5 reads ``embed_backend`` and ``ollama_host`` (the embedder is local and keyless). ``mode``
    and ``anthropic_api_key`` are wired now but consumed in S8: ``mode`` picks the answer model
    and ``anthropic_api_key`` is read only by ``live`` generation. Nothing here is read during S1.

    Attributes:
        corpus_dir: Directory holding the ``*_full.txt`` filings.
        index_dir: Directory where the built index artifact is written/committed.
        mode: Answer-model switch, from ``MODE`` (``"live"`` Claude / ``"local"`` Llama). S8 reads it.
        env: Operational axis, from ``APP_ENV`` (``"dev"`` re-reads the prompt file every call /
            ``"prod"`` reads it once and caches). Orthogonal to ``mode``; default ``"prod"`` so a
            clone is reproducible. Gates WHEN the prompt is read, never the answer path itself (OD-24).
        prompt_path: The answer-prompt file the loader reads, from ``PROMPT_PATH`` (default the
            committed ``prompts/answer_prompt.md``; override points dev at a scratch file).
        embed_backend: Embedder adapter to dispatch on, from ``EMBED_BACKEND`` (default ``"ollama"``).
        ollama_host: Ollama base URL, from ``OLLAMA_HOST``; used for embeddings now, generation in S8.
        anthropic_api_key: Claude key, from ``ANTHROPIC_API_KEY``; ``None`` until S8's ``live`` mode.
    """

    corpus_dir: Path = CORPUS_DIR
    index_dir: Path = INDEX_DIR
    mode: str = "live"
    env: str = "prod"
    prompt_path: Path = PROMPT_PATH
    embed_backend: str = EMBED_BACKEND
    ollama_host: str = OLLAMA_HOST
    anthropic_api_key: str | None = None

    @field_validator("env")
    @classmethod
    def _check_env(cls, value: str) -> str:
        """Reject an unknown ``env`` up front rather than silently defaulting to one branch.

        Args:
            value: The ``env`` value to validate.

        Returns:
            The validated value.

        Raises:
            ValueError: ``value`` is neither ``"dev"`` nor ``"prod"``.
        """
        if value not in ("dev", "prod"):
            raise ValueError(f"unknown env {value!r}; expected 'dev' or 'prod'")
        return value

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from environment variables.

        Returns:
            A populated :class:`Settings`; unset variables fall back to the field defaults
            (``anthropic_api_key`` is ``None`` when unset).
        """
        prompt_path = os.environ.get("PROMPT_PATH")
        return cls(
            mode=os.environ.get("MODE", "live"),
            env=os.environ.get("APP_ENV", "prod"),
            prompt_path=Path(prompt_path) if prompt_path else PROMPT_PATH,
            embed_backend=os.environ.get("EMBED_BACKEND", EMBED_BACKEND),
            ollama_host=os.environ.get("OLLAMA_HOST", OLLAMA_HOST),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )


class FilingMetadata(BaseModel):
    """Filing-level metadata parsed from the in-file header block (the S1 output).

    One instance per filing. Every field is parsed from the header - never the filename.
    ``calendar_year`` is resolved through the fallback chain in :func:`fde_rag.ingest.parse_header`.

    Attributes:
        company: Issuer name, from the ``Company:`` line (e.g. ``"Apple Inc"``).
        ticker: Trading symbol, from ``Ticker:`` (e.g. ``"AAPL"``).
        filing_type: Normalized type (``"10-K"`` / ``"10-Q"``), text before the first ``" ("``.
        filing_date: Filing date - always present; the reliable date and last-resort year.
        report_period: Period-of-report end date; ``None`` on the 54 reduced-header files.
        raw_quarter: The header ``Quarter:`` value VERBATIM (e.g. ``"2023Q3"``); display only.
            ``None`` on the 54 reduced-header files. Never feeds ``calendar_year``.
        calendar_year: Year of the period of report, via the fallback chain.
        fiscal_label: Derived human label (e.g. ``"FY2023"``); shown in citations.
        cik: Central Index Key, from ``CIK:`` (e.g. ``"0000320193"``).
        source_url: The ``URL:`` line; S1 reads the period-end slug from it. ``None`` if absent.
        source_path: Repo-relative POSIX path of the corpus file (portable provenance).
    """

    company: str
    ticker: str
    filing_type: str
    filing_date: date
    report_period: date | None = None
    raw_quarter: str | None = None
    calendar_year: int
    fiscal_label: str
    cik: str
    source_url: str | None = None
    source_path: str


class Section(BaseModel):
    """One named section of a filing body - the S3 output, consumed by S4.

    S4 reads section_canonical / section_raw / part off this object and stamps them onto every
    Chunk it cuts from ``text``. The names match Chunk's on purpose so S4 copies them straight.

    Attributes:
        section_canonical: Normalized section name (e.g. ``"Risk Factors"``). Always set - S3 only
            emits a section when a known title matched. Comes from the title text, not the item
            number (10-Q item numbers repeat across Parts).
        section_raw: The heading substring as it appeared (e.g. ``"Item 1A. Risk Factors"``).
        part: Filing Part. Always ``None`` in the spine; Hardening 4 fills it in.
        text: The section, from this heading (inclusive) to the next, cleanup-pass applied,
            otherwise verbatim (no ``\\xa0`` rewrite; S4 normalizes for embedding).
        char_start: Offset of the heading in the cleaned body. The body-vs-TOC oracle in the
            golden tests, and the sort key. NOT used for chunk_id (content-addressed in S5).
    """

    section_canonical: str
    section_raw: str
    part: str | None = None
    text: str
    char_start: int


class Chunk(BaseModel):
    """A retrievable unit of a filing - CONTRACT ONLY this phase; populated in S3/S4.

    The fields mirror PHASE_PLAN "Data model" verbatim so later phases do not drift.
    ``chunk_id`` is content-addressed and includes ``filing_date`` (not just year): KO has
    two 10-Qs both labeled 2022Q3, so a year-only id would collide.

    Attributes:
        chunk_id: Content-addressed, stable across rebuilds (includes ``filing_date``).
        embedding_text: Header-prepended text that gets embedded.
        body_text: Body only - BM25 indexes this and the numeric guard matches against it.
        ticker: Issuer ticker (from :class:`FilingMetadata`).
        company: Issuer name.
        filing_date: Filing date.
        filing_type: ``"10-K"`` / ``"10-Q"``.
        calendar_year: Year of the period of report.
        fiscal_label: Human display label (e.g. ``"FY2023"``).
        report_period: Period-of-report end date; ``None`` on reduced-header files.
        raw_quarter: Header ``Quarter:`` verbatim; ``None`` on reduced-header files.
        part: Filing part (e.g. ``"Part I"``).
        section_canonical: Normalized section name (e.g. ``"Risk Factors"``).
        section_raw: The raw heading text as it appeared in the filing.
        is_table: Whether the chunk is a financial table held atomic.
        is_empty_pointer: "No material changes" pointer; excluded from normal retrieval.
        token_count: Body token count.
    """

    chunk_id: str
    embedding_text: str
    body_text: str
    ticker: str
    company: str
    filing_date: date
    filing_type: str
    calendar_year: int
    fiscal_label: str
    report_period: date | None = None
    raw_quarter: str | None = None
    part: str | None = None
    section_canonical: str | None = None
    section_raw: str | None = None
    is_table: bool = False
    is_empty_pointer: bool = False
    token_count: int = 0


class Citation(BaseModel):
    """A grounded source attribution - CONTRACT ONLY this phase; emitted by the S8 model.

    The model emits these; the non-LLM numeric guard consumes them. ``quoted_span`` is the
    exact substring the model claims to quote; the guard checks it against the cited chunk's
    ``body_text``, not the whole assembled context.

    Attributes:
        claim: The answer sentence/number being supported.
        chunk_id: Must exist in the assembled context (set-membership check).
        ticker: Issuer ticker of the cited chunk.
        filing_type: ``"10-K"`` / ``"10-Q"`` of the cited chunk.
        calendar_year: Year of the period of report of the cited chunk.
        section: Section the cited chunk came from.
        quoted_span: The exact substring claimed as a quote; checked against ``body_text``.
    """

    claim: str
    chunk_id: str
    ticker: str
    filing_type: str
    calendar_year: int
    section: str | None = None
    quoted_span: str | None = None


class SourceRef(BaseModel):
    """What the S8 model emits per supported claim - the only citation data trusted from the model.

    The model copies ``chunk_id`` verbatim from the SOURCE bracket and quotes the exact supporting
    span. Everything else in a :class:`Citation` (ticker, filing_type, calendar_year, section) is
    derived post-generation from the cited chunk's real metadata, never from the model: the S7
    SOURCE header shows the company name and ``fiscal_label``, not the ticker or an integer year, so
    asking the model to fill those would force it to infer them. The model points and quotes; the
    index supplies the trustworthy metadata (OD-20).

    Attributes:
        claim: The answer sentence/number this source supports.
        chunk_id: The bracketed content-addressed id from the SOURCE header (membership-checked
            against ``ctx.chunk_ids`` post-generation).
        quoted_span: The exact substring quoted from that chunk's body. Verified against the cited
            chunk's ``body_text`` in Hardening 2, not S8.
    """

    claim: str
    chunk_id: str
    quoted_span: str | None = None


class Answer(BaseModel):
    """The structured answer the single S8 call produces - the structured-output contract.

    The generation model is constrained to fill this (Anthropic structured outputs / Ollama
    json-schema format). S9 renders ``answer`` as prose; ``generate_answer`` turns ``sources`` into
    validated :class:`Citation` objects post-generation. A flat schema (prose + flat source list, no
    nested per-entity object) is the robust shape under structured-output constraints (OD-17).

    Attributes:
        answer: The grounded answer prose. For a comparative question, a short per-entity section
            then a synthesis; for a single entity, a direct answer. Markdown is fine. Every factual
            claim should map to an entry in ``sources``.
        sources: One :class:`SourceRef` per supported claim. Each ``chunk_id`` must be a chunk in the
            assembled context (the non-LLM membership check enforces this post-generation).
        abstained: True when the model declines because the filings don't cover the question (an
            in-corpus entity with no relevant content, a live-data question, etc.). When True,
            ``answer`` explains why and ``sources`` may be empty.
        coverage_notes: Honest caveats - uneven sector depth, a cross-company fiscal-year mismatch,
            "largely similar" boilerplate. ``None`` when there's nothing to caveat.
    """

    answer: str
    sources: list[SourceRef] = Field(default_factory=list)
    abstained: bool = False
    coverage_notes: str | None = None


class QueryResolution(BaseModel):
    """Per-entity resolution detail for a parsed query - CONTRACT ONLY; filled in S7.

    Attributes:
        resolved: Entities matched to corpus issuers.
        ambiguous: Entities that matched more than one issuer.
        unresolved: Entities not found in the corpus (drive abstention).
    """

    resolved: list[str] = Field(default_factory=list)
    ambiguous: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """The non-LLM analysis of an incoming question - CONTRACT ONLY; built in S7.

    Drives per-entity, filtered retrieval so multi-entity and temporal questions get
    balanced coverage before the single generation call.

    Attributes:
        entities: Companies/tickers detected in the question.
        sections: Relevant canonical sections (e.g. Risk Factors, MD&A).
        years: Relevant calendar years for temporal questions.
        is_temporal: Whether the question spans multiple periods.
        is_comparative: Whether the question compares multiple entities.
        is_numeric: Whether the question asks for a figure (triggers the numeric stance).
        focus_entity: The single primary entity, when the question centers on one.
        resolution: Per-entity resolution detail (resolved / ambiguous / unresolved).
    """

    entities: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    years: list[int] = Field(default_factory=list)
    is_temporal: bool = False
    is_comparative: bool = False
    is_numeric: bool = False
    focus_entity: str | None = None
    resolution: QueryResolution = Field(default_factory=QueryResolution)

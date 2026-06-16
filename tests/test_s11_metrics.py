"""S11 unit tests: the Tier-1 eval metrics, on synthetic QueryOutcomes (no live pipeline).

The point of testing the metrics on hand-built outcomes is to verify the metric logic in isolation,
so a metric can't be "passing" only because a live run happened to be clean. Each test constructs the
smallest QueryOutcome that exercises one branch: balanced vs starved coverage, an in-context vs
out-of-context citation, a retrieval vs model abstention, a routed vs off-section chunk. No Ollama and
no committed index are touched, so these run anywhere.
"""

from __future__ import annotations

from datetime import date

from fde_rag.config import Answer, Chunk, Citation, QueryPlan, SourceRef
from fde_rag.generate import GenerationResult
from fde_rag.index import IndexBundle
from fde_rag.pipeline import QueryOutcome
from fde_rag.retrieve import AssembledContext, EntityBlock, ScoredRow

from eval import metrics


def _chunk(chunk_id: str, ticker: str, section: str | None, *, is_empty_pointer: bool = False) -> Chunk:
    """Build a minimal Chunk carrying only the fields the metrics read.

    Args:
        chunk_id: The content-addressed id.
        ticker: Issuer ticker.
        section: Canonical section name (or ``None`` for unlabeled).
        is_empty_pointer: Whether this is a "no material changes" pointer (junk for retrieval).

    Returns:
        A populated :class:`~fde_rag.config.Chunk`.
    """
    return Chunk(
        chunk_id=chunk_id,
        embedding_text=f"search_document: {section}",
        body_text=f"body for {chunk_id}",
        ticker=ticker,
        company=f"{ticker} Inc",
        filing_date=date(2023, 11, 1),
        filing_type="10-K",
        calendar_year=2023,
        fiscal_label="FY2023",
        section_canonical=section,
        is_empty_pointer=is_empty_pointer,
        token_count=100,
    )


def _bundle(chunks: list[Chunk]) -> IndexBundle:
    """Build an IndexBundle holding only the chunk store the metrics index into (no FAISS/BM25).

    Args:
        chunks: The chunks, in row order.

    Returns:
        An :class:`~fde_rag.index.IndexBundle` with ``faiss_index`` / ``bm25`` left ``None``.
    """
    return IndexBundle(
        faiss_index=None,
        bm25=None,
        chunks=chunks,
        id_to_row={c.chunk_id: i for i, c in enumerate(chunks)},
    )


def _block(ticker: str, rows: list[int], used_tokens: int) -> EntityBlock:
    """Build an EntityBlock over the given bundle rows.

    Args:
        ticker: The entity's ticker.
        rows: Bundle row indices chosen for this entity.
        used_tokens: Tokens the block filled.

    Returns:
        A populated :class:`~fde_rag.retrieve.EntityBlock`.
    """
    scored = [ScoredRow(row=r, rrf_score=1.0, dense_rank=i, bm25_rank=i) for i, r in enumerate(rows)]
    return EntityBlock(ticker=ticker, company=f"{ticker} Inc", rows=scored, dropped=0, used_tokens=used_tokens)


def _outcome(
    blocks: list[EntityBlock],
    *,
    abstain: bool = False,
    called: bool = True,
    model_abstained: bool = False,
    valid: int = 0,
    invalid: int = 0,
    entities: list[str] | None = None,
) -> QueryOutcome:
    """Assemble a QueryOutcome from blocks plus citation/abstention knobs.

    Args:
        blocks: The per-entity blocks (empty on a retrieval abstention).
        abstain: Whether the context abstained (no corpus entity).
        called: Whether a generation call was made (False on retrieval abstention).
        model_abstained: Whether the model declined (``answer.abstained``).
        valid: Count of in-context citations to synthesize.
        invalid: Count of out-of-context citations to synthesize.
        entities: The plan's resolved entities (defaults to the blocks' tickers).

    Returns:
        A :class:`~fde_rag.pipeline.QueryOutcome`.
    """
    tickers = entities if entities is not None else [b.ticker for b in blocks]
    plan = QueryPlan(entities=tickers)
    chunk_ids = frozenset(s.row for b in blocks for s in b.rows)  # only membership count matters here
    ctx = AssembledContext(
        text="" if abstain else "ctx",
        blocks=blocks,
        chunk_ids=frozenset(str(c) for c in chunk_ids),
        plan=plan,
        abstain=abstain,
        reason="no company" if abstain else None,
    )
    valid_cites = [
        Citation(claim="c", chunk_id=f"v{i}", ticker="X", filing_type="10-K", calendar_year=2023)
        for i in range(valid)
    ]
    invalid_cites = [SourceRef(claim="c", chunk_id=f"bad{i}") for i in range(invalid)]
    result = GenerationResult(
        answer=Answer(answer="a", sources=[], abstained=model_abstained, coverage_notes=None),
        valid_citations=valid_cites,
        invalid_citations=invalid_cites,
        called=called,
        model=None if not called else "test",
        usage=None,
        cost_usd=None,
        latency_s=None,
        reason="no company" if abstain else None,
    )
    return QueryOutcome(plan=plan, ctx=ctx, result=result)


# --- entity coverage ---------------------------------------------------------------------------

def test_entity_coverage_all_present() -> None:
    """All expected entities have a block -> rate 1.0, nothing missing."""
    outcome = _outcome([_block("AAPL", [0], 100), _block("TSLA", [1], 100), _block("JPM", [2], 100)])
    cov = metrics.entity_coverage(outcome, ["AAPL", "TSLA", "JPM"])
    assert cov.rate == 1.0
    assert cov.missing == []


def test_entity_coverage_one_missing() -> None:
    """An expected entity with no block is reported missing and drags the rate to 2/3."""
    outcome = _outcome([_block("AAPL", [0], 100), _block("TSLA", [1], 100)])
    cov = metrics.entity_coverage(outcome, ["AAPL", "TSLA", "JPM"])
    assert cov.missing == ["JPM"]
    assert abs(cov.rate - 2 / 3) < 1e-9


# --- coverage balance --------------------------------------------------------------------------

def test_coverage_balance_even() -> None:
    """Equal token shares give a balance ratio of 1.0 and not-starved."""
    outcome = _outcome([_block("AAPL", [0], 1000), _block("TSLA", [1], 1000), _block("JPM", [2], 1000)])
    bal = metrics.coverage_balance(outcome)
    assert bal.balance_ratio == 1.0
    assert bal.not_starved is True
    assert bal.min_chunks == 1


def test_coverage_balance_skewed() -> None:
    """A starved entity (far fewer tokens) pulls the balance ratio below 1.0."""
    outcome = _outcome([_block("AAPL", [0, 1], 1900), _block("JPM", [2], 100)])
    bal = metrics.coverage_balance(outcome)
    assert bal.min_used_tokens == 100
    assert bal.balance_ratio < 1.0
    assert bal.not_starved is True  # still got its one-chunk floor


def test_coverage_balance_single_entity() -> None:
    """One entity is never 'starved by another' -> ratio pinned to 1.0."""
    outcome = _outcome([_block("AAPL", [0], 500)])
    bal = metrics.coverage_balance(outcome)
    assert bal.entity_count == 1
    assert bal.balance_ratio == 1.0


# --- section routing precision -----------------------------------------------------------------

def test_section_precision_all_on_section() -> None:
    """Every retrieved chunk is from a routed section -> precision 1.0."""
    chunks = [_chunk("a", "AAPL", "Risk Factors"), _chunk("b", "AAPL", "Risk Factors")]
    outcome = _outcome([_block("AAPL", [0, 1], 200)])
    prec = metrics.section_routing_precision(outcome, _bundle(chunks), ["Risk Factors"])
    assert prec is not None
    assert prec.precision == 1.0


def test_section_precision_mixed() -> None:
    """An off-section chunk (boilerplate Business) drops precision to 1/2."""
    chunks = [_chunk("a", "AAPL", "Risk Factors"), _chunk("b", "AAPL", "Business")]
    outcome = _outcome([_block("AAPL", [0, 1], 200)])
    prec = metrics.section_routing_precision(outcome, _bundle(chunks), ["Risk Factors"])
    assert prec is not None
    assert prec.precision == 0.5


def test_section_precision_not_applicable() -> None:
    """No expected sections (an abstention row) -> None, not a 0 that would skew the mean."""
    outcome = _outcome([], abstain=True, called=False)
    prec = metrics.section_routing_precision(outcome, _bundle([]), [])
    assert prec is None


# --- citation validity -------------------------------------------------------------------------

def test_citation_validity_all_valid() -> None:
    """Every citation is in-context -> rate 1.0."""
    outcome = _outcome([_block("AAPL", [0], 100)], valid=3, invalid=0)
    cv = metrics.citation_validity(outcome)
    assert cv.rate == 1.0


def test_citation_validity_some_invalid() -> None:
    """An out-of-context citation drops the rate to 2/3."""
    outcome = _outcome([_block("AAPL", [0], 100)], valid=2, invalid=1)
    cv = metrics.citation_validity(outcome)
    assert abs(cv.rate - 2 / 3) < 1e-9


def test_citation_validity_none_emitted() -> None:
    """No citations at all -> rate None (not 0), so the metric isn't diluted."""
    outcome = _outcome([_block("AAPL", [0], 100)], valid=0, invalid=0)
    cv = metrics.citation_validity(outcome)
    assert cv.rate is None


# --- abstention --------------------------------------------------------------------------------

def test_abstention_retrieval_correct() -> None:
    """A retrieval abstention (no call) on a should-abstain question is correct."""
    outcome = _outcome([], abstain=True, called=False)
    ab = metrics.abstention_outcome(outcome, should_abstain=True)
    assert ab.abstained is True
    assert ab.correct is True


def test_abstention_model_correct() -> None:
    """A model abstention (called, answer.abstained) on a should-abstain question is correct."""
    outcome = _outcome([_block("AAPL", [0], 100)], called=True, model_abstained=True)
    ab = metrics.abstention_outcome(outcome, should_abstain=True)
    assert ab.abstained is True
    assert ab.correct is True


def test_abstention_answered_when_it_should() -> None:
    """A real answer on a should-NOT-abstain question is correct (didn't over-decline)."""
    outcome = _outcome([_block("AAPL", [0], 100)], called=True, model_abstained=False)
    ab = metrics.abstention_outcome(outcome, should_abstain=False)
    assert ab.abstained is False
    assert ab.correct is True


# --- single call -------------------------------------------------------------------------------

def test_single_call_one_for_answer() -> None:
    """Exactly one call on a non-abstaining question passes."""
    sc = metrics.single_call(observed_calls=1, should_abstain_via_retrieval=False)
    assert sc.expected_calls == 1
    assert sc.ok is True


def test_single_call_zero_for_retrieval_abstain() -> None:
    """Zero calls on a retrieval abstention passes; one would fail."""
    assert metrics.single_call(0, should_abstain_via_retrieval=True).ok is True
    assert metrics.single_call(1, should_abstain_via_retrieval=True).ok is False


def test_single_call_two_is_a_violation() -> None:
    """Two generation calls is the disqualifying violation."""
    assert metrics.single_call(2, should_abstain_via_retrieval=False).ok is False


# --- junk rate ---------------------------------------------------------------------------------

def test_junk_rate_clean() -> None:
    """No empty-pointer chunk retrieved -> rate 0.0."""
    chunks = [_chunk("a", "AAPL", "Risk Factors"), _chunk("b", "AAPL", "MD&A")]
    outcome = _outcome([_block("AAPL", [0, 1], 200)])
    jr = metrics.junk_rate(outcome, _bundle(chunks))
    assert jr.rate == 0.0


def test_junk_rate_flags_empty_pointer() -> None:
    """An empty-pointer chunk that leaked in is counted."""
    chunks = [_chunk("a", "AAPL", "Risk Factors"), _chunk("b", "AAPL", "Risk Factors", is_empty_pointer=True)]
    outcome = _outcome([_block("AAPL", [0, 1], 200)])
    jr = metrics.junk_rate(outcome, _bundle(chunks))
    assert jr.junk == 1
    assert jr.rate == 0.5

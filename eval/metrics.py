"""Tier-1 eval metrics: deterministic, structural, computed off one ``QueryOutcome``.

These are the foundation of the eval (S11). Each function is pure: it reads a
:class:`~fde_rag.pipeline.QueryOutcome` (and, where a metric needs chunk metadata, the
:class:`~fde_rag.index.IndexBundle` the outcome was retrieved against) and returns a small result
object. No LLM judge runs here, so the numbers are exact and identical run-to-run. ``run_eval.py``
calls these once per question; ``test_s11_metrics.py`` calls them on synthetic outcomes so the metric
logic is verified independently of a live pipeline run.

The framing these metrics earn (see docs/EVAL_NOTES.md): coverage and balance are structural
invariants of the assembly budget, not sampled scores, so they hold at any corpus size. Citation
validity is deterministic faithfulness. Section precision is an honest proxy for relevance, owned as a
proxy because true relevance needs labels the build doesn't have (OD-31).

Note:
    Numeric faithfulness (every number a substring of its cited chunk) is the one Tier-1 metric not
    implemented here: it depends on the H2 numeric guard, which isn't built yet. It's deferred and
    noted in EVAL_NOTES, not faked. Citation validity is the shipped deterministic-faithfulness metric.
"""

from __future__ import annotations

from dataclasses import dataclass

from fde_rag.config import Chunk
from fde_rag.index import IndexBundle
from fde_rag.pipeline import QueryOutcome


@dataclass(frozen=True)
class EntityCoverage:
    """Per-entity coverage of one question's assembled context.

    Attributes:
        covered: Expected tickers that appear as a block in the assembled context.
        missing: Expected tickers with no block (starved or unresolved).
        rate: ``len(covered) / len(expected)``; ``1.0`` when nothing was expected (vacuous).
    """

    covered: list[str]
    missing: list[str]
    rate: float


@dataclass(frozen=True)
class CoverageBalance:
    """Whether the per-entity budget split left any entity starved.

    Attributes:
        entity_count: Number of entity blocks in the context.
        min_chunks: Fewest chunks any single entity got (the starvation signal).
        min_used_tokens: Fewest tokens any single entity's block filled.
        mean_used_tokens: Mean tokens filled across entities.
        balance_ratio: ``min_used_tokens / mean_used_tokens`` (1.0 = perfectly even, lower = skewed);
            ``1.0`` for zero or one entity (nothing to starve).
        not_starved: True when every entity got at least one chunk (the one-chunk floor held).
    """

    entity_count: int
    min_chunks: int
    min_used_tokens: int
    mean_used_tokens: float
    balance_ratio: float
    not_starved: bool


@dataclass(frozen=True)
class SectionPrecision:
    """Fraction of retrieved chunks whose section is one the question routed to.

    Attributes:
        on_section: Retrieved chunks whose ``section_canonical`` is in the expected set.
        total: Total retrieved chunks.
        precision: ``on_section / total``; ``1.0`` when no chunks were retrieved.
    """

    on_section: int
    total: int
    precision: float


@dataclass(frozen=True)
class CitationValidity:
    """Deterministic faithfulness: did the model cite real, in-context chunks.

    Attributes:
        valid: Citations whose ``chunk_id`` is in the assembled context (enriched).
        invalid: Citations whose ``chunk_id`` is not in the context (surfaced, never trusted).
        rate: ``valid / (valid + invalid)``; ``None`` when the answer emitted no citations at all
            (an abstention, or a local model that returned none) so the metric isn't diluted by zero.
    """

    valid: int
    invalid: int
    rate: float | None


@dataclass(frozen=True)
class AbstentionOutcome:
    """Did the system abstain when it should have, and answer when it should have.

    Attributes:
        abstained: True when no model call was made (retrieval abstention) or the call returned
            ``answer.abstained``.
        should_abstain: The label for this question.
        correct: ``abstained == should_abstain``.
    """

    abstained: bool
    should_abstain: bool
    correct: bool


@dataclass(frozen=True)
class SingleCall:
    """Single-call compliance for one question (the hard gate).

    Attributes:
        observed_calls: Generation calls actually made for this question (counted by the runner).
        expected_calls: 0 when the question should abstain via retrieval, else 1.
        ok: ``observed_calls == expected_calls``.
    """

    observed_calls: int
    expected_calls: int
    ok: bool


@dataclass(frozen=True)
class JunkRate:
    """Whether any chunk that should never be retrieved leaked into the context.

    iXBRL tag soup and TOC rows are dropped at ingest (S2/S3), so they can't be retrieved; the only
    retrievable junk flag left on a :class:`~fde_rag.config.Chunk` is ``is_empty_pointer`` ("no
    material changes" quarterly risk sections), which normal retrieval excludes. This metric checks
    that exclusion held.

    Attributes:
        junk: Retrieved chunks flagged ``is_empty_pointer``.
        total: Total retrieved chunks.
        rate: ``junk / total``; ``0.0`` when no chunks were retrieved.
    """

    junk: int
    total: int
    rate: float


def retrieved_chunks(outcome: QueryOutcome, bundle: IndexBundle) -> list[Chunk]:
    """Collect every chunk assembled into one question's context, across all entity blocks.

    Args:
        outcome: The pipeline result for one question.
        bundle: The index the outcome was retrieved against (maps a block's row to its chunk).

    Returns:
        The chunks in ``outcome.ctx.blocks``, in block-then-rrf order. Empty on abstention.
    """
    return [
        bundle.chunks[scored.row]
        for block in outcome.ctx.blocks
        for scored in block.rows
    ]


def entity_coverage(outcome: QueryOutcome, expected_entities: list[str]) -> EntityCoverage:
    """Measure whether every asked-about entity made it into the assembled context.

    The headline retrieval metric. Coverage is a structural invariant of the equal-share budget with
    a one-chunk floor, so an expected entity that resolved is in the context by construction; a miss
    means the entity didn't resolve (alias gap), not that the budget starved it.

    Args:
        outcome: The pipeline result for one question.
        expected_entities: The tickers the context must cover (from the question's labels).

    Returns:
        The :class:`EntityCoverage` (covered, missing, rate).
    """
    expected = list(dict.fromkeys(expected_entities))  # de-dup, keep order
    retrieved = {block.ticker for block in outcome.ctx.blocks}
    covered = [t for t in expected if t in retrieved]
    missing = [t for t in expected if t not in retrieved]
    rate = len(covered) / len(expected) if expected else 1.0
    return EntityCoverage(covered=covered, missing=missing, rate=rate)


def coverage_balance(outcome: QueryOutcome) -> CoverageBalance:
    """Measure whether the budget split left any entity crowded out by another.

    Reads ``used_tokens`` and chunk counts straight off the per-entity blocks. The one-chunk floor
    and equal shares are what make this pass regardless of corpus size; the metric confirms the
    invariant held on this question rather than re-deriving it.

    Args:
        outcome: The pipeline result for one question.

    Returns:
        The :class:`CoverageBalance`. For zero or one entity, ``balance_ratio`` is ``1.0`` and
        ``not_starved`` reflects whether that one entity got a chunk.
    """
    blocks = outcome.ctx.blocks
    if not blocks:
        return CoverageBalance(
            entity_count=0,
            min_chunks=0,
            min_used_tokens=0,
            mean_used_tokens=0.0,
            balance_ratio=1.0,
            not_starved=False,
        )
    chunk_counts = [len(block.rows) for block in blocks]
    used = [block.used_tokens for block in blocks]
    min_used = min(used)
    mean_used = sum(used) / len(used)
    balance_ratio = min_used / mean_used if mean_used > 0 else 1.0
    if len(blocks) == 1:
        balance_ratio = 1.0
    return CoverageBalance(
        entity_count=len(blocks),
        min_chunks=min(chunk_counts),
        min_used_tokens=min_used,
        mean_used_tokens=mean_used,
        balance_ratio=balance_ratio,
        not_starved=min(chunk_counts) >= 1,
    )


def section_routing_precision(
    outcome: QueryOutcome,
    bundle: IndexBundle,
    expected_sections: list[str],
) -> SectionPrecision | None:
    """Measure what fraction of retrieved chunks came from a section the question routed to.

    A proxy for relevance, not relevance itself: it asks "did the section filter land the chunks where
    the intent pointed," which is cheap and label-free, but a chunk in the right section can still be
    off-topic. True relevance needs per-query labels the build scopes out (OD-31). Returns ``None``
    when the question has no expected sections (e.g. an abstention row), so the metric isn't averaged
    over questions it doesn't apply to.

    Args:
        outcome: The pipeline result for one question.
        bundle: The index the outcome was retrieved against.
        expected_sections: Canonical section names the question's intent routes to.

    Returns:
        The :class:`SectionPrecision`, or ``None`` when ``expected_sections`` is empty.
    """
    if not expected_sections:
        return None
    expected = set(expected_sections)
    chunks = retrieved_chunks(outcome, bundle)
    if not chunks:
        return SectionPrecision(on_section=0, total=0, precision=1.0)
    on_section = sum(1 for c in chunks if c.section_canonical in expected)
    return SectionPrecision(
        on_section=on_section,
        total=len(chunks),
        precision=on_section / len(chunks),
    )


def citation_validity(outcome: QueryOutcome) -> CitationValidity:
    """Measure whether the model cited real chunks that are in the assembled context.

    This is the build's non-LLM faithfulness number: every citation's ``chunk_id`` is checked for
    set-membership in the context post-generation, so a fabricated or out-of-context citation lands in
    ``invalid_citations`` and drags the rate down. Exact and reproducible, where an LLM faithfulness
    judge drifts run-to-run.

    Args:
        outcome: The pipeline result for one question.

    Returns:
        The :class:`CitationValidity`. ``rate`` is ``None`` when no citations were emitted at all.
    """
    valid = len(outcome.result.valid_citations)
    invalid = len(outcome.result.invalid_citations)
    total = valid + invalid
    rate = valid / total if total else None
    return CitationValidity(valid=valid, invalid=invalid, rate=rate)


def abstention_outcome(outcome: QueryOutcome, should_abstain: bool) -> AbstentionOutcome:
    """Check whether the system declined exactly when the answer isn't in the filings.

    Abstention is two paths folded into one signal: a retrieval abstention makes no model call
    (``result.called`` is False), a model abstention returns ``answer.abstained`` True. Either counts
    as abstaining.

    Args:
        outcome: The pipeline result for one question.
        should_abstain: The label (True when "not in the filings" is the right answer).

    Returns:
        The :class:`AbstentionOutcome` (abstained, should_abstain, correct).
    """
    abstained = (not outcome.result.called) or outcome.result.answer.abstained
    return AbstentionOutcome(
        abstained=abstained,
        should_abstain=should_abstain,
        correct=abstained == should_abstain,
    )


def single_call(observed_calls: int, should_abstain_via_retrieval: bool) -> SingleCall:
    """Check the one generation call fired exactly once (or zero on a retrieval abstention).

    The runner counts the calls by wrapping the generator; this function turns that count into a
    pass/fail against the expectation. It's the hard gate: more than the expected number of calls is
    the disqualifying single-call violation.

    Args:
        observed_calls: Generation calls the runner counted for this question.
        should_abstain_via_retrieval: True when the question abstains before any model call (no corpus
            entity), so the expectation is zero calls; otherwise one.

    Returns:
        The :class:`SingleCall` (observed, expected, ok).
    """
    expected = 0 if should_abstain_via_retrieval else 1
    return SingleCall(
        observed_calls=observed_calls,
        expected_calls=expected,
        ok=observed_calls == expected,
    )


def junk_rate(outcome: QueryOutcome, bundle: IndexBundle) -> JunkRate:
    """Check that no excluded-junk chunk leaked into the assembled context.

    Args:
        outcome: The pipeline result for one question.
        bundle: The index the outcome was retrieved against.

    Returns:
        The :class:`JunkRate` (junk count, total, rate). Should be ``0.0`` on every question.
    """
    chunks = retrieved_chunks(outcome, bundle)
    if not chunks:
        return JunkRate(junk=0, total=0, rate=0.0)
    junk = sum(1 for c in chunks if c.is_empty_pointer)
    return JunkRate(junk=junk, total=len(chunks), rate=junk / len(chunks))

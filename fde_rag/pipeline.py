"""S9 orchestrator: stitch analyze -> assemble -> generate into one pure call.

This is the Streamlit-free seam the front-end and the eval runner both reuse, so the four-step
wiring lives in one tested place instead of being re-inlined behind a Streamlit callback. It adds
no logic to the answer path: it orders the existing steps and bundles their outputs to render.

The single-call invariant runs straight through here. ``answer_question`` makes exactly one
``generate_answer`` call on a resolved question and zero on abstention, and it makes no other model
call. It catches nothing on purpose: an ``assemble_context`` ``RuntimeError`` (retrieval backend
down) and a ``generate_answer`` ``GenerationError`` (generation service down) both propagate so the
app can tell those outages apart from a clean "the corpus doesn't cover this" abstention. Swallowing
either here would let a network failure masquerade as a confident "not found," which in this domain
is the disqualifying move.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fde_rag.config import (
    MEMORY_BUDGET_TOKENS,
    MEMORY_MAX_TURNS,
    QueryPlan,
    QueryResolution,
    Settings,
)
from fde_rag.generate import GenerationResult, Generator, generate_answer
from fde_rag.index import IndexBundle
from fde_rag.ingest import count_tokens
from fde_rag.retrieve import (
    AssembledContext,
    InvertedIndex,
    analyze_query,
    assemble_context,
)


@dataclass(frozen=True)
class Turn:
    """One completed question/answer exchange, stored in the conversation history (S10 Stage B).

    The app appends one of these after every answer (including abstentions, which carry empty
    ``entities``). ``entities`` is the resolved ticker list that drove that turn's retrieval; it's
    what entity carry-forward inherits when a followup names no company. The answer prose is kept so
    a later turn can resolve "its / they" against what was actually discussed, but it's fed to the
    model as non-citable memory, never as a source (OD-29).

    Attributes:
        question: The question text the user asked that turn.
        answer: The answer prose returned (or the abstention message).
        entities: The resolved tickers that drove retrieval that turn (empty on abstention).
    """

    question: str
    answer: str
    entities: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class QueryOutcome:
    """Everything the UI (or the eval runner) needs to render one question's result.

    ``plan`` is also reachable as ``ctx.plan``; it's returned explicitly so the sidebar code stays
    obvious. ``ctx.blocks`` feeds the per-entity coverage panel and ``result.*`` feeds the
    answer / sources / cost readout.

    Attributes:
        plan: The QueryPlan that drove retrieval (entities, sections, years, the flags, resolution).
        ctx: The AssembledContext (per-entity blocks, the chunk_id membership set, abstain/reason).
        result: The GenerationResult from the one call (or the no-call abstention).
        entities_inherited: True when a zero-entity followup inherited the prior turn's entities via
            carry-forward (S10 Stage B). Default False, so S9's ``QueryOutcome(plan, ctx, result)``
            callers and tests are unaffected.
    """

    plan: QueryPlan
    ctx: AssembledContext
    result: GenerationResult
    entities_inherited: bool = False


def _last_entities(history: list[Turn]) -> list[str]:
    """Return the most recent turn's resolved entities, scanning newest-first.

    The carry-forward anchor: a zero-entity followup ("how about its revenue?") inherits these so
    retrieval fires on the company the user is still talking about, with no pronoun parser (OD-28).

    Args:
        history: The conversation history, oldest first.

    Returns:
        A copy of the newest non-empty entity list, or ``[]`` if no turn resolved an entity.
    """
    for turn in reversed(history):
        if turn.entities:
            return list(turn.entities)
    return []


def _build_memory_text(history: list[Turn]) -> str:
    """Render the most-recent turns into a bounded memory string for the single call.

    Keeps at most ``MEMORY_MAX_TURNS`` recent turns, then drops them oldest-first until the rendered
    text fits ``MEMORY_BUDGET_TOKENS``. The token count uses :func:`fde_rag.ingest.count_tokens` (the
    same o200k_base encoding as ``chunk.token_count``), so the memory cap and the 48K context budget
    are one unit and "additive to 48K" compares like with like (OD-29). The budget is additive, not
    carved from the retrieval budget, so memory never starves multi-entity coverage.

    Args:
        history: The conversation history, oldest first.

    Returns:
        The rendered, bounded memory text (``""`` when there are no turns to include).
    """
    rendered = [f"Q: {turn.question}\nA: {turn.answer}" for turn in history[-MEMORY_MAX_TURNS:]]
    while rendered and count_tokens("\n\n".join(rendered)) > MEMORY_BUDGET_TOKENS:
        rendered.pop(0)  # trim oldest-first so the freshest turn always survives
    return "\n\n".join(rendered)


def answer_question(
    question: str,
    bundle: IndexBundle,
    inv: InvertedIndex,
    settings: Settings,
    history: list[Turn] | None = None,
    generator: Generator | None = None,
) -> QueryOutcome:
    """Run one question through analyze -> assemble -> generate and bundle the pieces to render.

    Calls :func:`~fde_rag.retrieve.analyze_query`, then
    :func:`~fde_rag.retrieve.assemble_context` (which embeds the query once, the only online
    retrieval touch), then :func:`~fde_rag.generate.generate_answer` exactly once. The ``generator``
    arg threads straight to ``generate_answer`` so a test can inject a fake and pin the single-call
    count offline; production leaves it ``None`` and lets ``generate_answer`` pick the mode adapter.
    Makes no second model call and catches nothing: ``assemble_context``'s ``RuntimeError`` and
    ``generate_answer``'s ``GenerationError`` propagate, and the app turns each into its own message.
    Abstention is not an exception: it comes back as ``result.called == False``.

    With ``history`` (S10 Stage B), two non-LLM things happen before retrieval. If the question
    resolved no entities, the most recent prior turn's entities are inherited (carry-forward), so a
    followup like "how about its revenue?" retrieves on the company the user is still discussing.
    And the recent turns are rendered into a bounded memory string passed to the single call as
    non-citable context. This stays pure and stateless: it reads ``history``, it never stores it (the
    app owns the session state). ``history=None`` reproduces the no-memory behavior exactly, so S9
    and the eval runner are unaffected.

    Args:
        question: The raw question text (non-empty; the app guards empty input before calling).
        bundle: The loaded index bundle.
        inv: The inverted index built from ``bundle.chunks``.
        settings: Runtime settings (mode, embed backend, ollama host, key).
        history: Prior turns, oldest first (S10 Stage B). ``None`` or empty is the single-shot path.
        generator: Optional injected Generator (tests). Defaults to the mode-selected adapter.

    Returns:
        The :class:`QueryOutcome` (plan + ctx + result + the ``entities_inherited`` flag).

    Raises:
        RuntimeError: ``assemble_context``'s ``embed_query`` failed after backoff (retrieval down).
        GenerationError: The one generation call failed or returned unusable output.
    """
    plan = analyze_query(question, inv)
    entities_inherited = False
    memory_text = ""
    if history:
        if not plan.entities:
            prior = _last_entities(history)
            if prior:
                # Carry the inherited entities into resolution too, not just plan.entities. The
                # original analyze_query saw no company in the pronoun followup, so resolution.resolved
                # is empty; without this the QueryPlan sidebar would show "Entities: AAPL" next to
                # "Resolved: (none)" on every carry-forward turn, which reads as a bug in the demo.
                plan = plan.model_copy(
                    update={"entities": prior, "resolution": QueryResolution(resolved=list(prior))}
                )
                entities_inherited = True
        memory_text = _build_memory_text(history)
    ctx = assemble_context(question, plan, bundle, inv, settings)
    result = generate_answer(question, ctx, bundle, settings, generator=generator, memory_text=memory_text)
    return QueryOutcome(plan=plan, ctx=ctx, result=result, entities_inherited=entities_inherited)

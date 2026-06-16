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

from dataclasses import dataclass

from fde_rag.config import QueryPlan, Settings
from fde_rag.generate import GenerationResult, Generator, generate_answer
from fde_rag.index import IndexBundle
from fde_rag.retrieve import (
    AssembledContext,
    InvertedIndex,
    analyze_query,
    assemble_context,
)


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
    """

    plan: QueryPlan
    ctx: AssembledContext
    result: GenerationResult


def answer_question(
    question: str,
    bundle: IndexBundle,
    inv: InvertedIndex,
    settings: Settings,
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

    Args:
        question: The raw question text (non-empty; the app guards empty input before calling).
        bundle: The loaded index bundle.
        inv: The inverted index built from ``bundle.chunks``.
        settings: Runtime settings (mode, embed backend, ollama host, key).
        generator: Optional injected Generator (tests). Defaults to the mode-selected adapter.

    Returns:
        The :class:`QueryOutcome` (plan + ctx + result).

    Raises:
        RuntimeError: ``assemble_context``'s ``embed_query`` failed after backoff (retrieval down).
        GenerationError: The one generation call failed or returned unusable output.
    """
    plan = analyze_query(question, inv)
    ctx = assemble_context(question, plan, bundle, inv, settings)
    result = generate_answer(question, ctx, bundle, settings, generator=generator)
    return QueryOutcome(plan=plan, ctx=ctx, result=result)

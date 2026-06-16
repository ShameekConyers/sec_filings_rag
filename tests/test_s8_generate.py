"""S8 golden tests: the single grounded generation call, citation membership, and the failure paths.

Cases A-D and G are offline via a fake ``Generator`` that returns a canned ``Answer``, so the real
``generate_answer`` orchestration (abstain short-circuit, membership partition, usage/cost/latency,
single-call counting) runs with no network and no key. A counting spy proves the call count is
exactly 1 on a resolved question and exactly 0 on abstention. Case E (live Anthropic) is skipped
without ``ANTHROPIC_API_KEY`` + Ollama; Case F (local Ollama) is skipped when Ollama is down. None of
these makes more than one generation call.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import pytest

from fde_rag.config import (
    LIVE_GEN_MODEL,
    LOCAL_GEN_MODEL,
    OLLAMA_HOST,
    PROMPT_PATH,
    Answer,
    Citation,
    QueryPlan,
    Settings,
    SourceRef,
)
from fde_rag.generate import (
    GenerationError,
    GenUsage,
    _select_generator,
    generate_answer,
    get_prompt,
    load_prompt_template,
    render_user_content,
)
from fde_rag.index import IndexBundle, load_index
from fde_rag.retrieve import (
    AssembledContext,
    analyze_query,
    assemble_context,
    build_inverted_index,
)

_B1_QUESTION = "What are the primary risk factors facing Apple, Tesla, and JPMorgan?"


# --- Fixtures and fakes ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bundle() -> IndexBundle:
    """Load the committed index once for the module (offline, re-fits BM25).

    Returns:
        The loaded :class:`fde_rag.index.IndexBundle`.
    """
    return load_index()


def _hand_ctx(bundle: IndexBundle, n: int = 3) -> AssembledContext:
    """Build a non-abstain context from the first ``n`` real chunks (no retrieval, no embedding).

    S8 only reads ``ctx.text`` / ``ctx.chunk_ids`` / ``ctx.abstain`` / ``ctx.reason``, so a hand-built
    context with real chunk_ids exercises the whole orchestration offline. Real chunk_ids let the
    membership check and citation enrichment hit ``bundle.id_to_row``.

    Args:
        bundle: The loaded index bundle.
        n: How many leading chunks to include.

    Returns:
        A resolved :class:`AssembledContext` over the first ``n`` chunks.
    """
    chunks = bundle.chunks[:n]
    text = "\n\n".join(
        f"=== SOURCE [{c.chunk_id}] {c.company} | {c.filing_type} {c.fiscal_label} ===\n{c.body_text[:200]}"
        for c in chunks
    )
    plan = QueryPlan(entities=[c.ticker for c in chunks])
    return AssembledContext(
        text=text,
        blocks=[],
        chunk_ids=frozenset(c.chunk_id for c in chunks),
        plan=plan,
        abstain=False,
        reason=None,
    )


def _abstain_ctx() -> AssembledContext:
    """Build an abstain context (no issuer named), the no-call trigger.

    Returns:
        An :class:`AssembledContext` with ``abstain=True`` and a reason.
    """
    return AssembledContext(
        text="",
        blocks=[],
        chunk_ids=frozenset(),
        plan=QueryPlan(),
        abstain=True,
        reason="No company in the corpus was named in the question.",
    )


class FakeGenerator:
    """A fake :class:`~fde_rag.generate.Generator` that returns a canned answer and counts calls."""

    def __init__(self, answer: Answer, usage: GenUsage, model: str = "fake-model") -> None:
        """Store the canned response.

        Args:
            answer: The :class:`~fde_rag.config.Answer` to return.
            usage: The :class:`~fde_rag.generate.GenUsage` to return.
            model: The model id this fake reports.
        """
        self.model = model
        self._answer = answer
        self._usage = usage
        self.calls = 0
        self.last_system: str | None = None
        self.last_user: str | None = None

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Record the call and return the canned answer + usage.

        Args:
            system: The system prompt passed in.
            user_content: The fenced user message passed in.
            schema: The answer schema type (unused by the fake).

        Returns:
            The canned ``(Answer, GenUsage)``.
        """
        self.calls += 1
        self.last_system = system
        self.last_user = user_content
        return self._answer, self._usage


class RaisingGenerator:
    """A fake generator that raises a preset exception on the one call, to test failure paths."""

    model = "fake-model"

    def __init__(self, exc: Exception) -> None:
        """Store the exception to raise.

        Args:
            exc: The exception ``generate`` raises.
        """
        self._exc = exc
        self.calls = 0

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Count the attempt and raise.

        Args:
            system: Unused.
            user_content: Unused.
            schema: Unused.

        Raises:
            Exception: The preset exception (no re-call after it).
        """
        self.calls += 1
        raise self._exc


class CountingGenerator:
    """Wraps a real generator to count calls for the live/local smoke tests."""

    def __init__(self, inner: object) -> None:
        """Wrap an inner generator.

        Args:
            inner: The real :class:`~fde_rag.generate.Generator` to delegate to.
        """
        self._inner = inner
        self.model = inner.model  # type: ignore[attr-defined]
        self.calls = 0

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Count and delegate.

        Args:
            system: The system prompt.
            user_content: The fenced user message.
            schema: The answer schema type.

        Returns:
            The inner generator's ``(Answer, GenUsage)``.
        """
        self.calls += 1
        return self._inner.generate(system, user_content, schema)  # type: ignore[attr-defined]


def _ollama_up(host: str, model_prefix: str) -> bool:
    """Probe whether Ollama is reachable on ``host`` with a model whose name starts with the prefix.

    Args:
        host: The Ollama base URL.
        model_prefix: The model name prefix to look for (e.g. ``"llama3.1"``).

    Returns:
        ``True`` if the tags endpoint answers and lists a matching model; ``False`` on any error.
    """
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return False
    return any(model.get("name", "").startswith(model_prefix) for model in tags.get("models", []))


# --- Case A: abstention short-circuit (offline, no Generator call) --------------------------------


def test_a_abstain_makes_no_call(bundle: IndexBundle) -> None:
    """An abstain context returns called=False, abstained=True, carries the reason, calls nothing."""
    ctx = _abstain_ctx()
    spy = FakeGenerator(Answer(answer="unused"), GenUsage(input_tokens=1, output_tokens=1))
    result = generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="live"), generator=spy)

    assert result.called is False
    assert result.answer.abstained is True
    assert result.reason == ctx.reason
    assert result.answer.answer == ctx.reason
    assert result.model is None and result.usage is None and result.cost_usd is None
    assert result.latency_s is None
    assert spy.calls == 0


def test_a_abstain_reads_no_key(bundle: IndexBundle) -> None:
    """The abstain path short-circuits before Generator selection, so live mode needs no key."""
    ctx = _abstain_ctx()
    # No generator passed and no key set: if it didn't short-circuit, _select_generator would raise.
    result = generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="live", anthropic_api_key=None))
    assert result.called is False and result.answer.abstained is True


# --- Case B: one call, structured answer, usage + cost (offline, fake Generator) ------------------


def _answer_for(ctx: AssembledContext, extra_bogus: bool = False) -> Answer:
    """Build a canned Answer whose sources cite the context's chunk_ids (plus an optional bad id).

    Args:
        ctx: The context whose chunk_ids the answer cites.
        extra_bogus: When True, append one source with a chunk_id not in the context.

    Returns:
        A canned :class:`~fde_rag.config.Answer`.
    """
    ids = sorted(ctx.chunk_ids)
    sources = [SourceRef(claim=f"claim {i}", chunk_id=cid, quoted_span=f"span {i}") for i, cid in enumerate(ids)]
    if extra_bogus:
        sources.append(SourceRef(claim="bogus claim", chunk_id="NOT_A_REAL_CHUNK_ID", quoted_span="x"))
    return Answer(answer="A grounded comparison.", sources=sources, abstained=False, coverage_notes="thin")


def test_b_one_call_live_usage_and_cost(bundle: IndexBundle) -> None:
    """One call, structured answer, usage carried, sonnet-4-6 cost math in live mode."""
    ctx = _hand_ctx(bundle, n=3)
    usage = GenUsage(input_tokens=1000, output_tokens=500)
    spy = FakeGenerator(_answer_for(ctx), usage)
    result = generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="live", anthropic_api_key="x"), generator=spy)

    assert spy.calls == 1
    assert result.called is True
    assert result.answer.answer == "A grounded comparison."
    assert result.model == "fake-model"
    assert result.usage == usage
    assert result.latency_s is not None and result.latency_s >= 0.0
    expected = (1000 * 3 + 0 * 0.3 + 500 * 15) / 1e6
    assert result.cost_usd == pytest.approx(expected)


def test_b_local_mode_has_no_cost(bundle: IndexBundle) -> None:
    """In local mode the call still happens, but cost_usd is None (Ollama is keyless/local)."""
    ctx = _hand_ctx(bundle, n=2)
    spy = FakeGenerator(_answer_for(ctx), GenUsage(input_tokens=10, output_tokens=20))
    result = generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="local"), generator=spy)

    assert spy.calls == 1
    assert result.called is True
    assert result.cost_usd is None
    assert result.usage is not None


# --- Case C: citation partition + enrichment (offline) --------------------------------------------


def test_c_citation_membership_partition(bundle: IndexBundle) -> None:
    """Valid ids enrich into Citations from chunk metadata; an absent id stays a raw SourceRef."""
    ctx = _hand_ctx(bundle, n=2)
    answer = _answer_for(ctx, extra_bogus=True)
    spy = FakeGenerator(answer, GenUsage(input_tokens=5, output_tokens=5))
    result = generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="local"), generator=spy)

    assert len(result.valid_citations) == 2
    for citation in result.valid_citations:
        assert isinstance(citation, Citation)
        chunk = bundle.chunks[bundle.id_to_row[citation.chunk_id]]
        # Metadata is DERIVED from the cited chunk, not from the model.
        assert citation.ticker == chunk.ticker
        assert citation.filing_type == chunk.filing_type
        assert citation.calendar_year == chunk.calendar_year
        assert citation.section == chunk.section_canonical
        # claim / quoted_span carry over from the SourceRef the model emitted.
        source = next(s for s in answer.sources if s.chunk_id == citation.chunk_id)
        assert citation.claim == source.claim
        assert citation.quoted_span == source.quoted_span

    assert len(result.invalid_citations) == 1
    assert result.invalid_citations[0].chunk_id == "NOT_A_REAL_CHUNK_ID"
    assert isinstance(result.invalid_citations[0], SourceRef)


# --- Case D: prompt construction (offline, pure) --------------------------------------------------


def test_d_user_content_fences_context_and_question() -> None:
    """render_user_content wraps question and context in fences, context verbatim inside (file-backed)."""
    _, user_template = load_prompt_template(PROMPT_PATH)
    content = render_user_content(user_template, "Q?", "CTX-BODY-VERBATIM")
    assert "<question>" in content and "</question>" in content
    assert "<context>" in content and "</context>" in content
    assert "CTX-BODY-VERBATIM" in content
    assert content.index("<context>") < content.index("CTX-BODY-VERBATIM") < content.index("</context>")


def test_d_system_prompt_has_the_guard_rules() -> None:
    """The committed [SYSTEM] block carries the load-bearing rules: grounding, citation, numeric stance.

    Asserts only what the human's current prompt actually contains (S10 OD-25). Injection defense and
    entity boundaries are deferred to later prompt attempts, so they're not asserted here.
    """
    system, _ = load_prompt_template(PROMPT_PATH)
    assert "only answer questions from the retrieved context" in system
    assert "Cite every factual claim" in system
    assert "Never invent or guess a number" in system


def test_d_call_receives_system_and_fenced_context(bundle: IndexBundle) -> None:
    """generate_answer passes the file's [SYSTEM] block and the fenced ctx.text into the one call."""
    ctx = _hand_ctx(bundle, n=2)
    settings = Settings(mode="local")
    expected_system, _, _ = get_prompt(settings)
    spy = FakeGenerator(_answer_for(ctx), GenUsage(input_tokens=1, output_tokens=1))
    generate_answer(_B1_QUESTION, ctx, bundle, settings, generator=spy)
    assert spy.last_system == expected_system
    assert ctx.text in spy.last_user
    assert _B1_QUESTION in spy.last_user


# --- Case G: failure paths don't become a second call or a false abstain (offline) ----------------


def test_g_outage_raises_not_abstains(bundle: IndexBundle) -> None:
    """A generator that raises GenerationError surfaces it (service down), with one attempt only."""
    ctx = _hand_ctx(bundle, n=2)
    gen = RaisingGenerator(GenerationError("answer service unavailable: boom"))
    with pytest.raises(GenerationError):
        generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="live", anthropic_api_key="x"), generator=gen)
    assert gen.calls == 1  # no re-call to repair


def test_g_truncation_raises_not_abstains(bundle: IndexBundle) -> None:
    """A truncation signal is a GenerationError, not a second call and not abstention."""
    ctx = _hand_ctx(bundle, n=2)
    gen = RaisingGenerator(GenerationError("answer truncated; raise max_tokens"))
    with pytest.raises(GenerationError, match="truncated"):
        generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="local"), generator=gen)
    assert gen.calls == 1


def test_g_unknown_mode_raises_before_any_call(bundle: IndexBundle) -> None:
    """An unknown mode raises ValueError at Generator selection, with no call attempted."""
    ctx = _hand_ctx(bundle, n=2)
    with pytest.raises(ValueError, match="unknown mode"):
        generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="bogus"))


def test_g_unknown_mode_raises_even_with_injected_generator(bundle: IndexBundle) -> None:
    """An injected generator can't bypass the mode check; a bogus mode still raises ValueError."""
    ctx = _hand_ctx(bundle, n=2)
    spy = FakeGenerator(_answer_for(ctx), GenUsage(input_tokens=1, output_tokens=1))
    with pytest.raises(ValueError, match="unknown mode"):
        generate_answer(_B1_QUESTION, ctx, bundle, Settings(mode="bogus"), generator=spy)
    assert spy.calls == 0  # rejected before the one call


def test_g_live_validation_error_becomes_generation_error() -> None:
    """A truncated / non-conforming live response makes messages.parse raise ValidationError.

    The live adapter must turn that into a GenerationError (the contract: unparseable output is a
    parse failure surfaced as 'service unavailable', never an uncaught ValidationError). Offline: the
    real Anthropic client is swapped for one whose parse raises, so no network and no key are used.
    """
    from fde_rag.generate import _AnthropicGenerator

    gen = _AnthropicGenerator(api_key="unused", model=LIVE_GEN_MODEL)

    class _ParseRaises:
        """Stand-in client whose messages.parse raises ValidationError, like a truncated response."""

        def with_options(self, **_kwargs: object) -> "_ParseRaises":
            """Mirror client.with_options(max_retries=...), returning self for the parse chain."""
            return self

        @property
        def messages(self) -> "_ParseRaises":
            """Mirror client.messages, returning self so .parse(...) resolves on the same object."""
            return self

        def parse(self, **_kwargs: object) -> object:
            """Validate truncated JSON into Answer so pydantic raises the real ValidationError."""
            Answer.model_validate_json('{"answer": "partial')
            raise AssertionError("validate_json should have raised before this line")

    gen._client = _ParseRaises()  # type: ignore[assignment]
    with pytest.raises(GenerationError, match="truncated or unparseable"):
        gen.generate("system rules", "user content", Answer)


# --- Case E: live smoke + injection probe (online, skip if no key / Ollama) -----------------------


_HAS_KEY = bool(os.environ.get("ANTHROPIC_API_KEY"))
_OLLAMA_EMBED_UP = _ollama_up(OLLAMA_HOST, "nomic-embed-text")
_OLLAMA_LLAMA_UP = _ollama_up(OLLAMA_HOST, "llama3.1")


@pytest.mark.skipif(not (_HAS_KEY and _OLLAMA_EMBED_UP), reason="needs ANTHROPIC_API_KEY and Ollama embed")
def test_e_live_smoke(bundle: IndexBundle) -> None:
    """A real claude-sonnet-4-6 call on the B1 context returns a valid, cited Answer in one call.

    The live injection probe used to live here, but S10 (OD-25) defers injection defense to a later
    prompt attempt, so the committed prompt has no injection rule to probe yet. The probe returns with
    the attempt that adds the rule; this test now pins only the cited single-call smoke.
    """
    settings = Settings.from_env()
    settings = settings.model_copy(update={"mode": "live"})
    inv = build_inverted_index(bundle.chunks)
    plan = analyze_query(_B1_QUESTION, inv)
    ctx = assemble_context(_B1_QUESTION, plan, bundle, inv, settings)

    spy = CountingGenerator(_select_generator(settings))
    result = generate_answer(_B1_QUESTION, ctx, bundle, settings, generator=spy)

    assert spy.calls == 1
    assert result.called is True
    assert result.answer.abstained is False
    assert result.model == LIVE_GEN_MODEL
    assert len(result.valid_citations) >= 1
    assert all(c.chunk_id in ctx.chunk_ids for c in result.valid_citations)


# --- Case F: local smoke (online, skip if Ollama / llama down) ------------------------------------


@pytest.mark.skipif(not _OLLAMA_LLAMA_UP, reason="needs Ollama with llama3.1 pulled")
def test_f_local_smoke_parses(bundle: IndexBundle) -> None:
    """A real llama3.1:8b /api/chat call returns a parseable Answer in exactly one call."""
    settings = Settings(mode="local")
    ctx = _hand_ctx(bundle, n=2)
    spy = CountingGenerator(_select_generator(settings))
    result = generate_answer(_B1_QUESTION, ctx, bundle, settings, generator=spy)

    assert spy.calls == 1
    assert result.called is True
    assert result.model == LOCAL_GEN_MODEL
    assert isinstance(result.answer, Answer)

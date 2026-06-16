"""S9 golden tests: the pure orchestrator that wires analyze -> assemble -> generate.

These pin the contract `app.py` renders against, with the generator injected so they run offline
(no key). Ollama embeddings are the one standing local dependency, same as the S8 e2e test, because
`assemble_context` embeds the query once; the embed-failure case monkeypatches that single touch so
it needs nothing live. The `bundle` fixture is module-scoped, so the index load is paid once for the
file.

What's pinned here, and what isn't: the single-call invariant runs through the orchestrator (called
exactly once on a resolved question, zero on abstain), both outage paths propagate rather than
collapsing into a false abstention, and `app.py` imports without launching Streamlit. The B1
three-entity coverage assertion reads `ctx.blocks`, which is built before generation and is
independent of what the fake returns, so the fake needn't cite real ids; citation enrichment is
already pinned by S8's Case C and isn't re-tested here.
"""

from __future__ import annotations

import pytest

from fde_rag.config import Answer, QueryPlan, Settings, SourceRef
from fde_rag.generate import GenerationError, GenUsage
from fde_rag.index import IndexBundle, load_index
from fde_rag.pipeline import answer_question
from fde_rag.retrieve import build_inverted_index

_B1_QUESTION = "What are the primary risk factors facing Apple, Tesla, and JPMorgan, and how do they compare?"
_OUT_OF_CORPUS = "How is Rivian's revenue trending?"


@pytest.fixture(scope="module")
def bundle() -> IndexBundle:
    """Load the committed index once for the module (offline, re-fits BM25).

    Returns:
        The loaded :class:`fde_rag.index.IndexBundle`.
    """
    return load_index()


class FakeGenerator:
    """A fake :class:`~fde_rag.generate.Generator` that returns a canned answer and counts calls."""

    model = "fake-model"

    def __init__(self, answer: Answer | None = None) -> None:
        """Store the canned answer (a default valid one when not given).

        Args:
            answer: The :class:`~fde_rag.config.Answer` to return; a generic valid one by default.
        """
        self._answer = answer or Answer(answer="A grounded answer.", sources=[], abstained=False)
        self.calls = 0

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Count the call and return the canned answer + usage.

        Args:
            system: The system prompt (unused by the fake).
            user_content: The fenced user message (unused by the fake).
            schema: The answer schema type (unused by the fake).

        Returns:
            The canned ``(Answer, GenUsage)``.
        """
        self.calls += 1
        return self._answer, GenUsage(input_tokens=100, output_tokens=20)


class RaisingGenerator:
    """A fake generator that raises a preset exception on the one call, counting attempts."""

    model = "fake-model"

    def __init__(self, exc: Exception) -> None:
        """Store the exception to raise.

        Args:
            exc: The exception ``generate`` raises.
        """
        self._exc = exc
        self.calls = 0

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Count the attempt and raise the preset exception.

        Args:
            system: Unused.
            user_content: Unused.
            schema: Unused.

        Raises:
            Exception: The preset exception.
        """
        self.calls += 1
        raise self._exc


def test_b1_covers_three_entities_and_calls_once(bundle: IndexBundle) -> None:
    """B1 resolves all three issuers, each gets a non-empty block, and the call fires exactly once."""
    inv = build_inverted_index(bundle.chunks)
    settings = Settings(mode="local")
    fake = FakeGenerator()

    outcome = answer_question(_B1_QUESTION, bundle, inv, settings, generator=fake)

    tickers = {block.ticker for block in outcome.ctx.blocks}
    assert {"AAPL", "TSLA", "JPM"} <= tickers
    # The one-chunk floor guarantees no entity is ever empty.
    assert all(block.rows for block in outcome.ctx.blocks)
    assert outcome.result.called is True
    assert fake.calls == 1


def test_out_of_corpus_abstains_with_no_call(bundle: IndexBundle) -> None:
    """An out-of-corpus company abstains: no entity resolves, so zero generation calls fire."""
    inv = build_inverted_index(bundle.chunks)
    settings = Settings(mode="local")
    fake = FakeGenerator()

    outcome = answer_question(_OUT_OF_CORPUS, bundle, inv, settings, generator=fake)

    assert outcome.ctx.abstain is True
    assert outcome.result.called is False
    assert fake.calls == 0


def test_generation_error_propagates(bundle: IndexBundle) -> None:
    """A GenerationError from the one call propagates out, never collapsing into a clean result."""
    inv = build_inverted_index(bundle.chunks)
    settings = Settings(mode="local")
    raiser = RaisingGenerator(GenerationError("answer service unavailable"))

    with pytest.raises(GenerationError):
        answer_question(_B1_QUESTION, bundle, inv, settings, generator=raiser)
    assert raiser.calls == 1


def test_embed_failure_propagates_as_runtimeerror(bundle: IndexBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    """A resolved question whose query embedding fails lets the RuntimeError out (the owed S7-F2 test).

    This is render-matrix row 3: an embed outage must surface as "retrieval backend down," never as a
    false "the filings don't cover this." A refactor that swallowed it would break that distinction.
    """
    inv = build_inverted_index(bundle.chunks)
    settings = Settings(mode="local")

    def _boom(text: str, settings: Settings) -> object:
        raise RuntimeError("Ollama embeddings unavailable after backoff")

    # assemble_context embeds via the name bound into fde_rag.retrieve, so patch it there.
    monkeypatch.setattr("fde_rag.retrieve.embed_query", _boom)
    fake = FakeGenerator()

    with pytest.raises(RuntimeError):
        answer_question(_B1_QUESTION, bundle, inv, settings, generator=fake)
    # The generation call is never reached when retrieval is down.
    assert fake.calls == 0


def test_app_imports_without_launching() -> None:
    """`app.py` imports cleanly with no Streamlit side effects (logic lives in pipeline.py)."""
    import fde_rag.app as app

    assert hasattr(app, "main")

"""S10 Stage B golden tests: conversation memory, entity carry-forward, and the single-call invariant.

Offline. The generator is faked (records the user content it was sent), and ``embed_query`` is
monkeypatched to a fixed vector so retrieval runs with no Ollama. The fixed vector is fine here:
per-entity retrieval filters candidates by ticker before scoring, and the one-chunk floor guarantees
every resolved entity gets a block, so coverage doesn't depend on the embedding being real.

What's pinned: carry-forward inherits the prior turn's entities on a zero-entity followup (and only
when there's history to inherit from), a newly named entity wins with no merge, the memory text is
bounded and trimmed oldest-first, prior turns ride in <memory> and never bleed into <context>, and
``history=None`` reproduces the Stage A user content exactly (so S9 and the eval path are unaffected).
"""

from __future__ import annotations

import numpy as np
import pytest

from fde_rag.config import EMBED_DIM, MEMORY_BUDGET_TOKENS, PROMPT_PATH, Answer, Settings
from fde_rag.generate import GenUsage, get_prompt, load_prompt_template, render_user_content
from fde_rag.index import IndexBundle, load_index
from fde_rag.ingest import count_tokens
from fde_rag.pipeline import Turn, _build_memory_text, answer_question
from fde_rag.retrieve import InvertedIndex, build_inverted_index

_FOLLOWUP = "How about its revenue?"


@pytest.fixture(scope="module")
def bundle() -> IndexBundle:
    """Load the committed index once for the module (offline, re-fits BM25).

    Returns:
        The loaded :class:`fde_rag.index.IndexBundle`.
    """
    return load_index()


@pytest.fixture(scope="module")
def inv(bundle: IndexBundle) -> InvertedIndex:
    """Build the inverted index once for the module.

    Args:
        bundle: The loaded index bundle.

    Returns:
        The inverted index over the bundle's chunks.
    """
    return build_inverted_index(bundle.chunks)


@pytest.fixture(autouse=True)
def _stub_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the query embedder with a fixed unit vector so retrieval needs no Ollama.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
    """
    vec = np.ones(EMBED_DIM, dtype=np.float32)
    vec /= np.linalg.norm(vec)

    def _fake_embed(text: str, settings: Settings) -> np.ndarray:
        return vec

    monkeypatch.setattr("fde_rag.retrieve.embed_query", _fake_embed)


class FakeGenerator:
    """A fake Generator that returns a canned answer, counts calls, and records the sent user content."""

    model = "fake-model"

    def __init__(self, answer: Answer | None = None) -> None:
        """Store the canned answer (a generic valid one by default).

        Args:
            answer: The :class:`~fde_rag.config.Answer` to return.
        """
        self._answer = answer or Answer(answer="A grounded answer.", sources=[], abstained=False)
        self.calls = 0
        self.last_system: str | None = None
        self.last_user: str | None = None

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Count the call and record what it was sent.

        Args:
            system: The system prompt.
            user_content: The fenced user message.
            schema: The answer schema (unused by the fake).

        Returns:
            The canned ``(Answer, GenUsage)``.
        """
        self.calls += 1
        self.last_system = system
        self.last_user = user_content
        return self._answer, GenUsage(input_tokens=100, output_tokens=20)


# --- Carry-forward --------------------------------------------------------------------------------


def test_carry_forward_fires(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """A zero-entity followup inherits the prior turn's entities, retrieves Apple, flags inherited."""
    history = [Turn(question="What are Apple's primary risk factors?", answer="Apple faces...", entities=["AAPL"])]
    fake = FakeGenerator()

    outcome = answer_question(_FOLLOWUP, bundle, inv, Settings(mode="local"), history=history, generator=fake)

    assert outcome.plan.entities == ["AAPL"]
    # Resolution carries the inherited entity too, so the demo sidebar doesn't show "Resolved: (none)"
    # next to "Entities: AAPL".
    assert outcome.plan.resolution.resolved == ["AAPL"]
    assert "AAPL" in {block.ticker for block in outcome.ctx.blocks}
    assert all(block.rows for block in outcome.ctx.blocks)  # the one-chunk floor: Apple isn't empty
    assert outcome.entities_inherited is True
    assert outcome.result.called is True
    assert fake.calls == 1


def test_no_carry_forward_without_history(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """The same zero-entity question with no history abstains: nothing to inherit, no call."""
    fake = FakeGenerator()

    outcome = answer_question(_FOLLOWUP, bundle, inv, Settings(mode="local"), history=None, generator=fake)

    assert outcome.ctx.abstain is True
    assert outcome.entities_inherited is False
    assert outcome.result.called is False
    assert fake.calls == 0


def test_new_entity_wins_no_merge(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """A followup that names a new company uses that company only; no merge with the prior entities."""
    history = [Turn(question="What are Apple's primary risk factors?", answer="Apple faces...", entities=["AAPL"])]
    fake = FakeGenerator()

    outcome = answer_question(
        "What are Microsoft's risk factors?", bundle, inv, Settings(mode="local"), history=history, generator=fake
    )

    assert outcome.plan.entities == ["MSFT"]
    assert outcome.entities_inherited is False
    assert fake.calls == 1


# --- Bounding -------------------------------------------------------------------------------------


def test_memory_text_is_bounded_and_keeps_newest() -> None:
    """An over-budget history renders within MEMORY_BUDGET_TOKENS, keeping the most recent turn."""
    big = "revenue " * 3000  # ~3000 tokens per turn, so three turns blow past the 4000-token budget
    history = [
        Turn(question="OLDEST", answer=big, entities=["AAPL"]),
        Turn(question="MIDDLE", answer=big, entities=["MSFT"]),
        Turn(question="NEWEST", answer=big, entities=["TSLA"]),
    ]
    memory_text = _build_memory_text(history)

    assert count_tokens(memory_text) <= MEMORY_BUDGET_TOKENS
    assert "NEWEST" in memory_text  # the freshest turn always survives the oldest-first trim
    assert "OLDEST" not in memory_text


def test_empty_history_renders_no_memory() -> None:
    """No turns render an empty memory string (the renderer then omits the block entirely)."""
    assert _build_memory_text([]) == ""


# --- Fenced, not bled into context ----------------------------------------------------------------


def test_memory_is_fenced_separate_from_context(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """Prior turns ride in <memory>; retrieved sources ride in <context>; the two stay separate."""
    history = [Turn(question="What are Apple's primary risk factors?", answer="MEMORY-MARKER-TEXT", entities=["AAPL"])]
    fake = FakeGenerator()

    answer_question(_FOLLOWUP, bundle, inv, Settings(mode="local"), history=history, generator=fake)

    user = fake.last_user
    assert user is not None
    assert "<memory>" in user and "</memory>" in user
    # The prior answer is inside the memory block, before the context block, not inside <context>.
    mem_open, mem_close = user.index("<memory>"), user.index("</memory>")
    ctx_open = user.index("<context>")
    assert mem_open < user.index("MEMORY-MARKER-TEXT") < mem_close < ctx_open


# --- Single call + backward compatibility ---------------------------------------------------------


def test_single_call_with_memory_and_backward_compat(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """One call when memory is present; history=None reproduces the Stage A user content exactly."""
    question = "What are Apple's primary risk factors?"

    # history=None: no <memory> block, and the user content matches a direct Stage A render.
    fake_no_hist = FakeGenerator()
    outcome = answer_question(question, bundle, inv, Settings(mode="local"), history=None, generator=fake_no_hist)
    assert fake_no_hist.calls == 1
    _, user_template = load_prompt_template(PROMPT_PATH)
    expected = render_user_content(user_template, question, outcome.ctx.text, "")
    assert fake_no_hist.last_user == expected
    assert "<memory>" not in fake_no_hist.last_user

    # With history: still exactly one call, and the <memory> block is present this time.
    history = [Turn(question="Earlier question?", answer="Earlier answer.", entities=["AAPL"])]
    fake_hist = FakeGenerator()
    answer_question(question, bundle, inv, Settings(mode="local"), history=history, generator=fake_hist)
    assert fake_hist.calls == 1
    assert "<memory>" in (fake_hist.last_user or "")

"""S10 Stage A golden tests: the runtime-editable prompt file, its renderer, and the dev/prod axis.

All offline, no key and no Ollama: the prompt loader and renderer are pure file I/O + string work, and
``generate_answer`` runs against a fake generator. The traps pinned here are the ones a refactor would
quietly break: the single-pass render must be brace/token safe (filing text has literal braces, and a
question could contain the literal string ``{context}``), the empty-memory path must strip the whole
``<memory>`` block rather than render an empty fenced one, dev hot-reloads while prod freezes, and the
loader fails loud (naming the path) on a missing file or a missing slot.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from fde_rag.config import PROMPT_PATH, Answer, QueryPlan, Settings
from fde_rag.generate import (
    GenerationError,
    GenUsage,
    _prompt_cached,
    generate_answer,
    get_prompt,
    load_prompt_template,
    render_user_content,
)
from fde_rag.retrieve import AssembledContext


class _NoBundle:
    """Stand-in IndexBundle: ``generate_answer`` never touches it when the answer cites nothing."""

    id_to_row: dict[str, int] = {}
    chunks: list[object] = []


class FakeGenerator:
    """A fake Generator that returns a canned answer, counts calls, and records what it was sent."""

    model = "fake-model"

    def __init__(self, answer: Answer) -> None:
        """Store the canned answer.

        Args:
            answer: The :class:`~fde_rag.config.Answer` to return.
        """
        self._answer = answer
        self.calls = 0
        self.last_system: str | None = None
        self.last_user: str | None = None

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Record the call and return the canned answer + usage.

        Args:
            system: The system prompt passed in.
            user_content: The fenced user message passed in.
            schema: The answer schema (unused by the fake).

        Returns:
            The canned ``(Answer, GenUsage)``.
        """
        self.calls += 1
        self.last_system = system
        self.last_user = user_content
        return self._answer, GenUsage(input_tokens=10, output_tokens=5)


def _resolved_ctx() -> AssembledContext:
    """Build a non-abstain context so ``generate_answer`` takes the one-call path.

    Returns:
        A resolved :class:`AssembledContext` (its ``text`` is the verbatim context body).
    """
    return AssembledContext(
        text="CTX-BODY",
        blocks=[],
        chunk_ids=frozenset({"c1"}),
        plan=QueryPlan(entities=["AAPL"]),
        abstain=False,
        reason=None,
    )


def _abstain_ctx() -> AssembledContext:
    """Build an abstain context (the no-call short-circuit).

    Returns:
        An :class:`AssembledContext` with ``abstain=True``.
    """
    return AssembledContext(
        text="",
        blocks=[],
        chunk_ids=frozenset(),
        plan=QueryPlan(),
        abstain=True,
        reason="No company in the corpus was named.",
    )


# --- Split: the committed file parses into its current rules + the user slots ---------------------


def test_split_returns_current_rules_and_user_slots() -> None:
    """load_prompt_template splits the committed file into the load-bearing rules + the fenced slots.

    Asserts only what the human's current prompt actually contains (OD-25): the citation rule and the
    numeric stance, the load-bearing ones. Injection defense and entity boundaries are deferred to
    later attempts, so they're deliberately not asserted here.
    """
    system, user_template = load_prompt_template(PROMPT_PATH)
    assert "Cite every factual claim" in system
    assert "Never invent or guess a number" in system
    assert "{question}" in user_template and "{context}" in user_template
    assert "<question>" in user_template and "</question>" in user_template
    assert "<context>" in user_template and "</context>" in user_template


# --- Single-pass render: brace/token safe (the trap) ----------------------------------------------


def test_render_is_single_pass_brace_and_token_safe() -> None:
    """A context with literal braces and a question containing the literal "{context}" fill once each.

    The single-pass re.sub must not re-scan substituted text: the "{context}" inside the question
    value is content, not a slot, so it survives untouched and is not re-filled.
    """
    _, user_template = load_prompt_template(PROMPT_PATH)
    question = "What about {context} now?"
    context = "Revenue was {383285} million {in millions}"
    out = render_user_content(user_template, question, context)

    # The slot tokens are gone (filled); the question's literal "{context}" survives, filled once only.
    assert "{question}" not in out
    assert out.count("{context}") == 1
    assert question in out  # the literal token in the question value was not re-substituted
    assert context in out  # the braces in the context value are filled verbatim


# --- Fences preserved (lock the injection surface against drift) ----------------------------------


def test_render_preserves_fences() -> None:
    """Rendered user content keeps the <question>/<context> fences (the injection surface)."""
    _, user_template = load_prompt_template(PROMPT_PATH)
    out = render_user_content(user_template, "Q?", "CTX")
    assert "<question>" in out and "</question>" in out
    assert "<context>" in out and "</context>" in out
    assert out.index("<context>") < out.index("CTX") < out.index("</context>")


# --- Empty memory omits the whole block (the Stage A path) ----------------------------------------


def test_empty_memory_omits_the_block() -> None:
    """The committed file carries a <memory> block, so memory_text="" must strip it, not leave it empty.

    This is the most common Stage A render path (every turn with no history), so it's pinned in Stage
    A, not only Stage B.
    """
    _, user_template = load_prompt_template(PROMPT_PATH)
    assert "<memory>" in user_template  # the file ships with the block
    out = render_user_content(user_template, "Q?", "CTX")  # memory_text defaults to ""
    assert "<memory>" not in out and "</memory>" not in out
    assert "{memory}" not in out


def test_nonempty_memory_renders_the_block() -> None:
    """With memory text, the <memory> block stays and is filled (the Stage B path, pinned here too)."""
    _, user_template = load_prompt_template(PROMPT_PATH)
    out = render_user_content(user_template, "Q?", "CTX", memory_text="PRIOR-TURNS")
    assert "<memory>" in out and "</memory>" in out
    assert "PRIOR-TURNS" in out


# --- Dev hot-reload vs prod freeze ----------------------------------------------------------------


_TMPL_V1 = "[SYSTEM]\nrules v1. Cite every factual claim. Never invent or guess a number.\n[USER]\n<context>\n{context}\n</context>\n<question>\n{question}\n</question>\n"
_TMPL_V2 = "[SYSTEM]\nrules v2. Cite every factual claim. Never invent or guess a number.\n[USER]\n<context>\n{context}\n</context>\n<question>\n{question}\n</question>\n"


def test_dev_hot_reloads_prod_freezes(tmp_path: Path) -> None:
    """env=dev re-reads the file after an edit; env=prod serves the first read (cached)."""
    scratch = tmp_path / "scratch_prompt.md"
    scratch.write_text(_TMPL_V1, encoding="utf-8")

    # dev: an edit between calls takes effect with no restart.
    dev = Settings(mode="local", env="dev", prompt_path=scratch)
    system_a, _, _ = get_prompt(dev)
    assert "rules v1" in system_a
    scratch.write_text(_TMPL_V2, encoding="utf-8")
    system_b, _, _ = get_prompt(dev)
    assert "rules v2" in system_b

    # prod: read once and frozen. Reset the cache so this case starts clean, then rewrite mid-session.
    _prompt_cached.cache_clear()
    scratch.write_text(_TMPL_V1, encoding="utf-8")
    prod = Settings(mode="local", env="prod", prompt_path=scratch)
    system_c, _, _ = get_prompt(prod)
    assert "rules v1" in system_c
    scratch.write_text(_TMPL_V2, encoding="utf-8")
    system_d, _, _ = get_prompt(prod)
    assert "rules v1" in system_d  # still the first content, the edit is ignored until a restart
    _prompt_cached.cache_clear()  # don't leak the cached tmp path into other tests


# --- Error paths: loud, naming the path -----------------------------------------------------------


def test_missing_file_raises_with_path(tmp_path: Path) -> None:
    """A missing prompt file raises GenerationError naming the path."""
    missing = tmp_path / "does_not_exist.md"
    with pytest.raises(GenerationError, match=str(missing)):
        load_prompt_template(missing)


def test_missing_user_marker_raises(tmp_path: Path) -> None:
    """A file with no [USER] marker raises GenerationError naming the path."""
    bad = tmp_path / "no_user.md"
    bad.write_text("[SYSTEM]\nsome rules\n", encoding="utf-8")
    with pytest.raises(GenerationError, match="\\[USER\\]"):
        load_prompt_template(bad)


def test_user_missing_context_slot_raises(tmp_path: Path) -> None:
    """A [USER] section missing the {context} slot raises GenerationError."""
    bad = tmp_path / "no_context.md"
    bad.write_text("[SYSTEM]\nrules\n[USER]\n<question>\n{question}\n</question>\n", encoding="utf-8")
    with pytest.raises(GenerationError, match="\\{context\\}"):
        load_prompt_template(bad)


# --- Wiring: the one call gets the file's prompt, and prompt_sha is the file hash -----------------


def test_wiring_single_call_and_prompt_sha() -> None:
    """generate_answer sends the file's [SYSTEM] + rendered [USER], once, and records the file hash."""
    ctx = _resolved_ctx()
    settings = Settings(mode="local")  # env defaults to prod
    spy = FakeGenerator(Answer(answer="grounded", sources=[]))
    result = generate_answer("Q?", ctx, _NoBundle(), settings, generator=spy)  # type: ignore[arg-type]

    assert spy.calls == 1
    system, user_template, _ = get_prompt(settings)
    assert spy.last_system == system
    assert spy.last_user == render_user_content(user_template, "Q?", ctx.text, "")
    assert result.prompt_sha == hashlib.sha1(PROMPT_PATH.read_bytes()).hexdigest()


def test_abstain_makes_no_call_and_prompt_sha_is_none() -> None:
    """The abstain short-circuit makes zero calls and leaves prompt_sha None (no prompt rendered)."""
    ctx = _abstain_ctx()
    spy = FakeGenerator(Answer(answer="unused", sources=[]))
    result = generate_answer("Q?", ctx, _NoBundle(), Settings(mode="local"), generator=spy)  # type: ignore[arg-type]

    assert result.called is False
    assert result.prompt_sha is None
    assert spy.calls == 0

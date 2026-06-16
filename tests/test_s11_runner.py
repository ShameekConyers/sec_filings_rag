"""S11 runner glue: question-set validation, the EVAL_NOTES marker splice, and the call counter.

The metrics themselves are covered in ``test_s11_metrics.py``; this file pins the runner plumbing
around them, which is the error-prone part: a bad question set should fail loud, the report splice
must replace only the generated block (never the hand-written narrative), and the single-call counter
must count exactly the calls it wraps. All offline, no index and no Ollama.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fde_rag.config import Answer
from fde_rag.generate import GenUsage
from eval.run_eval import (
    TIER1_BEGIN,
    TIER1_END,
    QuestionRow,
    _CountingGenerator,
    _per_question_table,
    load_questions,
    write_report,
)
from eval import metrics

_GOOD_ENTRY = (
    "questions:\n"
    "  - id: A1\n"
    "    question: \"What are Apple's risks?\"\n"
    "    expected_entities: [AAPL]\n"
    "    expected_sections: [Risk Factors]\n"
    "    should_abstain: false\n"
)


def test_load_questions_reads_a_valid_set(tmp_path: Path) -> None:
    """A well-formed YAML loads into the list of entries."""
    path = tmp_path / "q.yaml"
    path.write_text(_GOOD_ENTRY, encoding="utf-8")
    questions = load_questions(path)
    assert [q["id"] for q in questions] == ["A1"]


def test_load_questions_empty_raises(tmp_path: Path) -> None:
    """A file with no questions list fails loud, naming the path."""
    path = tmp_path / "empty.yaml"
    path.write_text("questions: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match=str(path)):
        load_questions(path)


def test_load_questions_missing_label_raises(tmp_path: Path) -> None:
    """An entry missing a required label is rejected, naming the missing label."""
    path = tmp_path / "bad.yaml"
    path.write_text(
        "questions:\n"
        "  - id: A1\n"
        "    question: \"Q?\"\n"
        "    expected_entities: [AAPL]\n"
        "    should_abstain: false\n",  # no expected_sections
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected_sections"):
        load_questions(path)


def test_write_report_replaces_only_the_block(tmp_path: Path) -> None:
    """The splice swaps the marked block and leaves the narrative above and below untouched."""
    notes = tmp_path / "EVAL_NOTES.md"
    notes.write_text(
        f"# Notes\n\nBEFORE-NARRATIVE\n\n{TIER1_BEGIN}\nstale table\n{TIER1_END}\n\nAFTER-NARRATIVE\n",
        encoding="utf-8",
    )
    report = f"{TIER1_BEGIN}\nfresh table\n{TIER1_END}"
    write_report(report, notes)
    out = notes.read_text(encoding="utf-8")
    assert "BEFORE-NARRATIVE" in out and "AFTER-NARRATIVE" in out
    assert "fresh table" in out and "stale table" not in out
    assert out.count(TIER1_BEGIN) == 1  # not duplicated


def test_write_report_appends_when_markers_absent(tmp_path: Path) -> None:
    """With no markers present, the block is appended (and carries the markers for next time)."""
    notes = tmp_path / "EVAL_NOTES.md"
    notes.write_text("# Notes\n\nNARRATIVE ONLY\n", encoding="utf-8")
    report = f"{TIER1_BEGIN}\ntable\n{TIER1_END}"
    write_report(report, notes)
    out = notes.read_text(encoding="utf-8")
    assert "NARRATIVE ONLY" in out
    assert TIER1_BEGIN in out and TIER1_END in out


def _row(spec: dict, *, entity_count: int, not_starved: bool) -> QuestionRow:
    """Build a QuestionRow with just enough metric results to render a per-question line.

    Args:
        spec: The question spec (id, category).
        entity_count: Blocks in the context (0 for a retrieval abstention).
        not_starved: Whether every entity got its one-chunk floor.

    Returns:
        A :class:`~eval.run_eval.QuestionRow`.
    """
    return QuestionRow(
        spec=spec,
        coverage=metrics.EntityCoverage(covered=[], missing=[], rate=1.0),
        balance=metrics.CoverageBalance(
            entity_count=entity_count,
            min_chunks=1 if not_starved else 0,
            min_used_tokens=0,
            mean_used_tokens=0.0,
            balance_ratio=1.0,
            not_starved=not_starved,
        ),
        section=None,
        citation=metrics.CitationValidity(valid=0, invalid=0, rate=None),
        abstention=metrics.AbstentionOutcome(abstained=entity_count == 0, should_abstain=entity_count == 0, correct=True),
        single_call=metrics.SingleCall(observed_calls=0 if entity_count == 0 else 1, expected_calls=0 if entity_count == 0 else 1, ok=True),
        junk=metrics.JunkRate(junk=0, total=0, rate=0.0),
    )


def test_per_question_table_shows_na_for_abstention_balance() -> None:
    """A retrieval-abstention row (no blocks) renders Balanced as n/a, not a misleading "NO"."""
    answer = _row({"id": "A1", "category": "single-entity"}, entity_count=2, not_starved=True)
    abstain = _row({"id": "F1", "category": "abstention"}, entity_count=0, not_starved=False)
    table = _per_question_table([answer, abstain])
    lines = {line.split("|")[1].strip(): line for line in table.splitlines() if "|" in line}
    assert "yes (r=1.00)" in lines["A1"]  # the answer row still shows the balance verdict
    assert "NO" not in lines["F1"]  # the abstention row no longer reads as a starvation failure
    assert "n/a" in lines["F1"]


class _FakeInner:
    """A minimal Generator stand-in for the counter to wrap."""

    model = "fake-model"

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Return a canned answer and usage.

        Args:
            system: The system prompt (unused).
            user_content: The user message (unused).
            schema: The answer schema (unused).

        Returns:
            A canned ``(Answer, GenUsage)``.
        """
        return Answer(answer="a", sources=[]), GenUsage(input_tokens=1, output_tokens=1)


def test_counting_generator_counts_and_keeps_model() -> None:
    """The counter starts at zero, increments per call, and exposes the wrapped model id."""
    counter = _CountingGenerator(_FakeInner())
    assert counter.calls == 0
    assert counter.model == "fake-model"
    counter.generate("s", "u", Answer)
    counter.generate("s", "u", Answer)
    assert counter.calls == 2

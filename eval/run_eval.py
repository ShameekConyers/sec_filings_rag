"""Tier-1 eval runner: score every question deterministically and write the tables to EVAL_NOTES.

One command. It loads ``eval/questions.yaml``, loads the committed index once (like the app), runs
each question through :func:`~fde_rag.pipeline.answer_question`, and computes the Tier-1 metrics off
each :class:`~fde_rag.pipeline.QueryOutcome`. The numbers are deterministic, so two runs over the same
index and prompt produce the same tables; that reproducibility is itself a talking point.

It stays on the production answer path: one ``answer_question`` call per question, exactly the same
function the front-end calls, scored after the fact. To prove the single-call invariant it wraps the
generator in a counter, so the table can report the actual generation-call count per question rather
than asserting it in a comment. Nothing here makes a second generation call.

Run it::

    MODE=local .venv/bin/python eval/run_eval.py     # keyless, uses Ollama for embeddings + Llama
    MODE=live  .venv/bin/python eval/run_eval.py     # Claude generation, needs ANTHROPIC_API_KEY

``MODE=local`` is the default the plan calls for (no key). Both modes embed the query through Ollama
(the one online retrieval touch), so a local Ollama with ``nomic-embed-text`` pulled is required to
produce real numbers; the metric logic itself is unit-tested offline in ``tests/test_s11_metrics.py``.

The tables are written between the ``<!-- TIER1:BEGIN -->`` / ``<!-- TIER1:END -->`` markers in
``docs/EVAL_NOTES.md``, so a re-run replaces only the generated block and leaves the hand-written
narrative (the question set, the limits, the scale story) untouched.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# `python eval/run_eval.py` puts eval/ on sys.path, not the repo root, so `import fde_rag` (and
# `import eval`) fail. Put the repo root on the path first, the same bootstrap app.py uses, so the
# documented run command works from a fresh clone with nothing installed. Without this, the only
# working invocation is `python -m eval.run_eval`, which the docs don't use.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml  # noqa: E402  (must follow the sys.path bootstrap above)

from fde_rag.config import PROJECT_ROOT, Answer, Settings  # noqa: E402
from fde_rag.generate import GenUsage, _select_generator  # noqa: E402
from fde_rag.index import load_index  # noqa: E402
from fde_rag.pipeline import QueryOutcome, answer_question  # noqa: E402
from fde_rag.retrieve import build_inverted_index  # noqa: E402

from eval import metrics  # noqa: E402

QUESTIONS_PATH: Path = PROJECT_ROOT / "eval" / "questions.yaml"
EVAL_NOTES_PATH: Path = PROJECT_ROOT / "docs" / "EVAL_NOTES.md"
TIER1_BEGIN: str = "<!-- TIER1:BEGIN -->"
TIER1_END: str = "<!-- TIER1:END -->"


class _CountingGenerator:
    """Wrap the mode-selected Generator to count how many generation calls a question makes.

    The single-call invariant is enforced by the pipeline, not by this runner; the counter just
    observes it so the eval can report the real per-question call count. ``generate_answer``
    short-circuits a retrieval abstention before touching the generator, so the count stays 0 there.

    Attributes:
        model: The wrapped generator's model id (so it stays a valid Generator).
        calls: How many times :meth:`generate` has been invoked.
    """

    def __init__(self, inner: object) -> None:
        """Wrap an inner Generator.

        Args:
            inner: The mode-selected generator to delegate to.
        """
        self._inner: object = inner
        self.model: str = inner.model  # type: ignore[attr-defined]
        self.calls: int = 0

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Count the call and delegate to the wrapped generator.

        Args:
            system: The system prompt.
            user_content: The rendered user message.
            schema: The structured-output schema (``Answer``).

        Returns:
            The wrapped generator's ``(Answer, GenUsage)``.
        """
        self.calls += 1
        return self._inner.generate(system, user_content, schema)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class QuestionRow:
    """One scored question: its labels, the outcome, and every Tier-1 metric result.

    Attributes:
        spec: The raw question entry from the YAML (id, question, labels).
        coverage: Entity-coverage result.
        balance: Coverage-balance result.
        section: Section-precision result, or ``None`` when the question has no expected sections.
        citation: Citation-validity result.
        abstention: Abstention-correctness result.
        single_call: Single-call compliance result.
        junk: Junk-rate result.
    """

    spec: dict
    coverage: metrics.EntityCoverage
    balance: metrics.CoverageBalance
    section: metrics.SectionPrecision | None
    citation: metrics.CitationValidity
    abstention: metrics.AbstentionOutcome
    single_call: metrics.SingleCall
    junk: metrics.JunkRate


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """Read and validate the eval question set.

    Args:
        path: The questions YAML path.

    Returns:
        The list of question entries.

    Raises:
        ValueError: The file has no ``questions`` list, or an entry is missing a required label.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = (data or {}).get("questions")
    if not questions:
        raise ValueError(f"no questions found in {path}")
    required = {"id", "question", "expected_entities", "expected_sections", "should_abstain"}
    for entry in questions:
        missing = required - entry.keys()
        if missing:
            raise ValueError(f"question {entry.get('id', '?')} missing labels: {sorted(missing)}")
    return questions


def score_question(spec: dict, outcome: QueryOutcome, bundle: object, observed_calls: int) -> QuestionRow:
    """Compute every Tier-1 metric for one answered question.

    Args:
        spec: The question entry (id, question, labels).
        outcome: The pipeline result for this question.
        bundle: The index the outcome was retrieved against.
        observed_calls: Generation calls counted for this question.

    Returns:
        The :class:`QuestionRow` bundling the labels and all metric results.
    """
    abstain_via_retrieval = spec.get("abstain_kind") == "retrieval"
    return QuestionRow(
        spec=spec,
        coverage=metrics.entity_coverage(outcome, spec["expected_entities"]),
        balance=metrics.coverage_balance(outcome),
        section=metrics.section_routing_precision(outcome, bundle, spec["expected_sections"]),
        citation=metrics.citation_validity(outcome),
        abstention=metrics.abstention_outcome(outcome, spec["should_abstain"]),
        single_call=metrics.single_call(observed_calls, abstain_via_retrieval),
        junk=metrics.junk_rate(outcome, bundle),
    )


def _fmt_rate(value: float | None) -> str:
    """Format a rate as a percentage, or ``n/a`` for a metric that didn't apply.

    Args:
        value: The rate in ``[0, 1]``, or ``None``.

    Returns:
        A ``"87%"``-style string, or ``"n/a"``.
    """
    return "n/a" if value is None else f"{round(value * 100)}%"


def _per_question_table(rows: list[QuestionRow]) -> str:
    """Render the per-question Tier-1 table (one row per question, pass/fail per metric).

    Args:
        rows: The scored question rows.

    Returns:
        A GitHub-flavored Markdown table.
    """
    header = (
        "| Q | Category | Coverage | Balanced | Section prec. | Citation valid | "
        "Abstain ok | 1-call | Junk |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for r in rows:
        section = "n/a" if r.section is None else _fmt_rate(r.section.precision)
        # A retrieval abstention has no entity blocks, so there's nothing to balance; show n/a rather
        # than "NO", which would read as a starvation failure in the per-question scan.
        balanced = "n/a" if r.balance.entity_count == 0 else f"{'yes' if r.balance.not_starved else 'NO'} (r={r.balance.balance_ratio:.2f})"
        lines.append(
            f"| {r.spec['id']} | {r.spec.get('category', '')} "
            f"| {_fmt_rate(r.coverage.rate)} ({len(r.coverage.covered)}/{len(r.coverage.covered) + len(r.coverage.missing)}) "
            f"| {balanced} "
            f"| {section} "
            f"| {_fmt_rate(r.citation.rate)} "
            f"| {'yes' if r.abstention.correct else 'NO'} "
            f"| {'yes' if r.single_call.ok else 'NO'} ({r.single_call.observed_calls}) "
            f"| {_fmt_rate(r.junk.rate)} |"
        )
    return "\n".join(lines)


def _aggregate_table(rows: list[QuestionRow]) -> str:
    """Render the aggregate Tier-1 table (one number per metric across the set).

    Means are taken only over the questions a metric applies to: coverage over non-abstention rows,
    section precision over rows with expected sections, citation validity over rows that emitted any
    citation. That keeps an inapplicable ``n/a`` from being averaged in as a zero.

    Args:
        rows: The scored question rows.

    Returns:
        A GitHub-flavored Markdown table.
    """
    answer_rows = [r for r in rows if not r.spec["should_abstain"]]
    cov = [r.coverage.rate for r in answer_rows]
    sec = [r.section.precision for r in rows if r.section is not None]
    cit = [r.citation.rate for r in rows if r.citation.rate is not None]
    junk = [r.junk.rate for r in rows]

    def mean(xs: list[float]) -> float | None:
        """Arithmetic mean, or ``None`` over an empty list."""
        return sum(xs) / len(xs) if xs else None

    abstain_ok = sum(1 for r in rows if r.abstention.correct)
    one_call = sum(1 for r in rows if r.single_call.ok)
    starved = sum(1 for r in answer_rows if not r.balance.not_starved)
    return "\n".join(
        [
            "| Metric | Result | Over |",
            "|---|---|---|",
            f"| Mean entity coverage | {_fmt_rate(mean(cov))} | {len(answer_rows)} answer questions |",
            f"| Entities starved | {starved} | {len(answer_rows)} answer questions |",
            f"| Mean section precision | {_fmt_rate(mean(sec))} | {len(sec)} routed questions |",
            f"| Mean citation validity | {_fmt_rate(mean(cit))} | {len(cit)} cited questions |",
            f"| Abstention accuracy | {abstain_ok}/{len(rows)} | all questions |",
            f"| Single-call compliance | {one_call}/{len(rows)} | all questions (gate) |",
            f"| Max junk rate | {_fmt_rate(max(junk) if junk else 0.0)} | worst question |",
        ]
    )


def render_report(rows: list[QuestionRow], mode: str) -> str:
    """Build the full generated block (both tables plus a header line).

    Args:
        rows: The scored question rows.
        mode: The run mode (``"local"`` / ``"live"``), recorded so the numbers are attributable.

    Returns:
        The Markdown block to splice between the TIER1 markers.
    """
    return "\n".join(
        [
            TIER1_BEGIN,
            "",
            f"_Generated by `eval/run_eval.py` (`MODE={mode}`). Deterministic: a re-run over the "
            "same index and prompt reproduces these numbers._",
            "",
            "### Per-question",
            "",
            _per_question_table(rows),
            "",
            "### Aggregate",
            "",
            _aggregate_table(rows),
            "",
            TIER1_END,
        ]
    )


def write_report(report: str, path: Path = EVAL_NOTES_PATH) -> None:
    """Splice the generated block into EVAL_NOTES.md between the TIER1 markers.

    If the markers are absent, the block is appended (and the markers come with it, so the next run
    replaces in place). The hand-written narrative around the markers is never touched.

    Args:
        report: The generated block (already wrapped in the markers).
        path: The EVAL_NOTES path.
    """
    text = path.read_text(encoding="utf-8")
    if TIER1_BEGIN in text and TIER1_END in text:
        head = text[: text.index(TIER1_BEGIN)]
        tail = text[text.index(TIER1_END) + len(TIER1_END):]
        text = head + report + tail
    else:
        text = text.rstrip() + "\n\n" + report + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    """Run the Tier-1 eval end to end and write the tables.

    Loads the question set and the committed index, answers each question on the production path with
    a call-counting generator, scores the Tier-1 metrics, and writes the tables into EVAL_NOTES.
    """
    settings = Settings.from_env()
    questions = load_questions()
    print(f"loaded {len(questions)} questions; mode={settings.mode}", file=sys.stderr)

    bundle = load_index(settings.index_dir, settings)
    inv = build_inverted_index(bundle.chunks)

    rows: list[QuestionRow] = []
    for spec in questions:
        counter = _CountingGenerator(_select_generator(settings))
        outcome = answer_question(spec["question"], bundle, inv, settings, generator=counter)
        rows.append(score_question(spec, outcome, bundle, counter.calls))
        print(f"  {spec['id']}: {counter.calls} call(s)", file=sys.stderr)

    write_report(render_report(rows, settings.mode))
    print(f"wrote Tier-1 tables to {EVAL_NOTES_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()

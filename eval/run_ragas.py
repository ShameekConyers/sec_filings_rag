"""Tier-2 eval: the offline RAGAS pass over already-generated answers.

This is the recognizable, automated semantic layer on top of the deterministic Tier-1 metrics. It
scores the three reference-free RAGAS metrics, ``faithfulness``, ``answer_relevancy``, and
``context_precision``, and reports their equal arithmetic mean alongside the three individual scores
(never the mean alone, which would bury which dimension failed).

The single-call invariant is not violated. The judge runs OFFLINE, after the answers are generated, to
score them. ``answer_question`` is still called exactly once per question (one generation call each,
same as production); RAGAS then makes its own judge calls over those finished answers. An LLM judge in
eval is not a second generation call in the answer path. This is the distinction stated in EVAL_NOTES.

The judge is wired to the project stack (Anthropic in ``MODE=live``, Ollama Llama in ``MODE=local``),
with ``nomic-embed-text`` via Ollama for the embedding-based ``answer_relevancy`` (OD-9 dropped
OpenAI). The RAGAS and LangChain deps are eval-only (``requirements-eval.txt``, OD-32), so the shipped
app stays lean; this module imports them lazily and fails with a clear install message if they're
absent.

Run it after building answers::

    MODE=local .venv/bin/python eval/run_ragas.py    # keyless: Llama judge + nomic embeddings
    MODE=live  .venv/bin/python eval/run_ragas.py     # Claude judge, needs ANTHROPIC_API_KEY

Scores land between the ``<!-- RAGAS:BEGIN -->`` / ``<!-- RAGAS:END -->`` markers in EVAL_NOTES.md, so
a re-run replaces only that block. RAGAS scores are LLM-judged and noisy run-to-run; that noise is the
reason the grade is anchored on the deterministic Tier-1 metrics and the three RAGAS scores are
reported individually, not collapsed into the mean (OD-30/33).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# `python eval/run_ragas.py` puts eval/ on sys.path, not the repo root, so `import fde_rag` (and
# `import eval`) fail. Put the repo root on the path first, the same bootstrap app.py uses, so the
# documented run command works from a fresh clone. Without this, the only working invocation is
# `python -m eval.run_ragas`, which the docs don't use.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fde_rag.config import PROJECT_ROOT, LIVE_GEN_MODEL, LOCAL_GEN_MODEL, Settings  # noqa: E402
from fde_rag.index import load_index  # noqa: E402
from fde_rag.pipeline import answer_question  # noqa: E402
from fde_rag.retrieve import build_inverted_index  # noqa: E402

from eval import metrics  # noqa: E402
from eval.run_eval import load_questions  # noqa: E402

EVAL_NOTES_PATH: Path = PROJECT_ROOT / "docs" / "EVAL_NOTES.md"
RAGAS_BEGIN: str = "<!-- RAGAS:BEGIN -->"
RAGAS_END: str = "<!-- RAGAS:END -->"


@dataclass(frozen=True)
class RagasRecord:
    """One question's RAGAS input: the question, its answer, and the contexts the model saw.

    Attributes:
        question_id: The question id (for attribution in the table).
        question: The question text.
        answer: The generated answer prose.
        contexts: The retrieved chunk bodies that formed the context for the single call.
    """

    question_id: str
    question: str
    answer: str
    contexts: list[str]


def build_records(settings: Settings) -> list[RagasRecord]:
    """Generate answers once and collect the (question, answer, contexts) triples for RAGAS.

    Skips the should-abstain questions: RAGAS scores grounded answers, and an abstention has no claims
    to judge for faithfulness. One ``answer_question`` call per question, the production path.

    Args:
        settings: Runtime settings (mode, embed backend, host, key).

    Returns:
        One :class:`RagasRecord` per answered (non-abstaining) question.
    """
    bundle = load_index(settings.index_dir, settings)
    inv = build_inverted_index(bundle.chunks)
    records: list[RagasRecord] = []
    for spec in load_questions():
        if spec["should_abstain"]:
            continue
        outcome = answer_question(spec["question"], bundle, inv, settings)
        contexts = [c.body_text for c in metrics.retrieved_chunks(outcome, bundle)]
        records.append(
            RagasRecord(
                question_id=spec["id"],
                question=spec["question"],
                answer=outcome.result.answer.answer,
                contexts=contexts,
            )
        )
        print(f"  built {spec['id']}: {len(contexts)} context chunks", file=sys.stderr)
    return records


def _build_judge(settings: Settings) -> tuple[object, object]:
    """Wire the RAGAS judge LLM and embeddings to the project stack (lazy imports).

    Args:
        settings: Runtime settings; ``mode`` picks the judge LLM, the embedder is always Ollama
            ``nomic-embed-text`` (OD-9).

    Returns:
        ``(llm, embeddings)`` already wrapped for RAGAS.

    Raises:
        ImportError: The eval-only deps aren't installed (points at requirements-eval.txt).
        RuntimeError: ``live`` mode with no ``ANTHROPIC_API_KEY``.
    """
    try:
        from langchain_ollama import ChatOllama, OllamaEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as exc:  # eval-only deps; keep the app lean (OD-32)
        raise ImportError(
            "RAGAS eval deps missing. Install them with:\n"
            "  .venv/bin/pip install -r requirements-eval.txt"
        ) from exc

    embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model="nomic-embed-text", base_url=settings.ollama_host)
    )
    if settings.mode == "live":
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set; required for the live RAGAS judge")
        from langchain_anthropic import ChatAnthropic

        llm = LangchainLLMWrapper(
            ChatAnthropic(model=LIVE_GEN_MODEL, api_key=settings.anthropic_api_key, temperature=0.0)
        )
    else:
        llm = LangchainLLMWrapper(
            ChatOllama(model=LOCAL_GEN_MODEL, base_url=settings.ollama_host, temperature=0.0)
        )
    return llm, embeddings


def score(records: list[RagasRecord], settings: Settings) -> dict[str, float]:
    """Run the three reference-free RAGAS metrics over the records (the offline judge pass).

    Args:
        records: The (question, answer, contexts) triples from :func:`build_records`.
        settings: Runtime settings (selects the judge stack).

    Returns:
        ``{"faithfulness": ..., "answer_relevancy": ..., "context_precision": ..., "mean": ...}``
        where ``mean`` is the equal arithmetic mean of the three.

    Raises:
        ImportError: The eval-only deps aren't installed.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as exc:
        raise ImportError(
            "RAGAS eval deps missing. Install them with:\n"
            "  .venv/bin/pip install -r requirements-eval.txt"
        ) from exc

    llm, embeddings = _build_judge(settings)
    dataset = Dataset.from_dict(
        {
            "question": [r.question for r in records],
            "answer": [r.answer for r in records],
            "contexts": [r.contexts for r in records],
        }
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
    )
    scores = {
        "faithfulness": float(result["faithfulness"]),
        "answer_relevancy": float(result["answer_relevancy"]),
        "context_precision": float(result["context_precision"]),
    }
    scores["mean"] = sum(scores.values()) / 3
    return scores


def render_report(scores: dict[str, float], n: int, mode: str) -> str:
    """Render the RAGAS scores block (three individual scores + their equal mean).

    Args:
        scores: The metric scores plus ``mean``.
        n: Number of answered questions scored.
        mode: The run mode, recorded for attribution.

    Returns:
        The Markdown block to splice between the RAGAS markers.
    """
    return "\n".join(
        [
            RAGAS_BEGIN,
            "",
            f"_Offline LLM-judge pass (`eval/run_ragas.py`, `MODE={mode}`), {n} answered questions. "
            "Runs AFTER answers are generated, outside the single-call answer path. LLM-judged, so "
            "noisy run-to-run; the deterministic Tier-1 table is the anchor._",
            "",
            "| RAGAS metric | Score |",
            "|---|---|",
            f"| faithfulness | {scores['faithfulness']:.2f} |",
            f"| answer_relevancy | {scores['answer_relevancy']:.2f} |",
            f"| context_precision | {scores['context_precision']:.2f} |",
            f"| **equal mean** | **{scores['mean']:.2f}** |",
            "",
            RAGAS_END,
        ]
    )


def write_report(report: str, path: Path = EVAL_NOTES_PATH) -> None:
    """Splice the RAGAS block into EVAL_NOTES.md between the RAGAS markers.

    Args:
        report: The generated block (already wrapped in the markers).
        path: The EVAL_NOTES path.
    """
    text = path.read_text(encoding="utf-8")
    if RAGAS_BEGIN in text and RAGAS_END in text:
        head = text[: text.index(RAGAS_BEGIN)]
        tail = text[text.index(RAGAS_END) + len(RAGAS_END):]
        text = head + report + tail
    else:
        text = text.rstrip() + "\n\n" + report + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    """Generate answers, run the offline RAGAS judge, and write the scores to EVAL_NOTES."""
    settings = Settings.from_env()
    print(f"building RAGAS dataset; mode={settings.mode}", file=sys.stderr)
    records = build_records(settings)
    scores = score(records, settings)
    write_report(render_report(scores, len(records), settings.mode))
    print(f"wrote RAGAS scores to {EVAL_NOTES_PATH}: {scores}", file=sys.stderr)


if __name__ == "__main__":
    main()

"""S9 front-end: the Streamlit page that puts a face on the spine.

One page: a question box, the grounded answer with its citations, a sources panel, the per-entity
coverage readout, the single-call / cost / latency readout, and a QueryPlan sidebar that makes the
retrieval legible. The page is presentation only. All orchestration lives in
:func:`fde_rag.pipeline.answer_question`; this module wires it to widgets and renders what comes
back. It never makes a second model call, and the cost readout ("1 generation call" + model +
tokens + cost + latency) is how the demo makes that invariant visible.

The four happy/unhappy render branches are kept visually distinct on purpose (the render matrix in
the S9 plan): a grounded answer, an abstention (the corpus doesn't cover it), a retrieval-backend
outage, and a generation-service outage, plus the no-index-built and live-mode-no-key cases.
Collapsing an outage into an abstention would let a network failure read as a confident "the filings
don't cover this," which in this domain is the disqualifying move; the lower layers raise vs return,
and this page's job is not to flatten that.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run fde_rag/app.py` puts this file's own directory (fde_rag/) on sys.path, not the repo
# root, so the `fde_rag` package can't be imported the way pytest (via conftest.py) makes it work.
# Put the repo root on the path before importing the package so the documented run command works from
# a fresh clone with nothing installed.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402  (must follow the sys.path bootstrap above)
from dotenv import load_dotenv  # noqa: E402

from fde_rag.config import INDEX_DIR, Settings  # noqa: E402
from fde_rag.generate import GenerationError  # noqa: E402
from fde_rag.index import IndexBundle, load_index  # noqa: E402
from fde_rag.pipeline import QueryOutcome, Turn, answer_question  # noqa: E402
from fde_rag.retrieve import InvertedIndex, build_inverted_index  # noqa: E402

# The three demo questions from the brief. B1 (the first) is the "example request ready to execute":
# multi-entity, comparative, and the spine's headline case.
B1_QUESTION: str = (
    "What are the primary risk factors facing Apple, Tesla, and JPMorgan, and how do they compare?"
)
DEMO_QUESTIONS: list[str] = [
    B1_QUESTION,
    "How has NVIDIA's revenue and growth outlook changed over the last two years?",
    "What regulatory risks do the major pharmaceutical companies face, and how are they addressing them?",
]


@st.cache_resource(show_spinner=False)
def _load_cached(index_dir: str) -> tuple[IndexBundle, InvertedIndex]:
    """Load the committed index and build the inverted index once, cached across reruns.

    Streamlit reruns the whole script on every interaction, and ``load_index`` re-fits BM25 over the
    committed index (a few seconds, but re-paid on every rerun), so this must be cached. The cache key
    is the index dir string
    only: ``load_index`` ignores ``Settings`` (``index.py:519``), and neither ``Settings`` (a Pydantic
    model) nor ``IndexBundle`` (holds a FAISS object) is cleanly hashable, so keeping ``Settings`` out
    of the signature avoids an unhashable-arg error for no benefit.

    Args:
        index_dir: The committed index directory, as a string (the hashable cache key).

    Returns:
        The loaded ``(IndexBundle, InvertedIndex)`` pair.

    Raises:
        RuntimeError: The index artifact is missing (build it first). The message names the command.
    """
    bundle = load_index(Path(index_dir))
    inv = build_inverted_index(bundle.chunks)
    return bundle, inv


def _resolve_settings(base: Settings, session_mode: str) -> Settings:
    """Overlay the session-chosen mode onto the env-derived settings.

    The session radio's choice is overlaid via ``model_copy`` rather than rebuilt from env, which
    keeps the key/host fields and just swaps ``mode`` (OD-22). ``base`` is the one
    ``Settings.from_env()`` ``main`` already read, so env is read once per run, not twice.

    Args:
        base: The env-derived settings (``Settings.from_env()``), read once in ``main``.
        session_mode: The mode the sidebar radio selected (``"live"`` or ``"local"``).

    Returns:
        The per-run :class:`~fde_rag.config.Settings`.
    """
    return base.model_copy(update={"mode": session_mode})


def _render_sidebar(default_mode: str, no_key: bool) -> str:
    """Render the sidebar (what-this-is, the one-call note, the mode control) and return the mode.

    Args:
        default_mode: The mode to preselect (``local`` on a fresh clone with no key).
        no_key: Whether ``live`` was the env default but no ``ANTHROPIC_API_KEY`` was found.

    Returns:
        The mode the operator selected (``"live"`` or ``"local"``).
    """
    st.sidebar.title("FDE RAG: SEC filings Q&A")
    st.sidebar.write(
        "Ask a business question about 10-K / 10-Q filings. The answer is produced in exactly one "
        "model call; retrieval and context-balancing run before it."
    )
    modes = ["local", "live"]
    chosen = st.sidebar.radio(
        "Answer model",
        modes,
        index=modes.index(default_mode),
        help="local = Llama via Ollama (keyless, on-box). live = claude-sonnet-4-6 (needs ANTHROPIC_API_KEY).",
    )
    if no_key:
        st.sidebar.caption("No ANTHROPIC_API_KEY found, defaulting to local. Set the key to use the live model.")
    return chosen


def _render_query_plan(outcome: QueryOutcome) -> None:
    """Render the QueryPlan in the sidebar so the retrieval is legible during the demo.

    Args:
        outcome: The query outcome holding the plan.
    """
    plan = outcome.plan
    st.sidebar.divider()
    st.sidebar.subheader("Query plan")
    if outcome.entities_inherited:
        # Carry-forward fired: this followup named no company, so it inherited the prior turn's
        # entities. Surfacing it keeps the retrieval legible (the user sees why Apple came back).
        st.sidebar.caption("Entities inherited from the previous turn (follow-up).")
    st.sidebar.write(f"**Entities:** {', '.join(plan.entities) or '(none)'}")
    if plan.sections:
        st.sidebar.write(f"**Sections:** {', '.join(plan.sections)}")
    if plan.years:
        st.sidebar.write(f"**Years:** {', '.join(str(y) for y in plan.years)}")
    flags = [
        name
        for name, on in (("temporal", plan.is_temporal), ("comparative", plan.is_comparative), ("numeric", plan.is_numeric))
        if on
    ]
    st.sidebar.write(f"**Flags:** {', '.join(flags) or '(none)'}")
    if plan.focus_entity:
        st.sidebar.write(f"**Focus:** {plan.focus_entity}")
    # resolved is always populated for a non-abstain plan; ambiguous/unresolved stay empty in the
    # spine (S6 note), so show them only when populated, an empty list there is expected, not a bug.
    st.sidebar.write(f"**Resolved:** {', '.join(plan.resolution.resolved) or '(none)'}")
    if plan.resolution.ambiguous:
        st.sidebar.write(f"**Ambiguous:** {', '.join(plan.resolution.ambiguous)}")
    if plan.resolution.unresolved:
        st.sidebar.write(f"**Unresolved:** {', '.join(plan.resolution.unresolved)}")


def _render_sources(outcome: QueryOutcome, bundle: IndexBundle) -> None:
    """Render the sources panel from the enriched, in-context citations.

    Shows one entry per ``result.valid_citations`` item. The metadata (company / ticker / filing
    type / year / section) is derived from the index, not trusted from the model (OD-20), so it's
    authoritative; but each entry is framed as "points at a real retrieved chunk," NOT as a verified
    number (numeric verification is Hardening 2). A grounded answer can still come back with no valid
    citations (the model cited nothing, or every cited id failed the membership check); that gets an
    explicit line so it reads as a real weak state, not a blank-panel rendering bug.

    Args:
        outcome: The query outcome holding the citations.
        bundle: The loaded index, for the full company name behind a cited chunk_id.
    """
    st.subheader("Sources")
    st.caption("Each citation points at a real retrieved chunk. Numbers are not independently verified.")
    citations = outcome.result.valid_citations
    if not citations:
        st.write("No in-context citations returned.")
        return
    for cit in citations:
        row = bundle.id_to_row.get(cit.chunk_id)
        company = bundle.chunks[row].company if row is not None else cit.ticker
        section = cit.section or "Unlabeled section"
        with st.expander(f"{company} ({cit.ticker}) - {cit.filing_type} {cit.calendar_year} - {section}"):
            st.write(f"**Claim:** {cit.claim}")
            if cit.quoted_span:
                st.markdown(f"> {cit.quoted_span}")


def _render_invalid_citations(outcome: QueryOutcome) -> None:
    """Warn on any model citation whose chunk_id isn't in the retrieved set (the membership gate).

    Usually empty. When non-empty it's a strong honesty signal: the model pointed at an id that
    isn't a provided chunk, so it's shown but never trusted (OD-11 / OD-18).

    Args:
        outcome: The query outcome holding the invalid citations.
    """
    invalid = outcome.result.invalid_citations
    if not invalid:
        return
    st.warning("The model cited an id that is not in the retrieved set. Shown, not trusted:")
    for ref in invalid:
        st.write(f"- `{ref.chunk_id}`: {ref.claim}")


def _render_coverage(outcome: QueryOutcome) -> None:
    """Render the per-entity coverage table: the balanced-retrieval proof for multi-entity questions.

    Args:
        outcome: The query outcome holding the per-entity blocks.
    """
    blocks = outcome.ctx.blocks
    if not blocks:
        return
    st.subheader("Per-entity coverage")
    rows = [
        {"Ticker": b.ticker, "Company": b.company, "Chunks used": len(b.rows), "Dropped (budget)": b.dropped}
        for b in blocks
    ]
    st.table(rows)


def _render_cost(outcome: QueryOutcome) -> None:
    """Render the single-call / cost / latency readout that makes the one-call invariant visible.

    Cost shows "n/a (local)" in local mode and "n/a" on abstain, never "$0.00" (keeps the demo story
    honest). Tokens come from ``result.usage`` (``GenUsage | None``); model and price are read from
    ``result.model``, never hard-coded.

    Args:
        outcome: The query outcome holding the usage / cost / latency.
    """
    result = outcome.result
    st.subheader("This answer: 1 generation call")
    if not result.called:
        st.caption("No model call was made (abstention). Cost and latency: n/a.")
        return
    usage = result.usage
    in_tok = usage.input_tokens if usage else 0
    out_tok = usage.output_tokens if usage else 0
    # called is True here (we returned above otherwise), so usage is always set. cost_usd is None
    # only in local mode (Ollama is keyless), so the two-way split is exhaustive.
    if result.cost_usd is not None:
        cost = f"${result.cost_usd:.4f}"
    else:
        cost = "n/a (local)"
    latency = f"{result.latency_s:.2f}s" if result.latency_s is not None else "n/a"
    cols = st.columns(4)
    cols[0].metric("Model", result.model or "n/a")
    cols[1].metric("Tokens (in / out)", f"{in_tok} / {out_tok}")
    cols[2].metric("Cost", cost)
    cols[3].metric("Latency", latency)


def _render_outcome(outcome: QueryOutcome, bundle: IndexBundle) -> None:
    """Render a returned outcome: the abstention banner, or the grounded answer and its surfaces.

    Args:
        outcome: The query outcome to render.
        bundle: The loaded index, for citation company-name lookup.
    """
    result = outcome.result
    if result.answer.abstained or not result.called:
        # Abstention: the corpus doesn't cover the question. Unmistakably an abstention, never styled
        # as a confident answer. Source the text from reason on the no-call short-circuit.
        text = result.reason if not result.called and result.reason else result.answer.answer
        st.info(f"Not covered by the provided filings.\n\n{text}")
        # On a model-driven abstention (called=True) retrieval still ran, so the coverage table
        # explains what was retrieved before the model declined. It no-ops on the no-call path
        # (out-of-corpus abstain has no blocks).
        _render_coverage(outcome)
        _render_cost(outcome)
        return

    st.subheader("Answer")
    st.markdown(result.answer.answer)
    if result.answer.coverage_notes:
        st.caption(f"Coverage notes: {result.answer.coverage_notes}")
    _render_sources(outcome, bundle)
    _render_invalid_citations(outcome)
    _render_coverage(outcome)
    _render_cost(outcome)


def _render_thread(history: list[Turn], last_outcome: QueryOutcome | None, bundle: IndexBundle) -> None:
    """Render the conversation as a chat thread: prior Q&A plain, the latest turn with full surfaces.

    Older turns show as plain question/answer chat bubbles (the prose is enough to read the thread).
    The latest turn renders the rich answer (sources, coverage, the one-call cost readout) from
    ``last_outcome``, which is kept in session state so touching a widget after an answer re-renders
    instead of wiping the screen. When ``last_outcome`` is missing (e.g. an outage cleared it), the
    latest turn falls back to its stored prose.

    Args:
        history: The conversation history, oldest first.
        last_outcome: The latest turn's full outcome, or ``None`` if it was cleared.
        bundle: The loaded index, for citation company-name lookup.
    """
    for turn in history[:-1]:
        with st.chat_message("user"):
            st.markdown(turn.question)
        with st.chat_message("assistant"):
            st.markdown(turn.answer)
    if not history:
        return
    latest = history[-1]
    with st.chat_message("user"):
        st.markdown(latest.question)
    with st.chat_message("assistant"):
        if last_outcome is not None:
            _render_outcome(last_outcome, bundle)
        else:
            st.markdown(latest.answer)


def main() -> None:
    """Wire the index, settings, input widgets, and the one pipeline call, then render the outcome."""
    # Load .env into the process env so live mode picks up ANTHROPIC_API_KEY the way the README says
    # (Settings.from_env reads os.environ only). Explicit repo-root path so it works regardless of the
    # working directory; load_dotenv does not override a key already set in the shell.
    load_dotenv(_REPO_ROOT / ".env")
    st.set_page_config(page_title="FDE RAG: SEC filings Q&A", layout="wide")

    # Load the index once (cached). A missing artifact is the no-index case: show the build command.
    try:
        with st.spinner("Loading the index..."):
            bundle, inv = _load_cached(str(INDEX_DIR))
    except RuntimeError as exc:
        st.error(f"Index not loaded: {exc}")
        st.stop()

    # Mode + the fresh-clone guarantee: default the session to local when live is the env default but
    # no key is present, so a fresh clone just works (OD-22).
    env_settings = Settings.from_env()
    no_key = env_settings.mode == "live" and not env_settings.anthropic_api_key
    default_mode = "local" if no_key else env_settings.mode
    chosen_mode = _render_sidebar(default_mode, no_key)
    settings = _resolve_settings(env_settings, chosen_mode)

    # Conversation state lives in session_state, so it survives the script reruns Streamlit fires on
    # every widget interaction. history drives carry-forward + memory; last_outcome keeps the latest
    # turn's rich surfaces (sources, cost) renderable across reruns. Session-only: a reload starts
    # fresh, no database (S10 Stage B).
    if "history" not in st.session_state:
        st.session_state["history"] = []
    history: list[Turn] = st.session_state["history"]

    if st.sidebar.button("Clear conversation", disabled=not history):
        st.session_state["history"] = []
        st.session_state.pop("last_outcome", None)
        st.session_state.pop("error", None)
        st.rerun()

    st.title("Ask the filings")

    # The example one-click (the "example request ready to execute"), offered before a conversation
    # starts. B1 is the headline multi-entity comparative case; clicking seeds it as the next turn.
    if not history:
        st.caption("Try one of the brief's questions, or type your own below.")
        for i, demo in enumerate(DEMO_QUESTIONS):
            if st.button(demo, key=f"example_{i}"):
                st.session_state["pending_question"] = demo
                st.rerun()

    # A pending example takes precedence over the chat box this run; otherwise read the chat input.
    typed = st.chat_input("Ask about the filings, or a follow-up like 'how about its revenue?'")
    question = st.session_state.pop("pending_question", None) or typed

    if question is not None:
        if not question.strip():
            st.warning("Type a question first.")  # G1: the empty/whitespace guard, carried from S9
        else:
            try:
                with st.spinner("Retrieving and answering (one model call)..."):
                    outcome = answer_question(question, bundle, inv, settings, history=history)
            except RuntimeError as exc:
                # assemble_context's embed_query failed: the retrieval backend is down. An outage, not
                # "not found", and not appended to the thread (there's no answer). Clear the stale
                # rich outcome so the error doesn't render beside a previous answer.
                st.session_state.pop("last_outcome", None)
                st.session_state["error"] = f"Retrieval service unavailable: {exc}"
            except GenerationError as exc:
                # The one generation call failed. The live-mode-no-key case gets the actionable fix;
                # otherwise it's a generation-service outage. Both are distinct from abstention.
                st.session_state.pop("last_outcome", None)
                if "ANTHROPIC_API_KEY" in str(exc):
                    st.session_state["error"] = (
                        "Live mode needs ANTHROPIC_API_KEY. Set the key in .env, or switch to local in the sidebar."
                    )
                else:
                    st.session_state["error"] = f"Answer service unavailable: {exc}"
            else:
                # A clean turn (including an abstention) is appended so it joins the thread and feeds
                # carry-forward. entities is the plan that drove retrieval (inherited or fresh).
                st.session_state.pop("error", None)
                history.append(
                    Turn(question=question, answer=outcome.result.answer.answer, entities=outcome.plan.entities)
                )
                st.session_state["last_outcome"] = outcome

    last_outcome: QueryOutcome | None = st.session_state.get("last_outcome")
    if last_outcome is not None:
        _render_query_plan(last_outcome)
    _render_thread(history, last_outcome, bundle)
    error = st.session_state.get("error")
    if error:
        st.error(error)


if __name__ == "__main__":
    main()

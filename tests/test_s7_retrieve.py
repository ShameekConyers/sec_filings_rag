"""S7 golden tests: query analysis, RRF fusion, per-entity retrieve, and balanced assembly.

Cases A-D are offline. A needs only the inverted index (entity resolution). B is pure math, no
index. C and D load the committed index once via a module-scoped fixture and feed a query vector
reconstructed from a real chunk's own stored vector, so the whole retrieve + assembly path runs with
no Ollama. Case E is the one online test: it embeds through ``embed_query`` and is skipped when
Ollama isn't up. None of these make a generation call or read an API key.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from fde_rag.config import EMBED_MODEL, OLLAMA_HOST, Settings
from fde_rag.index import IndexBundle, load_index
from fde_rag.retrieve import (
    InvertedIndex,
    ScoredRow,
    _assemble_with_query_vec,
    _rrf_fuse,
    analyze_query,
    assemble_context,
    build_inverted_index,
    candidate_rows,
    retrieve_entity,
)

_B1_QUESTION = "What are the primary risk factors facing Apple, Tesla, and JPMorgan?"


@pytest.fixture(scope="module")
def bundle() -> IndexBundle:
    """Load the committed index once for the module (offline, re-fits BM25).

    Returns:
        The loaded :class:`fde_rag.index.IndexBundle`.
    """
    return load_index()


@pytest.fixture(scope="module")
def inv(bundle: IndexBundle) -> InvertedIndex:
    """Build the inverted index over the loaded chunks once for the module.

    Args:
        bundle: The loaded index bundle.

    Returns:
        The :class:`InvertedIndex` over ``bundle.chunks``.
    """
    return build_inverted_index(bundle.chunks)


def _ollama_up(host: str) -> bool:
    """Probe whether Ollama is reachable on ``host`` with ``nomic-embed-text`` pulled.

    Args:
        host: The Ollama base URL.

    Returns:
        ``True`` if the tags endpoint answers and lists the embed model; ``False`` on any error.
    """
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return False
    return any(EMBED_MODEL in model.get("name", "") for model in tags.get("models", []))


# --- Case A: query analysis (offline, needs only inv for entity resolution) -----------------------


def test_a_b1_multi_entity_risk(inv: InvertedIndex) -> None:
    """The B1 demo question resolves three issuers, Risk Factors, comparative, not temporal."""
    plan = analyze_query("Apple, Tesla, and JPMorgan risk factors", inv)
    assert plan.entities == ["AAPL", "TSLA", "JPM"]
    assert plan.sections == ["Risk Factors"]
    assert plan.is_comparative is True
    assert plan.is_temporal is False
    assert plan.focus_entity is None
    assert plan.resolution.resolved == ["AAPL", "TSLA", "JPM"]


def test_a_nvidia_temporal_numeric(inv: InvertedIndex) -> None:
    """The NVIDIA revenue-over-time question is single-entity, temporal, numeric, MD&A/financials."""
    plan = analyze_query("How has NVIDIA's revenue changed over the last two years?", inv)
    assert plan.entities == ["NVDA"]
    assert plan.is_temporal is True
    assert plan.is_numeric is True
    assert plan.focus_entity == "NVDA"
    assert "MD&A" in plan.sections
    assert "Financial Statements" in plan.sections


def test_a_pharma_group_expansion(inv: InvertedIndex) -> None:
    """The pharma sector phrase expands to the present pharma tickers (OD-14), not abstention."""
    plan = analyze_query("What regulatory risks do the major pharmaceutical companies face?", inv)
    assert plan.entities == ["JNJ", "PFE", "MRK", "ABBV", "LLY"]
    assert "Legal Proceedings" in plan.sections or "Risk Factors" in plan.sections
    assert plan.is_comparative is True


def test_a_banks_group(inv: InvertedIndex) -> None:
    """The "major banks" phrase resolves to the present banks, JPM and BAC."""
    assert analyze_query("How do major banks differ?", inv).entities == ["JPM", "BAC"]


def test_a_out_of_corpus_abstains(inv: InvertedIndex) -> None:
    """An out-of-corpus company resolves to nothing (the abstention seam)."""
    assert analyze_query("Spotify guidance", inv).entities == []


def test_a_bare_bank_no_group(inv: InvertedIndex) -> None:
    """Singular "bank" is not a group key, so a sentence with no issuer named abstains."""
    assert analyze_query("the bank reported a loss", inv).entities == []


def test_a_named_then_group_union_first_mention(inv: InvertedIndex) -> None:
    """A named company before a group phrase leads; the group's duplicate of it is dropped."""
    plan = analyze_query("how does Pfizer compare to other pharmaceutical companies", inv)
    assert plan.entities == ["PFE", "JNJ", "MRK", "ABBV", "LLY"]


def test_a_entities_subset_of_present(inv: InvertedIndex) -> None:
    """Every resolved ticker is a present issuer (named and group tickers both filtered)."""
    for question in (
        "Apple, Tesla, and JPMorgan risk factors",
        "What regulatory risks do the major pharmaceutical companies face?",
        "How do the big tech companies compare?",
    ):
        plan = analyze_query(question, inv)
        assert set(plan.entities) <= set(inv.tickers)


# --- Case B: RRF fusion math (pure, no index) -----------------------------------------------------


def test_b_rrf_appears_in_both_outscores_once() -> None:
    """A row in both lists outscores a row in only one; k=60; exact 1/(k+rank) math."""
    dense = [10, 11, 12]  # 11 is mid in dense
    bm25 = [11, 20, 21]   # 11 is top in bm25
    fused = dict(_rrf_fuse([dense, bm25], k=60))
    # Row 11: dense rank 2 (1/62) + bm25 rank 1 (1/61). Row 10: dense rank 1 only (1/61).
    assert fused[11] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[10] == pytest.approx(1 / 61)
    assert fused[11] > fused[10]  # in both beats top-of-one


def test_b_rrf_top_of_either_beats_low_in_both() -> None:
    """A row top-ranked in one list outscores a row ranked low in both."""
    dense = [1, 2, 3, 4, 5]
    bm25 = [5, 2, 3, 4, 1]  # row 1 is top of dense, bottom of bm25; row 4 is mid-low in both
    fused = dict(_rrf_fuse([dense, bm25], k=60))
    assert fused[1] > fused[4]


def test_b_rrf_sorted_ties_break_by_row() -> None:
    """Output is sorted by score descending, and equal scores break by ascending row."""
    # Rows 7 and 9 each appear once at rank 1 of one list: equal score, 7 must come first.
    fused = _rrf_fuse([[7], [9]], k=60)
    assert fused[0][1] == fused[1][1]
    assert [row for row, _ in fused] == [7, 9]


# --- Case C: per-entity retrieve + balanced assembly (offline, reconstruct-as-query) --------------


@pytest.fixture(scope="module")
def aapl_query_vec(bundle: IndexBundle, inv: InvertedIndex) -> np.ndarray:
    """Reconstruct a real AAPL Risk Factors vector to use as an offline query vector.

    Args:
        bundle: The loaded index bundle.
        inv: The inverted index.

    Returns:
        A unit-norm query vector (a stored AAPL risk-factors chunk's own embedding).
    """
    rows = candidate_rows("AAPL", ["Risk Factors"], inv, bundle.id_to_row)
    return bundle.faiss_index.reconstruct(rows[0])


def test_c_retrieve_entity_stays_inside_candidate_set(
    bundle: IndexBundle, inv: InvertedIndex, aapl_query_vec: np.ndarray
) -> None:
    """retrieve_entity ranks exactly the candidate rows, never reaches outside them."""
    rows = candidate_rows("TSLA", ["Risk Factors"], inv, bundle.id_to_row)
    bm25_scores = np.asarray(bundle.bm25.get_scores(["risk", "factors"]))
    scored = retrieve_entity(aapl_query_vec, bm25_scores, rows, bundle)
    assert {sr.row for sr in scored} == set(rows)
    assert all(isinstance(sr, ScoredRow) for sr in scored)
    # Sorted by rrf_score descending.
    assert [sr.rrf_score for sr in scored] == sorted((sr.rrf_score for sr in scored), reverse=True)


def test_c_all_three_entities_present_and_balanced(
    bundle: IndexBundle, inv: InvertedIndex, aapl_query_vec: np.ndarray
) -> None:
    """The B1 question yields all three issuers, none starved, shares respected after the floor."""
    plan = analyze_query("Apple, Tesla, and JPMorgan risk factors", inv)
    ctx = _assemble_with_query_vec(_B1_QUESTION, plan, bundle, inv, aapl_query_vec, budget_tokens=48000)
    assert {b.ticker for b in ctx.blocks} == {"AAPL", "TSLA", "JPM"}
    assert all(len(b.rows) >= 1 for b in ctx.blocks)
    share = 48000 // 3
    assert all(b.used_tokens <= share or len(b.rows) == 1 for b in ctx.blocks)


def test_c_chunk_ids_match_rendered_rows(
    bundle: IndexBundle, inv: InvertedIndex, aapl_query_vec: np.ndarray
) -> None:
    """ctx.chunk_ids is exactly the set of chunk_ids actually rendered (the guard's membership set)."""
    plan = analyze_query("Apple, Tesla, and JPMorgan risk factors", inv)
    ctx = _assemble_with_query_vec(_B1_QUESTION, plan, bundle, inv, aapl_query_vec, budget_tokens=48000)
    expected = {bundle.chunks[sr.row].chunk_id for b in ctx.blocks for sr in b.rows}
    assert ctx.chunk_ids == expected
    # Every rendered id is a real chunk_id that round-trips through id_to_row.
    assert all(cid in bundle.id_to_row for cid in ctx.chunk_ids)


def test_c_render_boundaries_and_bodies(
    bundle: IndexBundle, inv: InvertedIndex, aapl_query_vec: np.ndarray
) -> None:
    """The rendered text carries a hard boundary per entity, the bracketed chunk_id, and the bodies."""
    plan = analyze_query("Apple, Tesla, and JPMorgan risk factors", inv)
    ctx = _assemble_with_query_vec(_B1_QUESTION, plan, bundle, inv, aapl_query_vec, budget_tokens=48000)
    assert "### END APPLE INC - figures above are Apple Inc only ###" in ctx.text
    assert "### END TESLA INC" in ctx.text
    jpm_company = next(b.company for b in ctx.blocks if b.ticker == "JPM")
    assert f"### END {jpm_company.upper()}" in ctx.text
    # Each rendered chunk's body and bracketed id appear verbatim in the text.
    for block in ctx.blocks:
        for sr in block.rows:
            chunk = bundle.chunks[sr.row]
            assert f"[{chunk.chunk_id}]" in ctx.text
            assert chunk.body_text in ctx.text


def test_c_one_chunk_floor_under_tiny_budget(
    bundle: IndexBundle, inv: InvertedIndex, aapl_query_vec: np.ndarray
) -> None:
    """A budget smaller than any chunk still gives every entity exactly its top chunk (no starvation)."""
    plan = analyze_query("Apple, Tesla, and JPMorgan risk factors", inv)
    ctx = _assemble_with_query_vec(_B1_QUESTION, plan, bundle, inv, aapl_query_vec, budget_tokens=1)
    assert {b.ticker for b in ctx.blocks} == {"AAPL", "TSLA", "JPM"}
    assert all(len(b.rows) == 1 for b in ctx.blocks)


# --- Case D: abstention (offline, no embedding attempted) -----------------------------------------


def test_d_abstain_no_embedding(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """An out-of-corpus question abstains with empty blocks/text and a reason, doing no retrieval.

    ``assemble_context`` would embed for a resolved question; here it must return before any embed,
    so this runs even with Ollama down. A sentinel settings with a bogus host proves no embed call
    is made (an embed would fail to connect; abstention returns first).
    """
    plan = analyze_query("Spotify guidance", inv)
    settings = Settings(ollama_host="http://127.0.0.1:1")  # unroutable: an embed here would raise
    ctx = assemble_context("Spotify guidance", plan, bundle, inv, settings)
    assert ctx.abstain is True
    assert ctx.blocks == []
    assert ctx.text == ""
    assert ctx.reason is not None
    assert ctx.chunk_ids == frozenset()


# --- Case E: Ollama smoke (online, skip if unreachable) -------------------------------------------


@pytest.mark.skipif(not _ollama_up(OLLAMA_HOST), reason="Ollama not reachable with nomic-embed-text")
def test_e_real_embed_three_entity_coverage(bundle: IndexBundle, inv: InvertedIndex) -> None:
    """The real embed_query path gives the same three-entity coverage as the offline Case C."""
    plan = analyze_query("Apple, Tesla, and JPMorgan risk factors", inv)
    ctx = assemble_context(_B1_QUESTION, plan, bundle, inv, Settings.from_env())
    assert ctx.abstain is False
    assert {b.ticker for b in ctx.blocks} == {"AAPL", "TSLA", "JPM"}
    assert all(len(b.rows) >= 1 for b in ctx.blocks)

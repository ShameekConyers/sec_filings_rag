"""S6 golden tests: the inverted index, the curated alias resolver, and candidate_rows.

All offline. Case A and Case C load the real committed index once via a module-scoped fixture (it
re-fits BM25 over 44,743 chunks, a few seconds, so share it). Case B needs no index. None call
Ollama or read a key. The build is read, never re-run: the inverted index is built from
``load_index().chunks``.
"""

from __future__ import annotations

import pytest

from fde_rag.index import load_index
from fde_rag.retrieve import (
    InvertedIndex,
    build_inverted_index,
    candidate_rows,
    resolve_entities,
)


@pytest.fixture(scope="module")
def bundle():
    """Load the committed index once for the module (offline, re-fits BM25).

    Returns:
        The loaded :class:`fde_rag.index.IndexBundle`.
    """
    return load_index()


@pytest.fixture(scope="module")
def inv(bundle) -> InvertedIndex:
    """Build the inverted index over the loaded chunks once for the module.

    Args:
        bundle: The loaded index bundle.

    Returns:
        The :class:`InvertedIndex` over ``bundle.chunks``.
    """
    return build_inverted_index(bundle.chunks)


# --- Case A: inverted-index coverage and partition (corpus-wide, offline) --------------------------


def test_a_every_chunk_indexed_once(bundle, inv) -> None:
    """Every loaded chunk lands in by_ticker exactly once (a partition of the corpus)."""
    assert sum(len(v) for v in inv.by_ticker.values()) == len(bundle.chunks)


def test_a_53_issuers_ms_absent(inv) -> None:
    """53 issuers have chunks; MS's only filing yields zero chunks so it drops out."""
    assert len(inv.tickers) == 53
    assert "MS" not in inv.tickers


def test_a_ids_match_their_ticker(bundle, inv) -> None:
    """Every id in a ticker's list belongs to a chunk with that ticker."""
    for cid in inv.by_ticker["AAPL"]:
        assert bundle.chunks[bundle.id_to_row[cid]].ticker == "AAPL"


def test_a_section_list_is_subset_with_right_section(bundle, inv) -> None:
    """A (ticker, section) list is a subset of the ticker's ids, and each id has that section."""
    section_ids = inv.by_ticker_section[("AAPL", "Risk Factors")]
    assert set(section_ids) <= set(inv.by_ticker["AAPL"])
    for cid in section_ids:
        assert bundle.chunks[bundle.id_to_row[cid]].section_canonical == "Risk Factors"


def test_a_none_section_excluded_only_from_section_index(bundle, inv) -> None:
    """None-section chunks stay in by_ticker but never key into by_ticker_section."""
    none_section = [c for c in bundle.chunks if c.section_canonical is None]
    if none_section:  # only meaningful if S4 left any chunk untagged
        sample = none_section[0]
        assert sample.chunk_id in inv.by_ticker[sample.ticker]
    # No by_ticker_section key has a None second element (can't key on None).
    assert all(section is not None for _, section in inv.by_ticker_section)


# --- Case B: alias resolution, the named cases (offline, no index) ---------------------------------


def _tickers(question: str) -> list[str]:
    """Resolve a question and return just the tickers, in order.

    Args:
        question: The raw question text.

    Returns:
        The resolved tickers in first-mention order.
    """
    return [m.ticker for m in resolve_entities(question)]


def test_b_misspelling_goggle() -> None:
    """The spec's named misspelling resolves: Goggle -> GOOG."""
    assert _tickers("Goggle earnings") == ["GOOG"]


def test_b_order_preserved() -> None:
    """Multiple entities resolve in first-mention order."""
    assert _tickers("Apple, Tesla, and JPMorgan risks") == ["AAPL", "TSLA", "JPM"]


def test_b_short_names() -> None:
    """Common short forms resolve to the right ticker."""
    assert _tickers("How did Coke do?") == ["KO"]
    assert _tickers("Facebook ad revenue") == ["META"]


def test_b_and_spelled_ampersand_variants() -> None:
    """Both the &-spelled and 'and'-spelled forms resolve for & companies."""
    assert _tickers("Johnson and Johnson litigation") == ["JNJ"]
    assert _tickers("Procter & Gamble margins") == ["PG"]


def test_b_out_of_corpus_returns_empty() -> None:
    """A company not in the corpus resolves to nothing (the abstention signal)."""
    assert _tickers("Spotify guidance") == []


def test_b_no_false_single_letter_or_substring() -> None:
    """No false match from a bare single-letter ticker or a substring collision."""
    assert _tickers("the bank reported a loss") == []
    assert _tickers("American history class") == []  # not AXP
    assert _tickers("I ate a pineapple") == []  # not AAPL


def test_b_whole_token_bac_not_ba() -> None:
    """A question with the token BAC resolves Bank of America, never BA (Boeing)."""
    assert _tickers("What did BAC report?") == ["BAC"]


def test_b_single_letter_tickers_resolve_by_name() -> None:
    """AT&T and Visa resolve by name (the 1-letter tickers T and V are not keys)."""
    assert _tickers("AT&T churn") == ["T"]
    assert _tickers("Visa interchange fees") == ["V"]


def test_b_short_ticker_collisions_dropped() -> None:
    """Bare MA/PG/DE/KO are not keys (they're real finance/English tokens); names still resolve.

    A false positive here is worse than a miss: it would pull the wrong issuer into the single-call
    context instead of abstaining. So these four resolve by name only, like the 1-letter tickers.
    """
    assert _tickers("the 50 day ma crossed up") == []  # moving average, not Mastercard
    assert _tickers("rated pg 13") == []  # a rating, not Procter & Gamble
    assert _tickers("a ko in round 3") == []  # knockout, not Coca-Cola
    assert _tickers("banco de mexico") == []  # "de" in a name, not Deere
    # The names still resolve to the right ticker.
    assert _tickers("Mastercard interchange fees") == ["MA"]
    assert _tickers("Procter & Gamble margins") == ["PG"]
    assert _tickers("John Deere equipment sales") == ["DE"]
    assert _tickers("How did Coke do?") == ["KO"]


def test_b_known_tickers_drops_ms(inv) -> None:
    """Morgan Stanley resolves from the map but is dropped when filtered to corpus tickers."""
    assert _tickers("Morgan Stanley trading") == ["MS"]
    assert resolve_entities("Morgan Stanley trading", known_tickers=inv.tickers) == []


# --- Case C: candidate_rows filtering and fail-open (offline) --------------------------------------


def test_c_section_filter(bundle, inv) -> None:
    """With a real section, rows are exactly that ticker's chunks in that section."""
    rows = candidate_rows("AAPL", ["Risk Factors"], inv, bundle.id_to_row)
    assert rows
    for r in rows:
        assert bundle.chunks[r].ticker == "AAPL"
        assert bundle.chunks[r].section_canonical == "Risk Factors"


def test_c_fail_open_empty_sections(bundle, inv) -> None:
    """Empty sections falls back to all of the ticker's rows."""
    rows = candidate_rows("AAPL", [], inv, bundle.id_to_row)
    expected = [bundle.id_to_row[cid] for cid in inv.by_ticker["AAPL"]]
    assert sorted(rows) == sorted(expected)


def test_c_fail_open_no_section_hit(bundle, inv) -> None:
    """A section with no chunks for this ticker falls back to all the ticker's rows."""
    # AAPL has no "Selected Financial Data" chunk, so the filter misses and we fail open.
    assert ("AAPL", "Selected Financial Data") not in inv.by_ticker_section
    rows = candidate_rows("AAPL", ["Selected Financial Data"], inv, bundle.id_to_row)
    expected = [bundle.id_to_row[cid] for cid in inv.by_ticker["AAPL"]]
    assert sorted(rows) == sorted(expected)


def test_c_multi_section_union(bundle, inv) -> None:
    """Two sections return the union of both sections' rows, each tagged with one of them."""
    sections = ["Risk Factors", "MD&A"]
    present = [s for s in sections if ("AAPL", s) in inv.by_ticker_section]
    assert len(present) >= 2, "test needs two real AAPL sections"
    rows = candidate_rows("AAPL", present, inv, bundle.id_to_row)
    expected = {bundle.id_to_row[cid] for s in present for cid in inv.by_ticker_section[("AAPL", s)]}
    assert set(rows) == expected
    assert all(bundle.chunks[r].section_canonical in present for r in rows)


def test_c_duplicate_section_deduped(bundle, inv) -> None:
    """A section repeated in the request can't double-count rows."""
    once = candidate_rows("AAPL", ["Risk Factors"], inv, bundle.id_to_row)
    twice = candidate_rows("AAPL", ["Risk Factors", "Risk Factors"], inv, bundle.id_to_row)
    assert twice == once
    assert len(rows := twice) == len(set(rows))  # no duplicate rows


def test_c_unknown_ticker_empty(bundle, inv) -> None:
    """An unknown ticker returns [] and never raises."""
    assert candidate_rows("ZZZZ", [], inv, bundle.id_to_row) == []
    assert candidate_rows("MS", [], inv, bundle.id_to_row) == []  # in map, absent from index

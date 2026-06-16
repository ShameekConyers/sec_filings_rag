"""Retrieval support (S6): the inverted index and the curated alias resolver.

S6 turns a multi-entity question into per-entity, section-filtered candidate sets. It builds two
lookup structures over the chunks ``load_index()`` already returns:

- An inverted index: ``ticker -> chunk_ids`` and ``(ticker, section) -> chunk_ids``. This is what
  lets retrieval pull a balanced set per issuer instead of one global top-k that starves all but the
  loudest company.
- A hand-curated alias map that resolves what the panel actually types ("Apple", "JPMorgan",
  "Goggle", "Coke") to a corpus ticker.

Everything here is pure, offline, and reads ``Chunk`` fields S4/S5 already populated. S6 never
re-chunks or re-runs the index build.

The full retrieval pipeline (QueryPlan parsing, per-entity dense+BM25 retrieve, RRF fusion, balanced
assembly, abstention) is S7. S6 hands S7 a resolver (question -> tickers) and a row helper
(``(ticker, sections) -> rows``, fail-open) so S7's code is about retrieval mechanics, not string
matching company names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fde_rag.config import Chunk


@dataclass(frozen=True)
class InvertedIndex:
    """Entity/section lookup over the loaded chunks (the S6 output, consumed by S7).

    ``by_ticker`` maps a ticker to every chunk_id for that issuer, in build/row order.
    ``by_ticker_section`` maps ``(ticker, section_canonical)`` to the chunk_ids in that section.
    ``tickers`` is the set of issuers present, the membership check for resolution/abstention.
    chunk_ids are stored (PHASE_PLAN's contract); S7 maps id -> row via ``bundle.id_to_row``.

    Attributes:
        by_ticker: ``ticker -> [chunk_id, ...]`` for every loaded chunk.
        by_ticker_section: ``(ticker, section_canonical) -> [chunk_id, ...]``, None-section excluded.
        tickers: The set of issuers that have at least one chunk.
    """

    by_ticker: dict[str, list[str]]
    by_ticker_section: dict[tuple[str, str], list[str]]
    tickers: frozenset[str]


def build_inverted_index(chunks: list[Chunk]) -> InvertedIndex:
    """Build the inverted index from the loaded chunks in one pass.

    Every chunk lands in ``by_ticker[chunk.ticker]``. A chunk whose ``section_canonical`` is not
    ``None`` also lands in ``by_ticker_section[(ticker, section_canonical)]``. A None-section chunk
    (S4 couldn't tag it) still goes in ``by_ticker`` but is skipped from ``by_ticker_section`` (you
    can't key on ``None``). Order within each list is the chunks-list order, so it stays stable and
    row-aligned.

    Args:
        chunks: The loaded chunks in build/row order (``load_index().chunks``).

    Returns:
        The populated :class:`InvertedIndex`.
    """
    by_ticker: dict[str, list[str]] = {}
    by_ticker_section: dict[tuple[str, str], list[str]] = {}
    for chunk in chunks:
        by_ticker.setdefault(chunk.ticker, []).append(chunk.chunk_id)
        if chunk.section_canonical is not None:
            key = (chunk.ticker, chunk.section_canonical)
            by_ticker_section.setdefault(key, []).append(chunk.chunk_id)
    return InvertedIndex(
        by_ticker=by_ticker,
        by_ticker_section=by_ticker_section,
        tickers=frozenset(by_ticker),
    )


# --- The alias map: the one piece a human curates (OD-10) ------------------------------------------
#
# A judgment list, not something to generate. Each issuer's surface forms get run through the same
# `normalize` as the question, so keys and the scanned text are in one normal form. Curation rules
# baked in here:
#
#  - `&` and "and": normalize turns "&" into a space ("johnson & johnson" -> "johnson johnson"), so
#    the "and"-spelled variant is added by hand for the issuers a user might type either way.
#  - Single-letter tickers (T for AT&T, V for Visa) are NOT keys: a one-letter token matches far too
#    much. Resolve those by name only ("at t", "visa").
#  - A few 2-letter tickers are also dropped as keys because the bare token is a real word in a
#    finance question, where a false positive is worse than a miss: it pulls the wrong issuer's
#    chunks into the single-call context instead of abstaining. Confirmed collisions: MA ("the 50 day
#    ma" = moving average), PG ("pg 13" = a rating), DE ("de" in names/foreign), KO ("a ko" =
#    knockout). Those four resolve by name only (mastercard, procter gamble, deere, coke). The 2-letter
#    tickers that aren't English words (GE, BA, GS, HD, VZ) stay keys.
#  - Whole-token matching (the `\b...\b` regex below) keeps "ba" (Boeing) from matching inside "bac"
#    (Bank of America). Do NOT "simplify" this into a substring scan.
#  - Common short forms and one known misspelling ("goggle" -> GOOG, the spec's named case) are
#    curated in alongside the headers.
_ISSUER_ALIASES: dict[str, list[str]] = {
    "AAPL": ["AAPL", "Apple Inc", "Apple"],
    "ABBV": ["ABBV", "AbbVie Inc", "AbbVie"],
    "ADBE": ["ADBE", "Adobe Inc", "Adobe"],
    "AMD": ["AMD", "Advanced Micro Devices Inc", "Advanced Micro Devices"],
    "AMZN": ["AMZN", "Amazon.com Inc", "Amazon.com", "Amazon"],
    "AXP": ["AXP", "American Express Company", "American Express", "Amex"],
    "BA": ["BA", "The Boeing Company", "Boeing"],
    "BAC": ["BAC", "Bank of America Corporation", "Bank of America"],
    "BLK": ["BLK", "BlackRock Inc", "BlackRock"],
    "BRK": ["BRK", "Berkshire Hathaway Inc", "Berkshire Hathaway", "Berkshire"],
    "CAT": ["CAT", "Caterpillar Inc", "Caterpillar"],
    "CMCSA": ["CMCSA", "Comcast Corporation", "Comcast"],
    "COST": ["COST", "Costco Wholesale Corporation", "Costco"],
    "CRM": ["CRM", "Salesforce Inc", "Salesforce"],
    "CSCO": ["CSCO", "Cisco Systems Inc", "Cisco"],
    "CVX": ["CVX", "Chevron Corporation", "Chevron"],
    # "&" -> space gives "deere company"; add the "and"-spelled variant by hand. Bare "DE" is NOT a
    # key ("de" is a real token in names/foreign text); resolve Deere by name.
    "DE": ["Deere & Company", "Deere and Company", "John Deere", "Deere"],
    "DIS": ["DIS", "The Walt Disney Company", "Walt Disney", "Disney"],
    # GE is a 2-letter ticker; kept as a key (whole-token, low false-hit risk over English text).
    "GE": ["GE", "General Electric Company", "General Electric"],
    "GOOG": ["GOOG", "Alphabet Inc", "Alphabet", "Google", "Goggle"],  # "goggle": known misspelling
    "GS": ["GS", "Goldman Sachs Group Inc", "Goldman Sachs", "Goldman"],
    "HD": ["HD", "The Home Depot Inc", "Home Depot"],
    "IBM": ["IBM", "International Business Machines Corp", "International Business Machines"],
    "INTC": ["INTC", "Intel Corporation", "Intel"],
    # "&" -> space gives "johnson johnson"; add the "and"-spelled variant by hand.
    "JNJ": ["JNJ", "Johnson & Johnson", "Johnson and Johnson"],
    "JPM": ["JPM", "JPMorgan Chase & Co", "JPMorgan Chase", "JPMorgan", "JP Morgan"],
    # Bare "KO" is NOT a key ("a ko" = knockout); resolve Coca-Cola by name.
    "KO": ["The Coca-Cola Company", "Coca-Cola", "Coca Cola", "Coke"],
    "LLY": ["LLY", "Eli Lilly and Company", "Eli Lilly", "Lilly"],
    "LMT": ["LMT", "Lockheed Martin Corporation", "Lockheed Martin", "Lockheed"],
    # Bare "MA" is NOT a key ("the 50 day ma" = moving average); resolve Mastercard by name.
    "MA": ["Mastercard Inc", "Mastercard"],
    "MCD": ["MCD", "McDonalds Corporation", "McDonalds", "McDonald's"],
    "META": ["META", "Meta Platforms Inc", "Meta", "Facebook"],
    "MRK": ["MRK", "Merck & Co Inc", "Merck"],
    "MS": ["MS", "Morgan Stanley"],  # in the map, but MS has zero chunks; resolves then abstains
    "MSFT": ["MSFT", "Microsoft Corporation", "Microsoft"],
    "NFLX": ["NFLX", "Netflix Inc", "Netflix"],
    "NKE": ["NKE", "Nike Inc", "Nike"],
    "NVDA": ["NVDA", "NVIDIA Corporation", "NVIDIA"],
    "ORCL": ["ORCL", "Oracle Corporation", "Oracle"],
    "PEP": ["PEP", "PepsiCo Inc", "PepsiCo", "Pepsi"],
    "PFE": ["PFE", "Pfizer Inc", "Pfizer"],
    # "&" -> space gives "procter gamble"; add the "and"-spelled variant by hand. Bare "PG" is NOT a
    # key ("pg 13" = a rating); resolve Procter & Gamble by name.
    "PG": ["Procter & Gamble Company", "Procter and Gamble", "Procter Gamble"],
    "RTX": ["RTX", "RTX Corporation", "Raytheon"],
    "SBUX": ["SBUX", "Starbucks Corporation", "Starbucks"],
    # T is a 1-letter ticker: NOT a key. "AT&T" -> "at t"; add the "and"-spelled "at and t".
    "T": ["AT&T Inc", "AT&T", "AT and T"],
    "TGT": ["TGT", "Target Corporation", "Target"],  # "target" is a common word; curated risk, kept
    "TMO": ["TMO", "Thermo Fisher Scientific Inc", "Thermo Fisher Scientific", "Thermo Fisher"],
    "TSLA": ["TSLA", "Tesla Inc", "Tesla"],
    "UNH": ["UNH", "UnitedHealth Group Inc", "UnitedHealth", "United Health"],
    "UPS": ["UPS", "United Parcel Service Inc", "United Parcel Service"],
    # V is a 1-letter ticker: NOT a key. Resolve Visa by name only.
    "V": ["Visa Inc", "Visa"],
    "VZ": ["VZ", "Verizon Communications Inc", "Verizon"],
    "WMT": ["WMT", "Walmart Inc", "Walmart"],
    "XOM": ["XOM", "Exxon Mobil Corporation", "ExxonMobil", "Exxon Mobil", "Exxon"],
}


def normalize(text: str) -> str:
    """Normalize a surface form or a question into one comparable form.

    Lowercase, replace every run of non-alphanumeric characters with a single space, and strip. So
    ``&``, ``.``, and ``'`` all become spaces and a join is never done: "J.P. Morgan" -> "j p
    morgan", "Johnson & Johnson" -> "johnson johnson", "AT&T" -> "at t". The same function builds the
    map keys and normalizes the scanned question, so both are in one normal form. Stopwords are kept
    on purpose (dumb and predictable); the "and"-spelled variants are curated by hand instead.

    Args:
        text: The raw surface form or question.

    Returns:
        The normalized string (lowercase, single-spaced, stripped).
    """
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _build_alias_map() -> dict[str, str]:
    """Compile the curated issuer aliases into a normalized ``alias -> ticker`` map.

    Runs every surface form in :data:`_ISSUER_ALIASES` through :func:`normalize` so the keys match
    the normalized question. Raises if two issuers claim the same normalized key, which would mean a
    curation collision rather than a silent last-writer-wins.

    Returns:
        The normalized alias map (``normalized surface -> ticker``).

    Raises:
        ValueError: If two different tickers map to the same normalized alias.
    """
    alias_map: dict[str, str] = {}
    for ticker, surfaces in _ISSUER_ALIASES.items():
        for surface in surfaces:
            key = normalize(surface)
            if key and alias_map.get(key, ticker) != ticker:
                raise ValueError(f"alias collision: {key!r} -> {alias_map[key]} and {ticker}")
            if key:
                alias_map[key] = ticker
    return alias_map


ALIAS_MAP: dict[str, str] = _build_alias_map()

# One compiled whole-token regex per alias key, built once at import. The `\b` anchors are what stop
# "apple" matching inside "pineapple" and "ba" matching inside "bac"; never replace this with a
# substring scan.
_ALIAS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b" + re.escape(key) + r"\b"), ticker) for key, ticker in ALIAS_MAP.items()
]


@dataclass(frozen=True)
class EntityMatch:
    """One resolved entity: the text matched, its ticker, and a confidence flag.

    ``confidence`` is "high" for every curated-map hit (exact ticker, full name, or a known short
    form / misspelling). The flag is the seam for a future fuzzy fallback (cut at MVP); nothing
    downstream branches on it yet.

    Attributes:
        surface: The normalized span of the question that matched.
        ticker: The resolved corpus ticker.
        confidence: "high" for a curated-map hit.
    """

    surface: str
    ticker: str
    confidence: str


def resolve_entities(
    question: str, known_tickers: frozenset[str] | None = None
) -> list[EntityMatch]:
    """Resolve the issuers named in a question via the curated alias map.

    Normalizes the question, finds every whole-token alias match, prefers the longest alias when keys
    overlap, and dedupes by ticker preserving first-mention order. Returns ``[]`` when no known
    issuer is named (the signal S7 uses for the abstention path).

    The matcher: collect every ``(start, end, ticker)`` across all compiled patterns, walk them
    sorted by start ascending then length descending, and accept a match only if it does not overlap
    an already-accepted span. That single greedy pass gives longest-match-wins at each position
    ("american express" beats a bare "american" if both were keys) and natural first-mention order.

    Args:
        question: The raw question text.
        known_tickers: If given, drop matches whose ticker is not in the loaded corpus (pass
            ``inv.tickers`` to make MS, in the map but absent from the index, resolve to empty too).

    Returns:
        One :class:`EntityMatch` per resolved ticker, in first-mention order.
    """
    norm = normalize(question)
    spans: list[tuple[int, int, str]] = []
    for pattern, ticker in _ALIAS_PATTERNS:
        for match in pattern.finditer(norm):
            spans.append((match.start(), match.end(), ticker))
    # Longest-match-wins at each position, then first-mention order: sort by start asc, length desc.
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    matches: list[EntityMatch] = []
    seen_tickers: set[str] = set()
    accepted_end = -1
    for start, end, ticker in spans:
        if start < accepted_end:
            continue  # overlaps an already-accepted (longer or earlier) span
        accepted_end = end
        if ticker in seen_tickers:
            continue
        if known_tickers is not None and ticker not in known_tickers:
            continue
        seen_tickers.add(ticker)
        matches.append(EntityMatch(surface=norm[start:end], ticker=ticker, confidence="high"))
    return matches


def candidate_rows(
    ticker: str,
    sections: list[str],
    inv: InvertedIndex,
    id_to_row: dict[str, int],
) -> list[int]:
    """Row indices for a ``(ticker, sections)`` pair, for S7's per-entity filtered retrieve.

    With ``sections``, returns the rows in ``by_ticker_section`` for each requested section. With
    ``sections`` empty, or when no requested section matched any chunk, falls back to all of
    ``by_ticker[ticker]``. The fail-open is deliberate: never starve an entity because a section
    filter missed (NVDA tables ride under the preceding section, OD-2/OD-5, so a filter can miss what
    is really there). Maps each chunk_id through ``id_to_row``. Returns ``[]`` for an unknown ticker.
    Order is not significant (S7 re-ranks the candidate set), but rows are deduped so a repeated
    section in ``sections`` can't double-count a chunk in S7's RRF.

    ``inv`` and ``id_to_row`` must come from the same ``load_index()`` bundle; the inverted index
    stores the chunk_ids and ``id_to_row`` maps them to rows, so a mismatched pair raises ``KeyError``.

    Args:
        ticker: The resolved issuer ticker.
        sections: Canonical section names to filter to; empty means no section filter.
        inv: The inverted index from :func:`build_inverted_index`.
        id_to_row: ``chunk_id -> row index`` (``bundle.id_to_row``), from the same bundle as ``inv``.

    Returns:
        The deduped row indices to retrieve over, fail-open to all the ticker's rows; ``[]`` if
        unknown.
    """
    if ticker not in inv.tickers:
        return []
    chunk_ids: list[str] = []
    if sections:
        for section in sections:
            chunk_ids.extend(inv.by_ticker_section.get((ticker, section), []))
    if not chunk_ids:  # empty sections, or no requested section matched: fail open
        chunk_ids = inv.by_ticker[ticker]
    # Dedup, preserving first-seen order: a repeated section would otherwise add a chunk twice.
    seen: set[str] = set()
    return [id_to_row[cid] for cid in chunk_ids if not (cid in seen or seen.add(cid))]

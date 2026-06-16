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

The full retrieval pipeline is S7, also in this module (below the S6 resolver): query analysis
(``analyze_query`` -> a full ``QueryPlan``), per-entity dense+BM25 retrieve fused with RRF
(``retrieve_entity``), and equal-budget balanced assembly with hard entity boundaries
(``assemble_context``). S6 hands S7 a resolver (question -> tickers) and a row helper
(``(ticker, sections) -> rows``, fail-open), so S7's code is about retrieval mechanics, not string
matching company names.

S7 makes ZERO generation calls. Its only model touch is ``embed_query`` (an embedding), in the
``assemble_context`` wrapper. Everything else here is pure and offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from fde_rag.config import CONTEXT_BUDGET_TOKENS, Chunk, QueryPlan, QueryResolution, Settings
from fde_rag.index import IndexBundle, embed_query, tokenize_bm25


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


# ==================================================================================================
# S7: query analysis, per-entity retrieve + RRF, equal-budget balanced assembly.
# ==================================================================================================

# --- Sector-group expansion (OD-14) ---------------------------------------------------------------
#
# The brief's third flagship demo question ("the major pharmaceutical companies") names no specific
# issuer, so the per-issuer alias map alone resolves it to [] and abstains, killing a third of the
# demo arc. This curated map (sector phrase -> present tickers) fixes that with the same transparent,
# testable judgment as the alias map and no new retrieval mechanism. Keep it to sectors the corpus
# actually covers with more than one issuer; a phrase not listed falls through to normal resolution
# (and abstains if no company is named), which is the safe failure. The expanded tickers are
# intersected with inv.tickers at runtime (analyze_query), so a curation typo or a zero-chunk issuer
# can't slip an empty block past the coverage guarantee. Ticker order is depth-first (most filings
# first) so the deepest-coverage issuer leads each group's block.
_PHARMA: list[str] = ["JNJ", "PFE", "MRK", "ABBV", "LLY"]   # JNJ/PFE deep; MRK/ABBV/LLY single 10-Ks
_BANKS: list[str] = ["JPM", "BAC"]
_BIG_TECH: list[str] = ["AAPL", "MSFT", "GOOG", "NVDA", "META", "AMZN"]

_GROUP_ALIASES: dict[str, list[str]] = {
    "pharma": _PHARMA,
    "pharmaceutical": _PHARMA,
    "pharmaceutical companies": _PHARMA,
    "drug companies": _PHARMA,
    "banks": _BANKS,
    "major banks": _BANKS,
    "big banks": _BANKS,
    "big tech": _BIG_TECH,
    "tech companies": _BIG_TECH,
    "technology companies": _BIG_TECH,
}

# One compiled whole-token regex per group phrase, normalized the same way as the question. The `\b`
# anchors keep "banks" from firing on "bank" (so "the bank reported a loss" still abstains) and match
# the phrase as whole tokens, exactly like the alias patterns.
_GROUP_PATTERNS: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\b" + re.escape(normalize(phrase)) + r"\b"), tickers)
    for phrase, tickers in _GROUP_ALIASES.items()
]


# --- Intent -> section keyword map (fail-open, deliberately small; H6 extends it) -----------------
#
# Maps intent words in the question to the canonical section names S3/S4 emit. Kept small on purpose:
# the section filter fails open (an empty or no-hit `sections` returns all the ticker's rows in
# candidate_rows), so a miss never starves an entity, and H6 owns the real intent->section routing.
# Each keyword is matched with a leading word boundary but no trailing one (`\brisk` hits "risk" and
# "risks"; `\bregulat` hits "regulatory" and "regulation"). A canonical section is added once if any
# of its keywords hit; output order follows this list (deterministic for the golden tests).
_SECTION_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Risk Factors", ("risk",)),
    ("MD&A", ("revenue", "sales", "growth", "outlook", "guidance", "margin",
              "earnings", "profit", "income", "performance")),
    ("Financial Statements", ("revenue", "sales", "income", "balance sheet",
                              "cash flow", "financial statement")),
    ("Legal Proceedings", ("regulat", "litigat", "lawsuit", "legal", "proceeding")),
    ("Cybersecurity", ("cyber", "breach", "data security")),
    ("Business", ("business segment", "product line", "competit")),
    ("Properties", ("propert", "facilit", "real estate")),
    ("Controls and Procedures", ("internal control", "disclosure control")),
    ("Quantitative and Qualitative Disclosures", ("market risk", "interest rate", "hedge", "derivative")),
]

# Trend / figure / compare cue words for the boolean flags. Matched as substrings of the normalized
# question (the leading-boundary nicety isn't needed here; these are distinctive multi-char cues).
_TEMPORAL_CUES: tuple[str, ...] = (
    "over time", "changed", "change", "trend", "growth", "last two years",
    "year over year", "since", "over the last", "compared to last",
)
_COMPARE_CUES: tuple[str, ...] = ("compare", "versus", "vs", "differ", "difference")
_NUMERIC_CUES: tuple[str, ...] = (
    "revenue", "sales", "how much", "net income", "margin", "eps",
    "dollars", "percent", "$", "%",
)

_YEAR_RE: re.Pattern[str] = re.compile(r"\b(?:19|20)\d{2}\b")


def _section_hits(norm: str) -> list[str]:
    """Map a normalized question to canonical sections via the keyword map (fail-open to []).

    Args:
        norm: The normalized question (from :func:`normalize`).

    Returns:
        The canonical section names whose keywords hit, in :data:`_SECTION_KEYWORDS` order, deduped.
        ``[]`` when nothing matches, which makes candidate_rows fail open to all of a ticker's rows.
    """
    sections: list[str] = []
    for canonical, keywords in _SECTION_KEYWORDS:
        if any(re.search(r"\b" + re.escape(kw), norm) for kw in keywords):
            sections.append(canonical)
    return sections


def _group_hits(norm: str) -> list[tuple[int, list[str]]]:
    """Find curated sector-group phrases in the normalized question, with positions.

    Collects every group-phrase match, then keeps the longest non-overlapping span at each position
    (so "major banks" wins over the "banks" inside it), mirroring the resolver's greedy pass.

    Args:
        norm: The normalized question.

    Returns:
        ``(start_position, tickers)`` per accepted group hit, in question order. Tickers are the
        curated depth-ordered set for that group (not yet filtered through ``inv.tickers``).
    """
    spans: list[tuple[int, int, list[str]]] = []
    for pattern, tickers in _GROUP_PATTERNS:
        for match in pattern.finditer(norm):
            spans.append((match.start(), match.end(), tickers))
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    hits: list[tuple[int, list[str]]] = []
    accepted_end = -1
    for start, end, tickers in spans:
        if start < accepted_end:
            continue
        accepted_end = end
        hits.append((start, tickers))
    return hits


def analyze_query(question: str, inv: InvertedIndex) -> QueryPlan:
    """Parse a question into the full non-LLM QueryPlan (the S7 query analyzer).

    Resolves named issuers via :func:`resolve_entities` (filtered to ``inv.tickers``), expands any
    curated sector-group phrase (``GROUP_ALIASES``) into its present tickers, and unions the two in
    question order, deduped by ticker keeping the first mention. Maps intent keywords to canonical
    sections (fail-open to ``[]``), extracts 4-digit years, and sets the
    is_temporal / is_comparative / is_numeric / focus_entity flags. Every ticker in the returned
    ``entities`` is in ``inv.tickers`` (both named and group-expanded tickers are intersected with the
    present set), so no entity can be starved by an empty candidate set. No model call.

    Args:
        question: The raw question text.
        inv: The inverted index; ``inv.tickers`` is the present-issuer set used for both resolution
            and the group-membership filter.

    Returns:
        The populated :class:`~fde_rag.config.QueryPlan`.
    """
    norm = normalize(question)

    # Build position-tagged hits: each named issuer (one ticker) and each group phrase (its ticker
    # list), then sort by position so a named company that appears before a group phrase leads.
    hits: list[tuple[int, list[str]]] = []
    cursor = 0
    for match in resolve_entities(question, known_tickers=inv.tickers):
        pos = norm.find(match.surface, cursor)
        if pos < 0:  # defensive; resolve_entities matches are first-mention, so the cursor scan holds
            pos = norm.find(match.surface)
        if pos < 0:
            pos = len(norm)
        cursor = pos + len(match.surface)
        hits.append((pos, [match.ticker]))
    hits.extend(_group_hits(norm))
    hits.sort(key=lambda h: h[0])

    entities: list[str] = []
    seen: set[str] = set()
    for _, tickers in hits:
        for ticker in tickers:
            if ticker in seen or ticker not in inv.tickers:
                continue
            seen.add(ticker)
            entities.append(ticker)

    sections = _section_hits(norm)
    years = sorted({int(y) for y in _YEAR_RE.findall(norm)})
    is_temporal = len(years) > 1 or any(cue in norm for cue in _TEMPORAL_CUES)
    is_comparative = len(entities) > 1 or any(cue in norm for cue in _COMPARE_CUES)
    is_numeric = any(cue in norm for cue in _NUMERIC_CUES)
    focus_entity = entities[0] if len(entities) == 1 else None

    return QueryPlan(
        entities=entities,
        sections=sections,
        years=years,
        is_temporal=is_temporal,
        is_comparative=is_comparative,
        is_numeric=is_numeric,
        focus_entity=focus_entity,
        resolution=QueryResolution(resolved=list(entities)),
    )


# --- Per-entity retrieve: reconstruct-based dense + indexed BM25, fused with RRF -------------------


@dataclass(frozen=True)
class ScoredRow:
    """One retrieved chunk row with its fusion score, for assembly.

    ``row`` is the bundle row index (faiss row == ``chunks[row]`` == bm25 doc). ``rrf_score`` is the
    within-entity Reciprocal Rank Fusion score; assembly walks rows in descending ``rrf_score``.
    ``dense_rank`` / ``bm25_rank`` (0-based, within the entity's candidate set) are kept for the
    sources panel and debugging, not load-bearing.

    Attributes:
        row: The bundle row index for this chunk.
        rrf_score: The within-entity RRF fusion score (higher is better).
        dense_rank: 0-based rank by dense cosine within the candidate set.
        bm25_rank: 0-based rank by BM25 within the candidate set.
    """

    row: int
    rrf_score: float
    dense_rank: int
    bm25_rank: int


def _rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over several ranked lists of rows (pure).

    Each ranking is a list of rows best-first. A row's score is the sum over the rankings it appears
    in of ``1 / (k + rank)`` with rank 1-based, so an item near the top of either list scores high
    and an item near the top of both outscores one in only one list. Ties (equal score) break by
    ascending row, so the fused order is deterministic.

    Args:
        rankings: The ranked row lists to fuse (e.g. the dense ranking and the BM25 ranking).
        k: The RRF constant (60, the standard default).

    Returns:
        ``(row, rrf_score)`` pairs sorted by score descending, ties by row ascending.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking):
            scores[row] = scores.get(row, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def retrieve_entity(
    query_vec: np.ndarray,
    bm25_scores: np.ndarray,
    rows: list[int],
    bundle: IndexBundle,
    k: int = 60,
) -> list[ScoredRow]:
    """Score and RRF-fuse one entity's candidate rows (dense + BM25), within entity.

    Dense rank: cosine of ``query_vec`` against ``bundle.faiss_index.reconstruct(row)`` over the
    candidate ``rows``, descending. The flat ``IndexFlatIP`` makes ``reconstruct`` exact, so this is
    real cosine and stays inside the entity's set (the anti-starvation guarantee, OD-13), never a
    global top-k that could drop an entity. BM25 rank: ``bm25_scores[row]`` over the same rows,
    descending. Both rankings break ties by ascending row. The two are fused with RRF (k=60). Pure
    and offline: it takes a precomputed query vector and the precomputed corpus BM25 scores, so no
    embedding happens here.

    Args:
        query_vec: The unit-norm query embedding, shape ``(EMBED_DIM,)``.
        bm25_scores: One BM25 score per corpus row (``bundle.bm25.get_scores(...)``), indexed by row.
        rows: The candidate rows to score (from :func:`candidate_rows`).
        bundle: The loaded index bundle (for ``faiss_index.reconstruct``).
        k: The RRF constant.

    Returns:
        One :class:`ScoredRow` per input row, sorted by ``rrf_score`` descending (ties by row).
    """
    if not rows:
        return []
    dense_scored = [(row, float(np.dot(bundle.faiss_index.reconstruct(row), query_vec))) for row in rows]
    dense_ranked = [row for row, _ in sorted(dense_scored, key=lambda x: (-x[1], x[0]))]
    bm25_ranked = sorted(rows, key=lambda row: (-float(bm25_scores[row]), row))
    dense_rank = {row: i for i, row in enumerate(dense_ranked)}
    bm25_rank = {row: i for i, row in enumerate(bm25_ranked)}
    return [
        ScoredRow(row=row, rrf_score=score, dense_rank=dense_rank[row], bm25_rank=bm25_rank[row])
        for row, score in _rrf_fuse([dense_ranked, bm25_ranked], k=k)
    ]


# --- Equal-budget balanced assembly with hard entity boundaries -----------------------------------


@dataclass(frozen=True)
class EntityBlock:
    """The chunks chosen for one entity, plus what got dropped for the budget.

    ``ticker`` / ``company`` identify the entity. ``rows`` are the :class:`ScoredRow`s that fit the
    entity's share, in assembly (rrf) order. ``dropped`` is the count of ranked chunks skipped because
    they'd overflow the share (reported, not silently lost). ``used_tokens`` is the share actually
    filled (it can exceed the share by exactly the one-chunk floor, see ``_assemble_with_query_vec``).

    Attributes:
        ticker: The entity's ticker.
        company: The entity's display name (from the chosen chunks).
        rows: The chosen ScoredRows, in rrf order.
        dropped: Count of ranked chunks skipped to respect the share.
        used_tokens: Sum of chosen chunks' token_count.
    """

    ticker: str
    company: str
    rows: list[ScoredRow]
    dropped: int
    used_tokens: int


@dataclass(frozen=True)
class AssembledContext:
    """The balanced context handed to S8, kept structured for the numeric guard.

    ``text`` is the rendered prompt string (the SOURCE blocks + entity boundaries). ``blocks`` is the
    per-entity structure. ``chunk_ids`` is the set the guard does set-membership against (every
    ``Citation.chunk_id`` must appear here). ``plan`` is the QueryPlan. ``abstain`` is True when no
    corpus issuer was named (empty entities); ``reason`` carries the why for S8's abstention path.

    Attributes:
        text: The rendered context string (SOURCE blocks + hard entity boundaries), ``""`` on abstain.
        blocks: The per-entity blocks, in ``plan.entities`` order; empty on abstain.
        chunk_ids: Exactly the chunk_ids rendered in ``text`` (the guard's membership set).
        plan: The QueryPlan that drove retrieval and answer framing.
        abstain: True when the question named no corpus issuer (the abstention path).
        reason: Why the system abstained, or ``None`` when ``abstain`` is False.
    """

    text: str
    blocks: list[EntityBlock]
    chunk_ids: frozenset[str]
    plan: QueryPlan
    abstain: bool
    reason: str | None


def _abstain_context(plan: QueryPlan) -> AssembledContext:
    """Build the abstain context for an empty-resolution question (no retrieval, no embedding).

    Args:
        plan: The QueryPlan with empty ``entities``.

    Returns:
        An :class:`AssembledContext` with ``abstain=True``, empty blocks/text, and a reason.
    """
    return AssembledContext(
        text="",
        blocks=[],
        chunk_ids=frozenset(),
        plan=plan,
        abstain=True,
        reason="No company in the corpus was named in the question, so there is nothing to ground "
        "an answer in. Name one of the covered issuers, or ask about a sector the filings cover.",
    )


def _render_block(block: EntityBlock, bundle: IndexBundle) -> str:
    """Render one entity's SOURCE blocks plus its hard boundary line.

    Args:
        block: The entity's chosen chunks.
        bundle: The loaded index bundle (for the chunk bodies/metadata).

    Returns:
        The rendered text for this entity: a SOURCE header + body per chunk, then the boundary.
    """
    lines: list[str] = []
    for scored in block.rows:
        chunk = bundle.chunks[scored.row]
        section = chunk.section_canonical if chunk.section_canonical is not None else "Unlabeled section"
        lines.append(
            f"=== SOURCE [{chunk.chunk_id}] {chunk.company} | "
            f"{chunk.filing_type} {chunk.fiscal_label} | {section} ==="
        )
        lines.append(chunk.body_text)
    lines.append(f"### END {block.company.upper()} - figures above are {block.company} only ###")
    return "\n".join(lines)


def _assemble_with_query_vec(
    question: str,
    plan: QueryPlan,
    bundle: IndexBundle,
    inv: InvertedIndex,
    query_vec: np.ndarray,
    budget_tokens: int = CONTEXT_BUDGET_TOKENS,
) -> AssembledContext:
    """The pure assembly: per-entity retrieve + equal-budget fill + render (no embedding here).

    Splits ``budget_tokens`` into equal per-entity shares (``budget // n``). For each entity it scores
    that entity's candidate rows (:func:`retrieve_entity`) and fills the share top-relevance-first by
    ``chunk.token_count``: the top-ranked chunk is admitted unconditionally (the one-chunk floor, so
    no entity is ever empty even when its best chunk alone overflows the share), then each further
    chunk is admitted only if it fits, else skipped and counted in ``dropped`` (drop-overflow, never
    truncated, leftover never donated to another entity). Renders the SOURCE blocks with a hard
    boundary after each entity and returns the structure the guard needs.

    Factored out of :func:`assemble_context` so the dense embedding is the only online step: tests
    inject a reconstructed query vector and exercise this whole path offline. BM25 is offline, so this
    computes the corpus BM25 scores itself (once) from ``question``.

    Args:
        question: The raw question (for the BM25 query tokens).
        plan: The QueryPlan from :func:`analyze_query`.
        bundle: The loaded index bundle.
        inv: The inverted index (for ``candidate_rows``).
        query_vec: The precomputed unit-norm query embedding.
        budget_tokens: The total token budget, split equally across entities.

    Returns:
        The balanced :class:`AssembledContext` (or the abstain context if ``plan.entities`` is empty).
    """
    if not plan.entities:
        return _abstain_context(plan)

    bm25_scores = np.asarray(bundle.bm25.get_scores(tokenize_bm25(question)))
    share = budget_tokens // len(plan.entities)

    blocks: list[EntityBlock] = []
    for ticker in plan.entities:
        rows = candidate_rows(ticker, plan.sections, inv, bundle.id_to_row)
        scored = retrieve_entity(query_vec, bm25_scores, rows, bundle)
        chosen: list[ScoredRow] = []
        used = 0
        dropped = 0
        for i, scored_row in enumerate(scored):
            tokens = bundle.chunks[scored_row.row].token_count
            if i == 0 or used + tokens <= share:  # i == 0: the one-chunk floor (admit unconditionally)
                chosen.append(scored_row)
                used += tokens
            else:
                dropped += 1
        company = bundle.chunks[chosen[0].row].company if chosen else ticker
        blocks.append(EntityBlock(ticker=ticker, company=company, rows=chosen, dropped=dropped, used_tokens=used))

    text = "\n\n".join(_render_block(block, bundle) for block in blocks)
    chunk_ids = frozenset(bundle.chunks[sr.row].chunk_id for block in blocks for sr in block.rows)
    return AssembledContext(text=text, blocks=blocks, chunk_ids=chunk_ids, plan=plan, abstain=False, reason=None)


def assemble_context(
    question: str,
    plan: QueryPlan,
    bundle: IndexBundle,
    inv: InvertedIndex,
    settings: Settings,
    budget_tokens: int = CONTEXT_BUDGET_TOKENS,
) -> AssembledContext:
    """Build the balanced, per-entity context for the single S8 call.

    When ``plan.entities`` is empty, returns an abstain :class:`AssembledContext` with no retrieval
    and no embedding (abstention is "the corpus doesn't cover this," reserved for the empty-resolution
    case). Otherwise embeds the query once (``embed_query``, the only Ollama touch) and runs the pure
    assembly. An ``embed_query`` failure (Ollama down at query time, after its built-in backoff) is an
    error, not abstention: the ``RuntimeError`` propagates for S9 to render as "retrieval backend
    unavailable," so an outage can't hide behind a confident "not found." Makes no generation call.

    Args:
        question: The raw question text.
        plan: The QueryPlan from :func:`analyze_query`.
        bundle: The loaded index bundle.
        inv: The inverted index.
        settings: Runtime settings (supplies the Ollama host for ``embed_query``).
        budget_tokens: The total token budget, split equally across entities.

    Returns:
        The balanced :class:`AssembledContext`, or the abstain context when no issuer was named.

    Raises:
        RuntimeError: ``embed_query`` fails after its retries (the retrieval backend is down). Not
            swallowed into abstention.
    """
    if not plan.entities:
        return _abstain_context(plan)
    query_vec = embed_query(question, settings)
    return _assemble_with_query_vec(question, plan, bundle, inv, query_vec, budget_tokens)

"""Ingest stages S1-S4: read each filing's header into a typed :class:`FilingMetadata`, strip
the inline-XBRL tag soup out of the body, split the clean body into its named Item sections, and
cut each section into the retrievable :class:`Chunk` objects the index is built from.

The corpus ``manifest.json`` is just a flat list of filenames with no per-filing metadata, so
everything comes from the header block that sits before the first ``====`` separator line. The
header is the source of truth, never the filename.

The one header field that has to be right is ``calendar_year`` (the year of the period of
report). Get it wrong and every temporal question quietly buckets into the wrong year, so the
parser resolves it through an explicit, order-sensitive fallback chain, and the tests check it
against an independent EDGAR oracle.

S2 reads the body (the complement of the header) and removes the iXBRL markup that sits between
the ``====`` separator and the real document. The markup carries no answer content, it bloats
token counts, and a fasb.org URL repeated hundreds of times poisons BM25 term stats. The one way
this goes wrong is invisible and expensive: a "drop non-prose" heuristic keyed on character ratio
would also delete every financial table (a row like ``383,285 | (3) | % | 394,328`` is mostly
digits and pipes), silently gutting every numeric question. So S2 strips by iXBRL signature only,
never by character ratio, and a golden test proves the tables survive.

S3 splits the clean body into its named Item sections (Risk Factors, MD&A, Legal Proceedings,
Financial Statements, ...). The body is one long blob with headings jammed mid-line, so detection
runs ``re.finditer`` over the whole string, not line by line. A hit becomes a section only when a
known title core follows the item token and the hit isn't a table-of-contents row, an inline
cross-reference, or a ``Part X,`` form. That positive, title-keyed test is what survives the AMZN
pipe headings, the JNJ reversed MD&A title, the TSLA/NVDA running-header glue, and PFE's 28 inline
references, all of which broke simpler negative filters. A cleanup pre-pass runs first to strip the
running-header glue that would otherwise hide a heading from ``\\bItem``.

S4 cuts each section into :class:`Chunk` objects. Prose runs are windowed into ~512-token chunks
(o200k_base, the gpt-5.5 tokenizer) with a light segment-aligned overlap, and financial tables are
kept atomic: a pipe table is one run of pipe-delimited lines, so S4 detects that run and keeps it
whole in a single chunk, with the statement title and its scale note ("in millions") prepended from
a char-capped tail of the preceding text. Splitting a table on the 512 window is the failure mode
the numeric guard can't survive: it matches a quoted number against ``chunk.body_text``, so a
shredded income statement loses "394,328" next to "Total net sales". S4 also owns the ``\\xa0``
normalization of stored text, the ``embedding_text`` header prefix, the ``token_count``, and the
content-addressed ``chunk_id``. It parses no table cells (the documented cut): a row keeps its scale
note and stays whole so the model can read it.

Note:
    This module is pure, offline regex and string work: no LLM calls, no network. EDGAR is
    only ever touched by the test-only oracle script, never by the parser itself.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from fde_rag.config import PROJECT_ROOT, Chunk, FilingMetadata, Section

if TYPE_CHECKING:  # tiktoken is loaded lazily at chunk time; keep importing ingest offline and cheap
    import tiktoken

# The one reduced-header outlier that needs a manual call (see docs/private_docs/ASSUMPTIONS.md /
# Case D). It's GE Capital's FY2014 10-K: the header has no Report Period, the URL slug
# (gecc10k2014.htm) has no 8-digit date, and EDGAR's own reportDate is the anomalous filing date
# (2015-02-27). The document is clearly the FY2014 report, so a narrow, accession-scoped carve-out
# emits 2014 and overrides both the filing-date fallback and the bad oracle value. One deliberate
# exception in 246, not a silent fallthrough.
_GE_CARVE_OUT_ACCESSION: str = "0000040545-15-000032"
_GE_CARVE_OUT_YEAR: int = 2014

# A run of '=' on its own line ends the header block.
_SEPARATOR_RE = re.compile(r"^=+$")
# An 18-digit EDGAR accession folder embedded in the URL path (split 10-2-6 into the dashed form).
_ACCESSION_FOLDER_RE = re.compile(r"\b(\d{18})\b")
# Any 8-digit run, candidate YYYYMMDD, in the URL slug.
_EIGHT_DIGIT_RE = re.compile(r"\d{8}")

# S2 iXBRL signature, rule 1: the structured namespace tokens that only appear in inline-XBRL
# markup, never in filing prose or number tables. `us-gaap` (bare, no colon) is deliberate: it
# catches both the fact-tag form `us-gaap:Revenues` (in all 245 iXBRL files) and the URL form
# `.../us-gaap/2023#...` in one token. `xbrli:` / `iso4217:` catch the reduced-header family
# (NVDA et al.). A bare `xbrl` is NOT used: GE's prose mentions "XBRL" in a sentence, so a bare
# token would drop a real line and break its zero-iXBRL passthrough.
_IXBRL_TOKEN_RE = re.compile(r"us-gaap|fasb\.org|xbrli:|iso4217:", re.IGNORECASE)
# S2 iXBRL signature, rule 2: the "CIK runs" guard for a stray markup fragment that somehow lacks
# a namespace token. Real table figures are comma-grouped (`383,285`), so the longest unbroken
# digit run in genuine financial data is 3; concatenated iXBRL artifacts run to 18+
# (`000032019323000106`). 12 is a safe threshold (verified: zero non-signature lines corpus-wide
# carry a 12+ digit run). Rule 1 already does all the real work; this is belt-and-suspenders.
_LONG_DIGIT_RUN_RE = re.compile(r"\d{12,}")


def _parse_iso_date(value: str) -> date:
    """Parse a stripped ISO ``YYYY-MM-DD`` header value into a :class:`date`.

    Args:
        value: The header value (already stripped of surrounding whitespace).

    Returns:
        The parsed date.

    Raises:
        ValueError: If the value is not a valid ISO date.
    """
    return date.fromisoformat(value)


def _normalize_filing_type(raw: str) -> str:
    """Normalize a ``Filing Type:`` value to its bare form.

    Takes the text before the first ``" ("`` so ``"10-K (Annual Report)"`` becomes ``"10-K"``
    and ``"10-Q (Quarterly Report)"`` becomes ``"10-Q"``.

    Args:
        raw: The raw ``Filing Type:`` value.

    Returns:
        The normalized filing type.
    """
    return raw.split(" (", 1)[0].strip()


def _accession_from_url(url: str | None) -> str | None:
    """Extract EDGAR's dashed ``accessionNumber`` from a filing URL.

    The corpus URL embeds an 18-digit accession folder
    (``.../000032019323000106/...``); split it 10-2-6 into EDGAR's dashed form
    (``0000320193-23-000106``). This is the join key to the oracle and the key the GE
    carve-out matches on.

    Args:
        url: The ``URL:`` header value, or ``None``.

    Returns:
        The dashed accession string, or ``None`` if the URL has no 18-digit folder.
    """
    if not url:
        return None
    match = _ACCESSION_FOLDER_RE.search(url)
    if not match:
        return None
    folder = match.group(1)
    return f"{folder[:10]}-{folder[10:12]}-{folder[12:]}"


def _year_from_url_slug(url: str | None) -> int | None:
    """Resolve a calendar year from the period-end date in the URL slug.

    Takes the URL path tail (after the last ``/``) and returns the year of the FIRST 8-digit
    run that parses as a valid ``YYYYMMDD`` with year in 1990-2030. The date need NOT be
    adjacent to ``.htm`` - ``de-20251102x10k.htm`` resolves via ``20251102`` -> 2025.

    Args:
        url: The ``URL:`` header value, or ``None``.

    Returns:
        The slug period-end year, or ``None`` if the slug carries no valid date.
    """
    if not url:
        return None
    slug = url.rsplit("/", 1)[-1]
    for match in _EIGHT_DIGIT_RE.finditer(slug):
        token = match.group(0)
        year = int(token[:4])
        if not 1990 <= year <= 2030:
            continue
        try:
            _parse_iso_date(f"{token[:4]}-{token[4:6]}-{token[6:8]}")
        except ValueError:
            continue
        return year
    return None


def _resolve_calendar_year(
    report_period: date | None,
    url: str | None,
    filing_date: date,
    accession: str | None,
) -> int:
    """Resolve ``calendar_year`` (year of the period of report) via the fallback chain.

    Order is load-bearing: (1) ``Report Period`` year when present, (2) else the first valid
    ``YYYYMMDD`` in the URL slug, (3) else the ``filing_date`` year as a last resort. The GE
    accession-scoped carve-out overrides the result for that one filing.

    Args:
        report_period: Parsed ``Report Period`` date, or ``None`` (reduced header).
        url: The ``URL:`` header value, used for the slug fallback.
        filing_date: The filing date - always present; the last-resort year.
        accession: The dashed accession, used only for the GE carve-out.

    Returns:
        The resolved calendar year.
    """
    if accession == _GE_CARVE_OUT_ACCESSION:
        return _GE_CARVE_OUT_YEAR
    if report_period is not None:
        return report_period.year
    slug_year = _year_from_url_slug(url)
    if slug_year is not None:
        return slug_year
    return filing_date.year


def _fiscal_label(filing_type: str, calendar_year: int, raw_quarter: str | None) -> str:
    """Derive the human display label (e.g. ``"FY2023"``) shown in citations.

    A 10-K is labeled ``f"FY{calendar_year}"``. A 10-Q with a ``raw_quarter`` is labeled
    ``f"FY{calendar_year} {Q...}"`` (the fiscal-quarter suffix of ``raw_quarter``, e.g.
    ``"2023Q3"`` -> ``"Q3"``); without one it falls back to ``f"FY{calendar_year}"``.

    Args:
        filing_type: Normalized filing type (``"10-K"`` / ``"10-Q"``).
        calendar_year: The resolved calendar year.
        raw_quarter: The header ``Quarter:`` value verbatim, or ``None``.

    Returns:
        The derived fiscal label.
    """
    base = f"FY{calendar_year}"
    if filing_type == "10-Q" and raw_quarter:
        quarter_match = re.search(r"Q\d", raw_quarter)
        if quarter_match:
            return f"{base} {quarter_match.group(0)}"
    return base


def _parse_labeled_lines(header_text: str) -> dict[str, str]:
    """Parse a header block into a ``label -> value`` dict, one label per line.

    Each line is split on its FIRST ``":"`` only (values like URLs contain further colons).
    Lines without a colon are ignored. Each label and value is stripped.

    Args:
        header_text: The header block text (before the first ``====`` separator).

    Returns:
        A dict mapping each header label to its stripped value.
    """
    fields: dict[str, str] = {}
    for line in header_text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields


def parse_header(header_text: str, source_path: str) -> FilingMetadata:
    """Parse a filing's header block into :class:`FilingMetadata`.

    Pure: takes the header string (the text BEFORE the first ``====`` separator) and does no
    file I/O. Each labeled line is parsed independently - ``Report Period`` and ``Quarter``
    are not assumed to co-occur (they do in this corpus, but parsing them independently costs
    nothing and stays correct under a future refresh). Applies the ``calendar_year`` fallback
    chain and derives ``fiscal_label``.

    Args:
        header_text: The header block, before the first ``====`` separator line.
        source_path: The corpus file path, recorded for provenance.

    Returns:
        The populated filing-level metadata.

    Raises:
        ValueError: If a required label (``Company``, ``Ticker``, ``Filing Type``,
            ``Filing Date``, ``CIK``) is missing or a date value is malformed.
    """
    fields = _parse_labeled_lines(header_text)

    def require(label: str) -> str:
        """Return a required header value or raise if it is missing.

        Args:
            label: The header label to look up.

        Returns:
            The stripped value for ``label``.

        Raises:
            ValueError: If the label is absent from the header.
        """
        if label not in fields:
            raise ValueError(f"Missing required header field '{label}' in {source_path}")
        return fields[label]

    filing_type = _normalize_filing_type(require("Filing Type"))
    filing_date = _parse_iso_date(require("Filing Date"))

    report_period_raw = fields.get("Report Period")
    report_period = _parse_iso_date(report_period_raw) if report_period_raw else None
    raw_quarter = fields.get("Quarter") or None

    source_url = fields.get("URL") or None
    accession = _accession_from_url(source_url)

    calendar_year = _resolve_calendar_year(report_period, source_url, filing_date, accession)
    fiscal_label = _fiscal_label(filing_type, calendar_year, raw_quarter)

    return FilingMetadata(
        company=require("Company"),
        ticker=require("Ticker"),
        filing_type=filing_type,
        filing_date=filing_date,
        report_period=report_period,
        raw_quarter=raw_quarter,
        calendar_year=calendar_year,
        fiscal_label=fiscal_label,
        cik=require("CIK"),
        source_url=source_url,
        source_path=source_path,
    )


def read_header_text(path: Path) -> str:
    """Read only a filing's header block, up to (not including) the ``====`` separator.

    Reads line by line and stops at the separator so a 377K-token filing (JPM 10-K) is not
    loaded just to grab a 9-line header. Uses explicit UTF-8 (bodies carry ``\\xa0``).

    Args:
        path: Path to a ``*_full.txt`` filing.

    Returns:
        The header block text (everything before the first separator line).
    """
    lines: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if _SEPARATOR_RE.match(line.strip()):
                break
            lines.append(line)
    return "".join(lines)


def read_body_text(path: Path) -> str:
    """Read a filing's body: everything AFTER the first ``====`` separator line.

    The exact complement of :func:`read_header_text`. Reuses the same ``_SEPARATOR_RE`` so the
    header/body partition is lossless and consistent: the separator line itself belongs to
    NEITHER side. Reads the whole body into memory (even JPM's 10-K at ~377K tokens is ~1.5MB of
    text, fine for in-memory string work). Explicit UTF-8 (bodies carry ``\\xa0``).

    Args:
        path: Path to a ``*_full.txt`` filing.

    Returns:
        The body text (everything after the first separator line), or ``""`` if the file has no
        separator (defensive; not expected in this corpus).
    """
    lines: list[str] = []
    seen_separator = False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not seen_separator:
                if _SEPARATOR_RE.match(line.strip()):
                    seen_separator = True
                continue
            lines.append(line)
    return "".join(lines)


def _is_ixbrl_line(line: str) -> bool:
    """Decide whether a single physical line is inline-XBRL markup to drop.

    A line is iXBRL if it carries a structured namespace token (rule 1, :data:`_IXBRL_TOKEN_RE`)
    or a 12+ digit run (rule 2, :data:`_LONG_DIGIT_RUN_RE`). Both are substring searches, so a
    retained line's trailing newline is harmless. Never keys on character/letter ratio: that
    would delete number tables, the disqualifying S2 error.

    Args:
        line: One physical line from a filing body (line ending may be attached).

    Returns:
        ``True`` if the line is iXBRL markup and should be dropped.
    """
    return bool(_IXBRL_TOKEN_RE.search(line) or _LONG_DIGIT_RUN_RE.search(line))


def strip_ixbrl(body_text: str) -> str:
    """Remove inline-XBRL tag-soup lines from a filing body.

    Pure: text in, text out, no file I/O, so golden tests can pass strings directly. Drops each
    line matching an iXBRL signature (see :func:`_is_ixbrl_line`) and keeps everything else
    verbatim, including number tables.

    Splits with ``splitlines(keepends=True)`` and rejoins with ``"".join(...)`` so a no-match
    input comes back byte-identical, line endings and all. The plain ``splitlines()`` +
    ``"\\n".join(...)`` would normalize ``\\r\\n`` and drop a trailing newline, which would fail
    the GE passthrough (``strip_ixbrl(raw) == raw``) even though no line was dropped.

    Args:
        body_text: A filing body (typically from :func:`read_body_text`).

    Returns:
        The body with every iXBRL line removed; byte-identical to the input when nothing matches.
    """
    return "".join(line for line in body_text.splitlines(keepends=True) if not _is_ixbrl_line(line))


def load_clean_body(path: Path) -> tuple[FilingMetadata, str]:
    """Read a filing's header metadata and its iXBRL-stripped body in one call.

    A thin orchestrator over the S1/S2 seam (``parse_header(read_header_text)`` plus
    ``strip_ixbrl(read_body_text)``) so S3 can ask for one filing's metadata and clean body
    together. The two underlying functions stay the required seam; this is convenience.

    Args:
        path: Path to a ``*_full.txt`` filing.

    Returns:
        A ``(metadata, clean_body)`` pair for the filing.
    """
    metadata = parse_header(read_header_text(path), _relative_source_path(path))
    clean_body = strip_ixbrl(read_body_text(path))
    return metadata, clean_body


def _relative_source_path(path: Path) -> str:
    """Return a repo-relative POSIX path for portable, machine-independent provenance.

    Stored instead of an absolute path so the metadata is identical on any machine and any
    checkout (e.g. ``edgar_corpus/AAPL_10K_..._full.txt``). Falls back to the bare filename if
    the file lives outside the project root. Uses POSIX separators so paths are stable across
    operating systems.

    Args:
        path: The corpus file path (absolute or relative).

    Returns:
        The project-root-relative POSIX path, or the bare filename if outside the project root.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------------------------
# S3: split the clean body into its named Item sections.
#
# Detection is positive and title-keyed (see the module docstring). Every regex is compiled once
# here so the per-match hot loop stays cheap. The design and the corpus evidence behind each
# pattern are in docs/private_docs/claude_phase_S3.md.
# ---------------------------------------------------------------------------------------------

# Cleanup pre-pass, sub 1 - the running-header/footer line `Apple Inc. | 2022 Form 10-K | 4`. The
# company name is 1-4 capitalized word tokens (only a trailing `.?` per token, never a bare period
# inside one), so the pattern is word-structured and can't backtrack into prose: it can't glue
# `Statements.Apple` into one token. Worst single match across all 246 files is a 34-char footer.
_PIPE_FOOTER_RE = re.compile(
    r"(?:[A-Z][A-Za-z&'’-]*\.?[ \t\xa0]+){1,4}?"
    r"\|[ \t\xa0]*\d{4}[ \t\xa0]+Form[ \t\xa0]+10-[KQ][ \t\xa0]*\|[ \t\xa0]*\d+"
)
# Cleanup pre-pass, sub 2 - the `35Table of Contents` running header glued before a heading.
_TOC_HEADER_RE = re.compile(r"(?i)\d*[ \t\xa0]*Table of Contents")
# Cleanup pre-pass, sub 3 - de-glue a word char or closing bracket jammed onto an `Item N` token,
# which kills the `\bItem` word boundary and hides the heading. Covers the bare-page-number glue
# (`[RESERVED]30ITEM 7`) and the 10-Q Part-divider glue (`FINANCIAL INFORMATIONItem 1.`). The sub
# only inserts a space; it never invents an `Item N` token, so it can't manufacture a heading.
_ITEM_DEGLUE_RE = re.compile(r"(?i)([A-Za-z0-9\]\)])(Item\s+\d)")

# The item token every heading and reference opens with. finditer over the whole cleaned body.
_ITEM_TOKEN_RE = re.compile(r"(?i)\bitem\s+\d+[A-C]?")

# Step 1 - a referring cue right before the item token means an inline cross-reference, not a
# heading. Each alternative is a whole word (leading `\b`); without it, the tail of an ordinary
# word matches (`informati-on` -> `on`) and every Part I/II `Item 1` heading gets wrongly dropped.
# The trailing class soaks up the gap between the cue and the item token: whitespace, a quote
# (`Refer to "Item 1A. ...`), AND separator punctuation. The punctuation matters: JNJ enumerates
# incorporated sections as `...operating results under: Item 7. Management's discussion...`, and
# the colon after the cue `under` must not block the match, or the reference is mistaken for the
# real MD&A heading. Anchored at `$` for prefix slicing.
_REFERRING_CUE_RE = re.compile(
    r"(?i)\b(?:see|refer(?:s|red|ring)?\s+to|under|within|in|of|to|the|and|our|on|per|"
    r"below|above|elsewhere|note|this|both)[\s:;,\"'“”‘’]*$"
)
# Step 2 - the `Part II, Item 1A` inline form. Overlaps the cue check; pinned explicitly.
_PART_PREFIX_RE = re.compile(r"(?i)\bpart\s+[ivxlc]+\s*,?\s*$")

# Step 3 - a table-of-contents row: the item token, then (within the line) a page number, then a
# newline and the NEXT `Item N` / `Part` row. TOC rows are sequential, so "page number then the
# next contents row" is the reliable tell. A simpler "any pipe-then-digit on the line" check
# false-rejected real headings whose section opens with a table (a `| 1,234` figure looks like a
# page number). Matched at the item token with `.match(body, start)`.
_TOC_ROW_RE = re.compile(
    r"(?i)item\s+\d+[a-c]?[^\n]{0,170}?\|?[ \t\xa0]*(?:pages?[ \t\xa0]*)?"
    r"\d[\d ,.–-]*\n[ \t\xa0]*(?:item\s+\d|part\s+[ivxlc])"
)

# Step 4 - the optional separator between the item token and the title (`Item 1A.\xa0\xa0Risk`,
# `Item 1A. | Risk`, `ITEM 1A. RISK`). A `\n` is allowed so the AMZN `| Risk Factors` form parses;
# a wrapped TOC row that this lets through is caught by the step-5 page-number reject.
_SEP_SKIP_RE = re.compile(r"[.:—–-]?[ \t\xa0]*\|?[ \t\xa0\n]*")

# Step 5 - a reject (not a require-capital) boundary right after the title core. Drop the hit if
# the next thing is a quote, an em/en dash subsection, a page number, or `section(s)`. A REJECT
# check lets a lowercase title tail through (JNJ's `...and analysis of results`) while killing
# `Risk Factors—Pricing`, `Risk Factors" of`, `Risk Factors section,`, and `Risk Factors | 60`.
_REJECT_BOUNDARY_RE = re.compile(
    r"(?i)[.:]?[ \t\xa0]*(?:[\"“”‘’]|[—–]|\|?[ \t\xa0]*\d|sections?\b)"
)

# Step 5b - a quoted section-name cross-reference whose closing quote sits AFTER the full title
# tail, past where _REJECT_BOUNDARY_RE (anchored at the distinctive-core end) can see it. KO and
# DE write `...Analysis of Financial Condition and Results of Operations" of this report`: the core
# matches, the tail runs on, then a closing quote plus an incorporation phrase. A real heading's
# title never carries a closing quote before its content, so this only fires on references. Kept
# narrow (the phrase must be an incorporation tell, not any preposition) so it can't reject a real
# pointer section like NVDA's `Financial Statements ... is set forth in our Consolidated...`.
_QUOTED_REF_TAIL_RE = re.compile(
    r"(?i)[^\n\"“”]{0,90}?[\"”’][ \t\xa0]*"
    r"(?:(?:of|in)\s+this\s+(?:report|document|annual\s+report)"
    r"|of\s+part|incorporated|included\s+in|by\s+reference)"
)

# Step 5c - a contents row whose page number closes the title's OWN line, past the core-anchored
# step-5 window. MRK writes `Item 8. | Financial Statements and Supplementary Data | 75\n| (a) |
# Financial Statements | 75`: the `| 75` page number sits after the full title (so step 5 misses
# it), and step 3 misses it too because the next contents row starts with `|`, not `Item`/`Part`.
# A page number closing the title's own line (`| 75\n`) is the reliable TOC tell. Bounded to before
# the first newline, so it can't catch a real heading whose financial table opens on the NEXT line.
# The optional `[A-Za-z]-` prefix covers issuers that letter-prefix their pages (BRK's `| K-64`).
_PAGE_TAIL_RE = re.compile(r"[^\n]{0,80}?\|[ \t\xa0]*(?:[A-Za-z]-)?\d{1,4}[ \t\xa0]*\n")

# The canonical title map: (regex anchored at the title start, canonical name). Each matches the
# DISTINCTIVE CORE of the title, not the full title, so issuer tail variants and the JNJ reversal
# (`...of results of operations and financial condition`) still match. A curated judgment list,
# like the S6 alias map. Ordered specific-before-generic so the first match wins correctly.
_TITLE_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)risk\s+factors"), "Risk Factors"),
    (re.compile(r"(?i)management['’]?s?\s+discussion\s+and\s+analysis"), "MD&A"),
    (re.compile(r"(?i)legal\s+proceedings"), "Legal Proceedings"),
    (
        re.compile(r"(?i)quantitative\s+and\s+qualitative\s+disclosures"),
        "Quantitative and Qualitative Disclosures",
    ),
    (re.compile(r"(?i)unresolved\s+staff\s+comments"), "Unresolved Staff Comments"),
    (re.compile(r"(?i)mine\s+safety\s+disclosures"), "Mine Safety Disclosures"),
    (
        re.compile(r"(?i)unregistered\s+sales\s+of\s+equity\s+securities"),
        "Unregistered Sales",
    ),
    (re.compile(r"(?i)defaults\s+upon\s+senior\s+securities"), "Defaults"),
    (re.compile(r"(?i)selected\s+financial\s+data"), "Selected Financial Data"),
    (re.compile(r"(?i)financial\s+statements"), "Financial Statements"),
    (re.compile(r"(?i)controls\s+and\s+procedures"), "Controls and Procedures"),
    (
        re.compile(r"(?i)market\s+for\s+(?:the\s+)?registrant['’]?s?"),
        "Market for Registrant Common Equity",
    ),
    (re.compile(r"(?i)cybersecurity"), "Cybersecurity"),
    (re.compile(r"(?i)properties"), "Properties"),
    (re.compile(r"(?i)\[?reserved"), "Reserved"),
    (re.compile(r"(?i)other\s+information"), "Other Information"),
    (re.compile(r"(?i)business"), "Business"),
    (re.compile(r"(?i)exhibits"), "Exhibits"),
]

# How many chars before the item token to slice for the step-1/step-2 "preceded by" checks. The
# longest cue ("referring to" + a space and a quote) fits well inside this; a generous window keeps
# the `\b` anchor away from the slice edge so it can't false-match a truncated word.
_PREFIX_WINDOW: int = 40


def _clean_for_split(body: str) -> str:
    """Strip running-header glue from a clean body before any heading detection.

    Three subs in order: the ``Company | YYYY Form 10-K | Page`` pipe footer, the
    ``Table of Contents`` running header, and a de-glue that re-spaces any word char or closing
    bracket jammed onto an ``Item N`` token. All three are needed - the footer-only version left
    15 of 29 demo MD&A headings hidden because a page number or header word glued to ``Item`` and
    killed the ``\\bItem`` boundary.

    Args:
        body: The S2 output, ``strip_ixbrl(read_body_text(path))``.

    Returns:
        The body with footer/header glue removed and glued ``Item N`` tokens re-spaced. Prose is
        preserved (the pipe-footer pattern is word-structured and can't backtrack into a sentence).
    """
    body = _PIPE_FOOTER_RE.sub("", body)
    body = _TOC_HEADER_RE.sub(" ", body)
    body = _ITEM_DEGLUE_RE.sub(r"\1 \2", body)
    return body


def _match_title(body: str, pos: int) -> tuple[str, int] | None:
    """Match a known canonical title at ``pos`` in the cleaned body.

    Walks the title map in order and returns the first hit. Used for step 4 of the classifier:
    a hit is a heading only if a known title core follows the item token.

    Args:
        body: The cleaned body.
        pos: Offset where the title is expected to start (after the item token and separator).

    Returns:
        A ``(canonical_name, title_end_offset)`` pair for the first title that matches at ``pos``,
        or ``None`` if no known title starts there.
    """
    for pattern, name in _TITLE_MAP:
        match = pattern.match(body, pos)
        if match:
            return name, match.end()
    return None


def _iter_body_headings(body: str) -> Iterator[tuple[int, str, str]]:
    """Yield each body-heading hit in the cleaned body as ``(char_start, name, raw)``.

    Runs :data:`_ITEM_TOKEN_RE` over the whole body and keeps a hit only when ALL of the positive
    classifier steps hold: no referring cue precedes it (step 1), no ``Part X,`` precedes it (step
    2), it isn't a sequential TOC row (step 3), a known title core follows the item token (step 4),
    no reference/TOC continuation follows the title core (step 5), and the title tail isn't a quoted
    section-name cross-reference (step 5b). Duplicate canonical names are collapsed to their first
    occurrence (step 6), so the first survivor per name is the real heading.

    Args:
        body: The cleaned body (after :func:`_clean_for_split`).

    Yields:
        One ``(char_start, section_canonical, section_raw)`` tuple per surviving heading, in
        document order, at most one per canonical name.
    """
    seen: set[str] = set()
    for match in _ITEM_TOKEN_RE.finditer(body):
        start, token_end = match.start(), match.end()

        prefix = body[max(0, start - _PREFIX_WINDOW) : start]
        if _REFERRING_CUE_RE.search(prefix):  # step 1: inline cross-reference
            continue
        if _PART_PREFIX_RE.search(prefix):  # step 2: `Part II, Item 1A` form
            continue
        if _TOC_ROW_RE.match(body, start):  # step 3: sequential table-of-contents row
            continue

        title_start = _SEP_SKIP_RE.match(body, token_end).end()  # step 4: skip the separator
        title = _match_title(body, title_start)
        if title is None:  # not a section we extract
            continue
        name, title_end = title

        if _REJECT_BOUNDARY_RE.match(body, title_end):  # step 5: reference/TOC continuation
            continue
        if _QUOTED_REF_TAIL_RE.match(body, title_end):  # step 5b: quoted section-name reference
            continue
        if _PAGE_TAIL_RE.match(body, title_end):  # step 5c: page number closes the title's own line
            continue
        if name in seen:  # step 6: collapse duplicates to the first occurrence
            continue

        seen.add(name)
        yield start, name, body[start:title_end]


def split_sections(clean_body: str, metadata: FilingMetadata) -> list[Section]:
    """Extract a filing's named Item sections from its iXBRL-stripped body.

    Runs the cleanup pre-pass, then ``re.finditer`` over the full body, keeps the hits that pass
    the positive body-heading test, collapses duplicate section names to the first occurrence, and
    cuts one :class:`Section` per surviving heading (heading start to the next heading start,
    sorted by position). Each section's ``text`` includes its heading line and is otherwise
    verbatim from the cleaned body (no ``\\xa0`` rewrite; S4 normalizes for embedding).

    Args:
        clean_body: The S2 output, ``strip_ixbrl(read_body_text(path))``.
        metadata: The filing's S1 metadata (caller handle; not load-bearing for detection).

    Returns:
        The filing's named sections in document order. Empty list when no known heading is found
        (real for MS / JPM, which incorporate risk factors by reference).
    """
    body = _clean_for_split(clean_body)
    headings = list(_iter_body_headings(body))

    sections: list[Section] = []
    for index, (start, name, raw) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(body)
        sections.append(
            Section(
                section_canonical=name,
                section_raw=raw,
                part=None,
                text=body[start:end],
                char_start=start,
            )
        )
    return sections


def load_sections(path: Path) -> tuple[FilingMetadata, list[Section]]:
    """Read a filing's metadata and its split sections in one call (mirrors load_clean_body).

    Args:
        path: Path to a ``*_full.txt`` filing.

    Returns:
        A ``(metadata, sections)`` pair for the filing.
    """
    metadata, clean_body = load_clean_body(path)
    return metadata, split_sections(clean_body, metadata)


def iter_corpus(corpus_dir: str | Path) -> Iterator[FilingMetadata]:
    """Yield one :class:`FilingMetadata` per ``*_full.txt`` filing in a directory.

    Reads only each file's header slice (see :func:`read_header_text`) and parses it. Files
    are processed in sorted order for deterministic test output.

    Args:
        corpus_dir: Directory holding the ``*_full.txt`` filings.

    Yields:
        The parsed metadata for each filing, in sorted filename order.
    """
    directory = Path(corpus_dir)
    for path in sorted(directory.glob("*_full.txt")):
        header_text = read_header_text(path)
        yield parse_header(header_text, _relative_source_path(path))


# ---------------------------------------------------------------------------------------------
# S4: cut each named section into retrievable Chunks (prose windows + atomic tables).
#
# The load-bearing call is keeping a pipe table whole with its scale note. A table block is a run
# of `\n`-separated, pipe-delimited lines; split it on the 512 window and the numeric guard can no
# longer find "394,328" next to "Total net sales", and a comparison answer loses the prior-year
# columns. So a table block is one atomic chunk. The corpus evidence behind every constant here is
# in docs/private_docs/claude_phase_S4.md.
# ---------------------------------------------------------------------------------------------

# Chunk-size targets, in o200k_base tokens (the gpt-5.5 tokenizer; see _get_encoder). A prose chunk
# packs segments up to TARGET_TOKENS and carries at most OVERLAP_TOKENS of the previous chunk's
# trailing text, so it never exceeds TARGET_TOKENS + OVERLAP_TOKENS. Tables are exempt: kept whole.
TARGET_TOKENS: int = 512
OVERLAP_TOKENS: int = 64
# A table chunk reaches back for the statement title + scale note that sit glued right above the
# first pipe row. The whole preceding "line" can be a 1500-6000 char audit blob (AMZN KAM, TSLA's
# full audit report), but the title + "(In millions)" always sit at its TAIL, so prepend only the
# last 300 chars. Verified: 300 chars carries "in millions" on AAPL, AMZN, and TSLA.
HEADER_CONTEXT_CHARS: int = 300

# Sentence-boundary split for the prose packer. Glued prose like `notes.Apple Inc.CONSOLIDATED`
# (a period with no following space) does NOT split here, so a run-on segment can exceed the target;
# _window_prose hard-splits those on a token window so no prose chunk blows past the bound.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# Slug for the chunk_id: lowercase, every non-alphanumeric run becomes a single "-", ends trimmed.
# "Risk Factors" -> "risk-factors", "MD&A" -> "md-a", "Financial Statements" -> "financial-statements".
_SLUG_NONALNUM_RE = re.compile(r"[^a-z0-9]+")

# One lazily-loaded, module-level encoder. o200k_base (gpt-5.5) over cl100k (the embedding
# tokenizer) because the binding constraint is the single-call context budget in S7, which is
# gpt-5.5; the 8191-token embedding input limit is never close at a ~512 target. tiktoken fetches
# the vocab once on first use and caches it on disk, so this is offline after the first encode.
_ENCODER: "tiktoken.Encoding | None" = None


def _get_encoder() -> "tiktoken.Encoding":
    """Return the cached o200k_base encoder, loading it on first use.

    Imports ``tiktoken`` lazily so importing this module stays offline and import-cheap; the vocab
    is fetched once (network) and cached on disk, then reused for the life of the process.

    Returns:
        The shared ``o200k_base`` encoding.
    """
    global _ENCODER
    if _ENCODER is None:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("o200k_base")
    return _ENCODER


def count_tokens(text: str) -> int:
    """Count o200k_base tokens in a string (the size unit for the ~512 target and S7's budget).

    Args:
        text: The text to measure.

    Returns:
        The token count under the gpt-5.5 tokenizer.
    """
    return len(_get_encoder().encode(text))


def _normalize_ws(text: str) -> str:
    """Replace non-breaking spaces with plain spaces so embedding and BM25 see ordinary whitespace.

    S3 leaves ``\\xa0`` in the section text on purpose (e.g. AAPL's jammed ``Item 1A.\\xa0\\xa0Risk
    Factors``). A single replace is enough; ``\\n`` is kept because the prose-vs-table structure and
    the table rows depend on it.

    Args:
        text: The section text from S3 (not yet ``\\xa0``-normalized).

    Returns:
        The text with every ``\\xa0`` turned into a plain space.
    """
    return text.replace("\xa0", " ")


def _section_slug(name: str) -> str:
    """Slugify a canonical section name for the chunk_id (lowercase, hyphen-joined, trimmed).

    Args:
        name: The canonical section name (e.g. ``"Risk Factors"``, ``"MD&A"``).

    Returns:
        The slug (e.g. ``"risk-factors"``, ``"md-a"``).
    """
    return _SLUG_NONALNUM_RE.sub("-", name.lower()).strip("-")


def _chunk_id(metadata: FilingMetadata, section_canonical: str, seq: int, body_text: str) -> str:
    """Build the content-addressed chunk_id.

    Format ``{ticker}_{ft}_{filing_date}_{slug}_{seq:03d}_{sha1(body_text)[:8]}`` where ``ft`` is
    the filing type with its hyphen removed (``"10-K"`` -> ``"10K"``). ``filing_date`` is included,
    not just the year: KO has two 2022Q3 10-Qs (filed 2022-07-27 and 2022-10-26) and a year-only id
    would collide (invariant #5). The ``sha1(body_text)[:8]`` suffix makes the id genuinely
    content-addressed: stable across a rebuild when the body is unchanged, and changed when the
    chunker changes the body (the "rebuild the index if you change the chunker" story).

    Args:
        metadata: The filing's S1 metadata (supplies ticker, filing type, filing date).
        section_canonical: The canonical section name, slugified into the id.
        seq: The 0-based chunk index within the section.
        body_text: The chunk body, hashed for the content-addressed suffix.

    Returns:
        The chunk_id string.
    """
    ft = metadata.filing_type.replace("-", "")
    slug = _section_slug(section_canonical)
    digest = hashlib.sha1(body_text.encode("utf-8")).hexdigest()[:8]
    return f"{metadata.ticker}_{ft}_{metadata.filing_date}_{slug}_{seq:03d}_{digest}"


def _find_table_blocks(lines: list[str]) -> list[tuple[int, int]]:
    """Find pipe-table blocks as ``(start, end)`` line-index spans (``end`` exclusive).

    A line is table-ish if it contains at least one ``|``. A table block is a run of consecutive
    table-ish lines that is at least 2 lines long AND has at least one line with 2 or more ``|`` (so
    a lone prose line with a stray pipe doesn't start a table). This catches the AAPL income
    statement (every row is pipe-delimited) and ignores ordinary prose. It is tuned to these clean
    pipe statements, not a general table detector (OD-6): verified corpus-wide that a real table
    always arrives as a multi-line pipe run (0 of 218 Financial Statements sections glue >=20 pipes
    onto a single line), so a single-line pointer section correctly yields no table block.

    Known limit (OD-6, accepted): a statement broken by a non-pipe subheader line (the balance
    sheet's ``LIABILITIES AND SHAREHOLDERS' EQUITY:``) splits into two blocks here, and the second
    loses its scale note downstream. The income statement is contiguous and unaffected; the fix
    options (T1-T6) are in OPEN_DECISIONS.md.

    Args:
        lines: The section text split on ``\\n``.

    Returns:
        The table-block spans in document order; empty when the section has no pipe table.
    """
    spans: list[tuple[int, int]] = []
    n = len(lines)
    i = 0
    while i < n:
        if "|" not in lines[i]:
            i += 1
            continue
        j = i
        while j < n and "|" in lines[j]:
            j += 1
        run = lines[i:j]
        if len(run) >= 2 and any(line.count("|") >= 2 for line in run):
            spans.append((i, j))
        i = j
    return spans


def _hard_split_on_tokens(text: str) -> list[str]:
    """Split a single over-long segment into pieces of at most TARGET_TOKENS tokens.

    The safety net for a run-on the sentence splitter can't break (glued prose with no space after
    a period, or a table blob). Splits on the token sequence so no piece blows past the target;
    decoding a token slice can't cut mid-token, only at a token boundary.

    Args:
        text: A segment whose token count exceeds TARGET_TOKENS.

    Returns:
        The segment in order as pieces, each at most TARGET_TOKENS tokens.
    """
    encoder = _get_encoder()
    tokens = encoder.encode(text)
    return [encoder.decode(tokens[i : i + TARGET_TOKENS]) for i in range(0, len(tokens), TARGET_TOKENS)]


def _window_prose(text: str) -> list[str]:
    """Window prose into ~512-token chunks with a light segment-aligned overlap.

    Splits on sentence boundaries, hard-splits any single run-on segment past TARGET_TOKENS, then
    greedily packs segments until adding the next would exceed TARGET_TOKENS. Each new chunk is
    seeded with the trailing segments of the just-emitted chunk whose combined tokens are at most
    OVERLAP_TOKENS, so a fact split across a boundary is retrievable from either side and the
    overlap never cuts mid-word. A chunk therefore stays at most ``TARGET_TOKENS + OVERLAP_TOKENS``.

    Args:
        text: A prose run (the text between/around table blocks), ``\\xa0``-normalized.

    Returns:
        The prose chunks in order; empty when the run is whitespace-only.
    """
    segments: list[str] = []
    for raw_segment in _SENTENCE_SPLIT_RE.split(text):
        segment = raw_segment.strip()
        if not segment:
            continue
        if count_tokens(segment) > TARGET_TOKENS:
            segments.extend(_hard_split_on_tokens(segment))
        else:
            segments.append(segment)

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for segment in segments:
        segment_tokens = count_tokens(segment)
        if current and current_tokens + segment_tokens > TARGET_TOKENS:
            chunks.append(" ".join(current))
            current, current_tokens = _overlap_seed(current)
        current.append(segment)
        current_tokens += segment_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def _overlap_seed(segments: list[str]) -> tuple[list[str], int]:
    """Pick the trailing segments to carry into the next chunk as overlap.

    Walks the just-emitted chunk's segments from the end, keeping as many as fit within
    OVERLAP_TOKENS. Returns an empty seed when even the last segment alone exceeds the budget (a
    single long segment simply gets no overlap rather than a mid-word slice).

    Args:
        segments: The segments of the chunk just emitted.

    Returns:
        A ``(seed_segments, seed_token_count)`` pair to start the next chunk with.
    """
    seed: list[str] = []
    seed_tokens = 0
    for segment in reversed(segments):
        segment_tokens = count_tokens(segment)
        if seed_tokens + segment_tokens > OVERLAP_TOKENS:
            break
        seed.insert(0, segment)
        seed_tokens += segment_tokens
    return seed, seed_tokens


def _make_chunk(
    body_text: str, is_table: bool, seq: int, section: Section, metadata: FilingMetadata
) -> Chunk:
    """Build one :class:`Chunk`, stamping the section's and filing's metadata onto it.

    Sets ``embedding_text`` to the bracketed ``[company (ticker) | type label | section]`` header
    plus the body, keeps ``body_text`` header-free (BM25 and the numeric guard read it), and
    computes ``token_count`` and the content-addressed ``chunk_id``. ``part`` is copied from the
    section (always ``None`` this phase, H4) and ``is_empty_pointer`` stays ``False`` (H3).

    Args:
        body_text: The chunk body, already ``\\xa0``-normalized and header-free.
        is_table: ``True`` for an atomic table-block chunk, else ``False``.
        seq: The 0-based chunk index within the section.
        section: The source section (supplies the canonical and raw section names, and ``part``).
        metadata: The filing's S1 metadata, copied onto the chunk.

    Returns:
        The populated chunk.
    """
    header = (
        f"[{metadata.company} ({metadata.ticker}) | "
        f"{metadata.filing_type} {metadata.fiscal_label} | {section.section_canonical}]"
    )
    return Chunk(
        chunk_id=_chunk_id(metadata, section.section_canonical, seq, body_text),
        embedding_text=f"{header}\n{body_text}",
        body_text=body_text,
        ticker=metadata.ticker,
        company=metadata.company,
        filing_date=metadata.filing_date,
        filing_type=metadata.filing_type,
        calendar_year=metadata.calendar_year,
        fiscal_label=metadata.fiscal_label,
        report_period=metadata.report_period,
        raw_quarter=metadata.raw_quarter,
        part=section.part,
        section_canonical=section.section_canonical,
        section_raw=section.section_raw,
        is_table=is_table,
        is_empty_pointer=False,
        token_count=count_tokens(body_text),
    )


def chunk_section(section: Section, metadata: FilingMetadata) -> list[Chunk]:
    """Cut one named section into retrievable Chunks (prose windows + atomic tables).

    Normalizes non-breaking spaces, isolates pipe-table blocks and keeps each whole with its
    scale note and period header prepended, windows the remaining prose into ~512-token chunks
    with light overlap, and stamps the section's and filing's metadata onto every Chunk.

    Args:
        section: One named Section from S3 (heading-inclusive text, not \\xa0-normalized).
        metadata: The filing's S1 metadata, copied onto each Chunk.

    Returns:
        The section's chunks in document order. Empty when the section has no usable text.
    """
    text = _normalize_ws(section.text)
    if not text.strip():
        return []

    lines = text.split("\n")
    table_spans = _find_table_blocks(lines)

    # Walk the section as alternating prose runs and table blocks, in document order.
    segments: list[tuple[bool, int, int]] = []  # (is_table, start_line, end_line)
    pos = 0
    for start, end in table_spans:
        if start > pos:
            segments.append((False, pos, start))
        segments.append((True, start, end))
        pos = end
    if pos < len(lines):
        segments.append((False, pos, len(lines)))

    chunks: list[Chunk] = []
    seq = 0
    for index, (is_table, start, end) in enumerate(segments):
        block_text = "\n".join(lines[start:end])
        if is_table:
            # Prepend the tail of the immediately preceding prose run so the table keeps the
            # statement title and its scale note ("in millions") that sit glued just above it.
            tail = ""
            if index > 0 and not segments[index - 1][0]:
                prev_start, prev_end = segments[index - 1][1], segments[index - 1][2]
                tail = "\n".join(lines[prev_start:prev_end])[-HEADER_CONTEXT_CHARS:]
            body_text = f"{tail}\n{block_text}" if tail.strip() else block_text
            if not body_text.strip():
                continue
            chunks.append(_make_chunk(body_text, True, seq, section, metadata))
            seq += 1
        else:
            for window in _window_prose(block_text):
                if not window.strip():
                    continue
                chunks.append(_make_chunk(window, False, seq, section, metadata))
                seq += 1
    return chunks


def chunk_filing(path: Path) -> list[Chunk]:
    """Load a filing and chunk all of its named sections (the per-filing S4 entry).

    Args:
        path: Path to a corpus ``*_full.txt`` filing.

    Returns:
        Every chunk of the filing in document order. Empty for a zero-section filing
        (MS incorporates risk factors by reference, OD-3).
    """
    metadata, sections = load_sections(path)
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(chunk_section(section, metadata))
    return chunks

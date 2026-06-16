"""Ingest stages S1-S3: read each filing's header into a typed :class:`FilingMetadata`, strip
the inline-XBRL tag soup out of the body, and split the clean body into its named Item sections.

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

Note:
    This module is pure, offline regex and string work: no LLM calls, no network. EDGAR is
    only ever touched by the test-only oracle script, never by the parser itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from fde_rag.config import PROJECT_ROOT, FilingMetadata, Section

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

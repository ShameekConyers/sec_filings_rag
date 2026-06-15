"""Ingest stages S1-S2: read each filing's header into a typed :class:`FilingMetadata`, and
strip the inline-XBRL tag soup out of the body.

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

Note:
    This module is pure, offline regex and string work: no LLM calls, no network. EDGAR is
    only ever touched by the test-only oracle script, never by the parser itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from fde_rag.config import PROJECT_ROOT, FilingMetadata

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

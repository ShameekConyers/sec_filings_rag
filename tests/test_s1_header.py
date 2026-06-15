"""S1 golden tests (Cases A-F): pin the header parser against the real bytes and the EDGAR oracle.

Cases A/B/D/F hand a single filing's header slice to the pure ``parse_header``. Case C runs
``iter_corpus`` over the whole corpus, the regression guard for the fallback chain. Case E is
the independent EDGAR oracle: ``calendar_year`` has to match the year of EDGAR's ``reportDate``
for all 246 files, minus the one declared exception (GE).

Note:
    The expected values come from the real filing bytes and live EDGAR responses (see
    ``docs/private_docs/claude_phase_S1.md``). Cases A and B happen to land on the right year
    even with a shortcut parser, which is exactly why Cases C/D/E/F and the explicit
    ``raw_quarter`` / ``fiscal_label`` / ``report_period`` assertions exist: they tell a correct
    parser apart from a lucky one.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from fde_rag.config import CORPUS_DIR, FilingMetadata
from fde_rag.ingest import _accession_from_url, iter_corpus, parse_header, read_header_text

# The single declared Case-E exception: GE Capital's FY2014 10-K, whose accession-scoped
# carve-out emits 2014, deliberately overriding EDGAR's anomalous reportDate (2015-02-27).
GE_ACCESSION: str = "0000040545-15-000032"
ORACLE_PATH: Path = Path(__file__).resolve().parent / "edgar_periods.json"


def _meta(filename: str) -> FilingMetadata:
    """Parse one corpus filing's header slice into :class:`FilingMetadata`.

    Args:
        filename: The ``*_full.txt`` filename within the corpus directory.

    Returns:
        The parsed filing metadata.
    """
    path = CORPUS_DIR / filename
    return parse_header(read_header_text(path), str(path))


# --- Case A - NVDA reduced header: the fallback chain must use the URL slug, not filing_date.
def test_case_a_nvda_slug_fallback() -> None:
    """NVDA 10-K (reduced header) resolves calendar_year from the URL slug, not filing_date."""
    meta = _meta("NVDA_10K_2025-02-26_full.txt")
    assert meta.ticker == "NVDA"
    assert meta.filing_type == "10-K"
    assert meta.filing_date == date(2025, 2, 26)
    assert meta.report_period is None
    assert meta.raw_quarter is None
    # Slug nvda-20250126 -> 2025-01-26 -> 2025; NOT the 2025 filing year (same here, but the
    # branch is what is pinned - see Case D/F where the years genuinely diverge).
    assert meta.calendar_year == 2025
    assert meta.fiscal_label == "FY2025"


# --- Case B - AAPL full header: use Report Period, never the (fiscal) Quarter value.
def test_case_b_aapl_report_period_not_quarter() -> None:
    """AAPL 10-K resolves calendar_year from Report Period, never from the fiscal Quarter."""
    meta = _meta("AAPL_10K_2023Q3_2023-11-03_full.txt")
    assert meta.ticker == "AAPL"
    assert meta.filing_type == "10-K"
    assert meta.filing_date == date(2023, 11, 3)
    assert meta.report_period == date(2023, 9, 30)
    assert meta.raw_quarter == "2023Q3"  # preserved verbatim
    assert meta.calendar_year == 2023  # from Report Period, NOT from "Quarter: 2023Q3"
    assert meta.fiscal_label == "FY2023"  # NOT "Q3-2023", NOT "2023Q3"


# --- Case C - corpus sweep + fallback-branch coverage (the regression guard).
def test_case_c_corpus_sweep_and_fallthrough_set() -> None:
    """All 246 files parse; the reduced-header set is 54; exactly GE falls through to filing_date.

    Note:
        The plan's Case C text names ``{DE, GE}`` as filing-date fallthroughs, but that wording
        is older than the Round-1 fix that widened the slug rule to "first valid YYYYMMDD", which
        rescues DE (``de-20251102x10k.htm`` -> ``20251102`` -> 2025 through the slug branch).
        Checked against the real bytes: 53 of 54 reduced-header files resolve via the slug, and GE
        is the only filing-date fallthrough. So this asserts the byte-correct set and pins DE's
        slug rescue. See ``docs/private_docs/ASSUMPTIONS.md`` for the reconciliation.
    """
    metas = list(iter_corpus(CORPUS_DIR))
    assert len(metas) == 246  # every file parses, no exceptions

    no_report_period = {Path(m.source_path).name for m in metas if m.report_period is None}
    no_quarter = {Path(m.source_path).name for m in metas if m.raw_quarter is None}
    assert len(no_report_period) == 54
    assert no_report_period == no_quarter  # the two reduced-header sets are identical

    # Of the 54 reduced-header files, exactly one (GE) lacks any 8-digit slug date and falls
    # through to filing_date; the other 53 (incl. DE) resolve via the URL slug. We re-derive the
    # branch here rather than trusting the year, so the slug branch is proven to actually fire.
    from fde_rag.ingest import _year_from_url_slug

    reduced = [m for m in metas if m.report_period is None]
    slug_resolved = {Path(m.source_path).name for m in reduced if _year_from_url_slug(m.source_url) is not None}
    filing_date_fallthrough = {Path(m.source_path).name for m in reduced if _year_from_url_slug(m.source_url) is None}
    assert len(slug_resolved) == 53
    assert "DE_10K_2025-12-18_full.txt" in slug_resolved  # the widened-rule rescue
    assert filing_date_fallthrough == {"GE_10K_2015-02-27_full.txt"}


# --- Case D - GE cross-year outlier: accession-scoped carve-out emits 2014.
def test_case_d_ge_carve_out() -> None:
    """GE 10-K (reduced header, cross-year) resolves to 2014 via the accession-scoped carve-out."""
    meta = _meta("GE_10K_2015-02-27_full.txt")
    assert meta.report_period is None
    assert meta.raw_quarter is None
    assert meta.filing_date == date(2015, 2, 27)
    assert _accession_from_url(meta.source_url) == GE_ACCESSION
    assert meta.calendar_year == 2014  # carve-out overrides the 2015 filing-date fallback + oracle
    assert meta.fiscal_label == "FY2014"


# --- Case E - independent EDGAR oracle over all 246, with the single declared exception {GE}.
def test_case_e_edgar_oracle_all_files() -> None:
    """parse_header(...).calendar_year == year(EDGAR reportDate) for all 246, except GE.

    Also asserts every corpus accession resolves in the fixture - a missing entry is a failure
    (a coverage hole must not pass as agreement), and any mismatch other than GE is a real parser
    bug the independent oracle just caught.
    """
    oracle: dict[str, str] = json.loads(ORACLE_PATH.read_text())
    metas = list(iter_corpus(CORPUS_DIR))
    assert len(metas) == 246

    mismatches: list[tuple[str, int, str]] = []
    for meta in metas:
        accession = _accession_from_url(meta.source_url)
        assert accession is not None, f"no accession in URL for {meta.source_path}"
        assert accession in oracle, f"accession {accession} missing from oracle fixture (coverage hole)"
        oracle_year = int(oracle[accession][:4])
        if meta.calendar_year != oracle_year and accession != GE_ACCESSION:
            mismatches.append((Path(meta.source_path).name, meta.calendar_year, oracle[accession]))

    assert not mismatches, f"parser disagrees with EDGAR oracle (non-GE): {mismatches}"
    # The declared exception must really be the carve-out (parser 2014 vs anomalous oracle 2015).
    assert oracle[GE_ACCESSION][:4] == "2015"
    ge = _meta("GE_10K_2015-02-27_full.txt")
    assert ge.calendar_year == 2014


# --- Case F - cross-year 10-Q: bucket on period end, not the filing year (157/246 are 10-Qs).
def test_case_f_cross_year_10q() -> None:
    """DIS 10-Q (Report Period 2022-12-31, filed 2023) buckets to 2022, not the filing year."""
    meta = _meta("DIS_10Q_2022Q4_2023-02-08_full.txt")
    assert meta.filing_type == "10-Q"
    assert meta.report_period == date(2022, 12, 31)
    assert meta.filing_date == date(2023, 2, 8)
    assert meta.raw_quarter == "2022Q4"
    assert meta.calendar_year == 2022  # period-end year, NOT the 2023 filing year


# --- Invariant guards (the Reviewer also checks these): three distinct date fields.
def test_invariant_distinct_date_fields() -> None:
    """raw_quarter, fiscal_label, and calendar_year are kept as three distinct fields."""
    meta = _meta("AAPL_10K_2023Q3_2023-11-03_full.txt")
    assert meta.raw_quarter == "2023Q3"
    assert meta.fiscal_label == "FY2023"
    assert meta.calendar_year == 2023
    assert meta.raw_quarter != meta.fiscal_label
    assert str(meta.calendar_year) not in (meta.raw_quarter,)

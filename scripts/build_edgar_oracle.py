"""Test-only: build the committed EDGAR oracle fixture ``tests/edgar_periods.json``.

The real period of report for every filing lives in SEC EDGAR's submissions API
(``https://data.sec.gov/submissions/CIK##########.json``), which returns ``reportDate`` keyed
by ``accessionNumber``. That's a source with nothing to do with the header parser, which is the
whole point. This script fetches it once and writes ``{accession: reportDate}`` so the Case-E
golden test can check ``parse_header(...).calendar_year == year(reportDate)`` for all 246 files
offline.

The production parser (:mod:`fde_rag.ingest`) stays header-only and offline. EDGAR is touched
only here, at fixture-build time.

Run:
    SEC_CONTACT=you@example.com .venv/bin/python scripts/build_edgar_oracle.py

Note:
    Sends a real ``User-Agent`` and rate-limits to respect SEC's fair-access rules. Joins on the
    accession STRING, not the CIK prefix: GE's accession prefix ``0000040545`` isn't its entity
    CIK ``0000040554``. If any corpus accession can't be resolved after shard-paging, the script
    says so loudly, a coverage hole must not pass as agreement.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fde_rag.config import CORPUS_DIR  # noqa: E402
from fde_rag.ingest import _accession_from_url, iter_corpus, read_header_text, parse_header  # noqa: E402

# SEC asks for a descriptive User-Agent with contact info and ~10 req/s max. The contact is read
# from SEC_CONTACT (env) so it isn't hardcoded; set it to a real address before running, since SEC
# throttles a missing or placeholder contact.
_CONTACT: str = os.environ.get("SEC_CONTACT", "set-SEC_CONTACT@example.com")
_USER_AGENT: str = f"fde-rag-research {_CONTACT}"
_REQUEST_DELAY_S: float = 0.2
_SUBMISSIONS_URL: str = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"
_SHARD_URL: str = "https://data.sec.gov/submissions/{name}"
_FIXTURE_PATH: Path = Path(__file__).resolve().parent.parent / "tests" / "edgar_periods.json"


def _session() -> requests.Session:
    """Build a requests session with the SEC-required User-Agent header.

    Returns:
        A configured session.
    """
    session = requests.Session()
    session.headers.update({"User-Agent": _USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return session


def _get_json(session: requests.Session, url: str) -> dict:
    """GET a URL and return parsed JSON, rate-limited and error-checked.

    Args:
        session: The requests session to use.
        url: The URL to fetch.

    Returns:
        The parsed JSON body.

    Raises:
        requests.HTTPError: If the response status is an error.
    """
    time.sleep(_REQUEST_DELAY_S)
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _collect_report_dates(submissions: dict) -> dict[str, str]:
    """Extract ``{accessionNumber: reportDate}`` from a submissions ``filings`` block.

    Args:
        submissions: A dict with a ``recent`` block of parallel arrays (or a shard's own
            top-level parallel arrays).

    Returns:
        A mapping of dashed accession number to ISO ``reportDate``.
    """
    recent = submissions.get("recent", submissions)
    accessions = recent.get("accessionNumber", [])
    report_dates = recent.get("reportDate", [])
    return dict(zip(accessions, report_dates))


def _fetch_cik_report_dates(session: requests.Session, cik: str) -> dict[str, str]:
    """Fetch all ``accession -> reportDate`` entries for one CIK, paging older shards.

    Args:
        session: The requests session to use.
        cik: The (zero-padded or not) Central Index Key.

    Returns:
        A mapping of dashed accession number to ISO ``reportDate`` for that CIK.
    """
    data = _get_json(session, _SUBMISSIONS_URL.format(cik=cik))
    mapping = _collect_report_dates(data.get("filings", {}))
    for shard in data.get("filings", {}).get("files", []):
        shard_data = _get_json(session, _SHARD_URL.format(name=shard["name"]))
        mapping.update(_collect_report_dates(shard_data))
    return mapping


def build_fixture() -> None:
    """Build and write ``tests/edgar_periods.json`` for every corpus accession.

    Resolves each corpus filing's accession to EDGAR's ``reportDate`` by fetching submissions
    keyed on the header CIK and joining on the accession string. Logs any unresolved
    accession and exits non-zero if any remain (no silent gaps).

    Raises:
        SystemExit: If any corpus accession cannot be resolved in EDGAR.
    """
    session = _session()

    # Gather (cik, accession, filename) for every filing; group accessions by header CIK.
    filings: list[tuple[str, str, str]] = []
    ciks: dict[str, None] = {}
    for path in sorted(CORPUS_DIR.glob("*_full.txt")):
        meta = parse_header(read_header_text(path), str(path))
        accession = _accession_from_url(meta.source_url)
        if accession is None:
            print(f"WARN no accession in URL for {path.name}: {meta.source_url}")
            continue
        filings.append((meta.cik, accession, path.name))
        ciks[meta.cik] = None

    # Fetch each unique CIK's accession -> reportDate map once.
    by_cik: dict[str, dict[str, str]] = {}
    for index, cik in enumerate(ciks, start=1):
        print(f"[{index}/{len(ciks)}] fetching CIK {cik} ...")
        by_cik[cik] = _fetch_cik_report_dates(session, cik)

    # Resolve every corpus accession; collect the fixture and any misses.
    fixture: dict[str, str] = {}
    unresolved: list[str] = []
    for cik, accession, name in filings:
        report_date = by_cik.get(cik, {}).get(accession)
        if report_date:
            fixture[accession] = report_date
        else:
            unresolved.append(f"{name} (CIK {cik}, accession {accession})")

    if unresolved:
        print("\nUNRESOLVED accessions (coverage hole - fix before committing the fixture):")
        for item in unresolved:
            print(f"  - {item}")
        raise SystemExit(1)

    _FIXTURE_PATH.write_text(json.dumps(dict(sorted(fixture.items())), indent=2) + "\n")
    print(f"\nWrote {len(fixture)} accession->reportDate entries to {_FIXTURE_PATH}")


if __name__ == "__main__":
    build_fixture()

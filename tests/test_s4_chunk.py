"""S4 golden tests (Cases A-D): pin the chunker against the real corpus bytes.

S4 feeds the numeric guard, which matches a quoted number against ``chunk.body_text``. So the case
that matters is A: the AAPL income statement must survive whole, with all three periods and its
"in millions" scale note in one ``is_table`` chunk. A chunker that splits the table on the 512
window passes a naive "does some chunk contain 394,328" check but fails Case A, which is the oracle
that a real statement stayed whole with its scale. Run Case A first.

Case B pins the prose windows (size, overlap, the header prefix, no nbsp), Case C the chunk_id
shape and the KO 2022Q3 collision (invariant #5), and Case D sweeps all 246 files for the
regression floor. The sweep encodes every chunk with tiktoken (~20-30s), reads each body once, no
fixtures.
"""

from __future__ import annotations

import re

from fde_rag.config import CORPUS_DIR
from fde_rag.ingest import chunk_filing

_AAPL_PATH = CORPUS_DIR / "AAPL_10K_2022Q3_2022-10-28_full.txt"


# --- Case A - the AAPL income statement is one atomic is_table chunk (the S4 trap, run first).
def test_case_a_aapl_income_statement_atomic() -> None:
    """The CONSOLIDATED STATEMENTS OF OPERATIONS lands whole: 3 periods, scale note, one chunk."""
    chunks = chunk_filing(_AAPL_PATH)
    # Filter on the table ROW string, not the two tokens co-occurring: MD&A prose can mention "total
    # net sales" and "394,328" separately, but only the income-statement row has them pipe-laid out.
    tn = [c for c in chunks if "Total net sales | 394,328" in c.body_text]
    assert len(tn) == 1
    c = tn[0]
    assert c.is_table is True
    # All three periods in the one chunk (the table wasn't split on the 512 window).
    assert "394,328" in c.body_text and "365,817" in c.body_text and "274,515" in c.body_text
    assert "316,199" in c.body_text  # the Products row above Total net sales, same chunk
    assert "in millions" in c.body_text.lower()  # scale note from the 300-char header tail
    assert "September 24,2022" in c.body_text  # period header pulled in
    assert c.token_count > 0
    assert "\xa0" not in c.body_text


# --- Case B - Risk Factors prose windows: size, overlap, header prefix, no nbsp.
def test_case_b_aapl_risk_factors_prose_windows() -> None:
    """Risk Factors splits into many prose chunks near the target, with light overlap and a header."""
    rf = [c for c in chunk_filing(_AAPL_PATH) if c.section_canonical == "Risk Factors"]
    assert len(rf) > 1  # the ~70K-char section is many chunks
    assert all(c.is_table is False for c in rf)
    assert all(0 < c.token_count <= 640 for c in rf)  # ~512 target + overlap slack, none runaway
    assert all("\xa0" not in c.body_text and "\xa0" not in c.embedding_text for c in rf)
    # company is "Apple Inc" with NO trailing period (verified from the parsed metadata), so the
    # bracketed header has no period after "Inc".
    assert rf[0].embedding_text.startswith("[Apple Inc (AAPL) | 10-K FY2022 | Risk Factors]")
    assert "[Apple Inc (AAPL) | 10-K FY2022 | Risk Factors]" not in rf[0].body_text  # header not in body
    # light overlap: some trailing text of one prose chunk reappears at the head of the next.
    assert any(
        rf[i].body_text[-40:].strip() and rf[i].body_text[-40:].strip()[:20] in rf[i + 1].body_text
        for i in range(len(rf) - 1)
    )


# --- Case C - chunk_id shape and the KO 2022Q3 collision (invariant #5).
def test_case_c_chunk_id_shape_and_ko_disjoint() -> None:
    """chunk_id has the pinned format and the two KO 2022Q3 10-Qs produce disjoint id sets."""
    c = chunk_filing(_AAPL_PATH)[0]
    assert re.fullmatch(r"AAPL_10K_2022-10-28_[a-z0-9-]+_\d{3}_[0-9a-f]{8}", c.chunk_id)
    ko_a = {c.chunk_id for c in chunk_filing(CORPUS_DIR / "KO_10Q_2022Q3_2022-07-27_full.txt")}
    ko_b = {c.chunk_id for c in chunk_filing(CORPUS_DIR / "KO_10Q_2022Q3_2022-10-26_full.txt")}
    # same ticker + quarter label, different filing_date -> no collision.
    assert ko_a and ko_b and ko_a.isdisjoint(ko_b)


# --- Case D - corpus sweep (the regression guard): never raises, fields set, a table exists, MS [].
def test_case_d_corpus_sweep() -> None:
    """All 246 files chunk without raising; fields hold; >=1 table fires; MS yields []."""
    paths = sorted(CORPUS_DIR.glob("*_full.txt"))
    assert len(paths) == 246

    total = 0
    any_table = False
    for path in paths:
        for c in chunk_filing(path):  # never raises
            total += 1
            assert c.token_count > 0
            assert c.body_text.strip()
            assert c.section_canonical
            assert c.part is None  # H4 owns part tracking
            assert c.is_empty_pointer is False  # H3 owns the pointer routing
            assert "\xa0" not in c.body_text
            if c.is_table:
                any_table = True

    # Real corpus is ~30-35K chunks (section text ~15.0M o200k tokens / ~450 effective per chunk).
    # The floor catches a chunker that silently drops most content while leaving margin.
    assert total > 15000
    assert any_table  # table detection actually fires somewhere in the corpus
    assert chunk_filing(CORPUS_DIR / "MS_10K_2026-02-19_full.txt") == []  # zero sections -> zero chunks

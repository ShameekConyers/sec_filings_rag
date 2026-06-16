"""S3 golden tests (Cases A-F): pin the section splitter against the real corpus bytes.

A wrong split is invisible and expensive: it feeds the wrong section to every retrieval filter, so
the model answers a risk question off the MD&A. These cases prove the real body headings are found
(not the TOC rows that share their text), the inline cross-references collapse to one heading, and
the cleanup pre-pass doesn't gut the prose. Cases A and D carry the most weight: Case A's
``len > 40000`` + ``"adversely affected"`` is the prose-survival oracle (a footer regex that guts
the section fails it even with the footer marker gone), and Case D proves the classifier doesn't
drown in PFE's 28 inline references.

Note:
    Case F's no-TOC-row oracle (``_TOC_ROW_SHAPE``) requires the page number on the SAME line as
    the item token (before the first newline), then the next contents row. That is the real tell of
    a table-of-contents row. The plan's draft used ``\\s*`` there, which crosses a newline and so
    false-flags a legitimately-empty real item (Item 6 ``[Reserved]``, Item 4 Mine Safety "Not
    applicable") whose page number sits on the next line before the next Part. Those 5 corpus files
    are real headings, not TOC rows. The tight shape matches zero section texts, which is the
    guarantee the plan actually wants. (Verified: no queried section ever matches even the loose
    shape, so the four sections retrieval filters on are clean either way.)
"""

from __future__ import annotations

import re

from fde_rag.config import CORPUS_DIR
from fde_rag.ingest import load_sections

# The four sections the demo queries; every demo-subset 10-K must yield exactly one of each.
_FOUR_SECTIONS: tuple[str, ...] = (
    "Risk Factors",
    "MD&A",
    "Legal Proceedings",
    "Financial Statements",
)
# The 8 demo issuers whose 10-Ks are the exactly-one regression guard. JPM is excluded on purpose:
# it incorporates risk factors by reference and yields thin sections (OD-3, like MS).
_DEMO_ISSUERS: tuple[str, ...] = (
    "AAPL",
    "TSLA",
    "NVDA",
    "MSFT",
    "GOOG",
    "JNJ",
    "PFE",
    "MRK",
)
# Independent no-TOC-row oracle (defined here, not imported from the splitter, so it isn't circular
# with the classifier's own step-3 regex). A TOC row carries its page number on the same line as
# the item token, then the next `Item N` / `Part` row. A real (possibly empty) body heading never
# does: its page break sits after a newline. So this must match ZERO returned section texts.
_TOC_ROW_SHAPE: re.Pattern[str] = re.compile(
    r"(?i)^Item\s+\d+[A-C]?[^\n]{0,170}?\|?[ \t\xa0]*(?:pages?[ \t\xa0]*)?"
    r"\d[\d ,.–-]*\n[ \t\xa0]*(?:Item\s+\d|Part\s+[IVXLC])"
)


# --- Case A - AAPL: jammed heading, TOC trap, footer/prose survival (the load-bearing case).
def test_case_a_aapl_jammed_heading_and_prose_survival() -> None:
    """AAPL 10-K: Risk Factors is the BODY heading (~22310), not the TOC row (~4574), and intact."""
    secs = load_sections(CORPUS_DIR / "AAPL_10K_2022Q3_2022-10-28_full.txt")[1]
    rf = [s for s in secs if s.section_canonical == "Risk Factors"]
    assert len(rf) == 1
    assert rf[0].char_start > 20000  # the body heading (~22310), NOT the TOC row (~4574)
    assert "business, reputation, results of operations" in rf[0].text[:120]  # real heading prose
    assert len(rf[0].text) > 40000  # the section is intact (~70,800 chars), not gutted
    assert "adversely affected" in rf[0].text  # deep risk prose survived the cleanup pass
    assert "Form 10-K | 4" not in rf[0].text  # footer markers stripped
    assert "Total net sales" not in rf[0].text  # didn't bleed into the income statement
    assert any(s.section_canonical == "MD&A" for s in secs)


# --- Case B - TSLA (all-caps + page-glued heading) and AMZN (pipe-form heading).
def test_case_b_tsla_caps_and_amzn_pipe() -> None:
    """TSLA caps heading + de-glued MD&A both found; AMZN's `Item 1A. | Risk Factors` matches once."""
    tsla = load_sections(CORPUS_DIR / "TSLA_10K_2026-01-29_full.txt")[1]
    assert {"Risk Factors", "MD&A"} <= {s.section_canonical for s in tsla}

    amzn = load_sections(CORPUS_DIR / "AMZN_10K_2026-02-06_full.txt")[1]
    amzn_rf = [s for s in amzn if s.section_canonical == "Risk Factors"]
    assert len(amzn_rf) == 1  # the pipe after the item token didn't break detection
    assert "Please carefully consider" in amzn_rf[0].text[:80]


# --- Case C - JNJ: lowercase title, reversed MD&A tail, inline ref rejected.
def test_case_c_jnj_lowercase_and_reversed_mda() -> None:
    """JNJ 10-K: lowercase `Risk factors` heading found once, not the inline ref; reversed MD&A too."""
    secs = load_sections(CORPUS_DIR / "JNJ_10K_2024Q4_2025-02-13_full.txt")[1]
    rf = [s for s in secs if s.section_canonical == "Risk Factors"]
    assert len(rf) == 1 and rf[0].char_start < 80000  # the real heading (~49551), not the ref
    # MD&A must be the real body heading (~105270), NOT the inline enumeration
    # `...operating results under: Item 7. Management's discussion ... of this Report` (~18796).
    # Pinning existence alone hid a wrong-offset capture: the colon after the cue `under` slipped
    # the reference past the cue check, and dedup-to-first then evicted the real heading.
    mda = [s for s in secs if s.section_canonical == "MD&A"]
    assert len(mda) == 1 and mda[0].char_start > 100000  # the real heading, not the reference
    assert "of this Report; and Note" not in mda[0].text[:120]  # not the reference span


# --- Case D - PFE: inline references at scale (28 of them collapse to one heading).
def test_case_d_pfe_inline_references_collapse() -> None:
    """PFE 10-K: 28 inline `Item 1A. Risk Factors ...` references; exactly one survives as a heading."""
    secs = load_sections(CORPUS_DIR / "PFE_10K_2025-02-27_full.txt")[1]
    rf = [s for s in secs if s.section_canonical == "Risk Factors"]
    assert len(rf) == 1
    assert "This section describes the material risks" in rf[0].text[:80]


# --- Case E - AAPL 10-Q: repeated item numbers, named from titles, inline refs not matched.
def test_case_e_aapl_10q_repeated_item_numbers() -> None:
    """AAPL 10-Q: Item 1 is Financial Statements (Part I) and Legal Proceedings (Part II); both named."""
    names = {s.section_canonical for s in load_sections(CORPUS_DIR / "AAPL_10Q_2025Q2_2025-08-01_full.txt")[1]}
    assert {"Risk Factors", "Financial Statements", "Legal Proceedings"} <= names


# --- Case F - corpus sweep: the regression guard that replaces eyeballing all 246 files.
def test_case_f_corpus_sweep() -> None:
    """All 246 files split without error; the demo 10-Ks are exactly-one each, no dups, no TOC rows."""
    paths = sorted(CORPUS_DIR.glob("*_full.txt"))
    assert len(paths) == 246  # the full corpus is present

    demo_10k_seen = 0
    for path in paths:
        secs = load_sections(path)[1]  # never raises

        names = [s.section_canonical for s in secs]
        assert len(names) == len(set(names)), f"duplicate section name in {path.name}"  # no dups

        for section in secs:
            assert not _TOC_ROW_SHAPE.match(section.text), (
                f"{path.name}: {section.section_canonical} section text is a TOC row"
            )

        ticker = path.name.split("_", 1)[0]
        if "_10K_" in path.name and ticker in _DEMO_ISSUERS:
            demo_10k_seen += 1
            counts = {s: names.count(s) for s in _FOUR_SECTIONS}
            assert all(n == 1 for n in counts.values()), f"{path.name}: not exactly-one each: {counts}"

            # Document-order invariant: in a 10-K, Item 1A (Risk Factors) precedes Item 7 (MD&A)
            # precedes Item 8 (Financial Statements). An inversion means a cross-reference or a TOC
            # row was captured as the heading instead of the real one - the cheapest corpus-wide
            # oracle for the B1 capture class (it's what caught the MRK Financial Statements TOC row).
            pos = {s.section_canonical: s.char_start for s in secs}
            assert pos["Risk Factors"] < pos["MD&A"] < pos["Financial Statements"], (
                f"{path.name}: queried sections out of document order (a reference/TOC was captured): {pos}"
            )

    assert demo_10k_seen == 29  # the 8 demo issuers' 10-Ks (JPM excluded; it's incorporation-by-ref)

    # The incorporation-by-reference outlier, pinned explicitly (OD-3): MS restates nothing, so it
    # yields zero named sections. That's the filing, not a parser bug. Do NOT assert "every 10-K is
    # non-empty" (false here) or "every 10-Q has Risk Factors" (false: Part II empty pointers, H3).
    assert load_sections(CORPUS_DIR / "MS_10K_2026-02-19_full.txt")[1] == []


# --- Case G - B1 regression guard: a cross-reference or TOC row must never win over the real body
# heading. Each of these captured the wrong offset before the step-1 colon fix and steps 5b/5c.
def test_case_g_reference_and_toc_captures_rejected() -> None:
    """The real body heading wins over an earlier reference / TOC row (dedup-to-first would evict it)."""
    # JNJ: real MD&A (~105270), not the `...under: Item 7 ... of this Report` enumeration (~18796).
    jnj = load_sections(CORPUS_DIR / "JNJ_10K_2024Q4_2025-02-13_full.txt")[1]
    mda = [s for s in jnj if s.section_canonical == "MD&A"]
    assert len(mda) == 1 and mda[0].char_start > 100000

    # KO: real Financial Statements (the statement tables, ~316139), not the
    # `...Supplementary Data" of this report` reference (~13504) whose quote sits past the core.
    ko = load_sections(CORPUS_DIR / "KO_10K_2025-02-20_full.txt")[1]
    ko_fs = [s for s in ko if s.section_canonical == "Financial Statements"]
    assert len(ko_fs) == 1 and ko_fs[0].char_start > 300000

    # MRK: real Financial Statements (~349209), not the TOC row at ~5224 whose `| 75` page number
    # closes the title line and whose next contents row starts with `|`, not `Item`/`Part`.
    mrk = load_sections(CORPUS_DIR / "MRK_10K_2025-02-25_full.txt")[1]
    mrk_fs = [s for s in mrk if s.section_canonical == "Financial Statements"]
    assert len(mrk_fs) == 1 and mrk_fs[0].char_start > 300000

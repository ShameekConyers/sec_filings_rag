"""S2 golden tests (Cases A-E): pin the iXBRL stripper against the real corpus bytes.

The trap S2 guards against is invisible: a stripper that keys on character ratio would delete
every financial table while looking tidy, gutting every numeric question. So Case A (the table
survives) is the one that matters most; Cases C and E exist so the zero-iXBRL passthrough and the
digit-run edge can't regress silently.

Note:
    The residual-iXBRL check defines its OWN token list (``_RESIDUAL_TOKENS``) rather than reusing
    the stripper's predicate. Reusing it would be circular: the stripper drops exactly what its
    predicate matches, so an under-matching predicate (one that forgot ``iso4217:``) would pass
    its own test while leaving real markup behind. The independent list is the oracle.
"""

from __future__ import annotations

import re

from fde_rag.config import CORPUS_DIR
from fde_rag.ingest import read_body_text, strip_ixbrl

# Independent residual-iXBRL oracle: the same structured tokens as the gate, written out HERE so
# the test does not import the stripper's predicate (see the module note on circularity). A bare
# `xbrl` is deliberately excluded: it false-matches GE's prose mention and would flag a clean file.
_RESIDUAL_TOKENS: tuple[str, ...] = ("us-gaap", "fasb.org", "xbrli:", "iso4217:")

# A comma-grouped figure like `383,285` or `1,785,288,846` - how every real financial-statement
# number is written in this corpus. Used by the Case D content guard below.
_COMMA_FIGURE: re.Pattern[str] = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")

# The 4 MSFT files whose iXBRL is spread over hundreds of clean URL lines (not one blob line).
_MSFT_MULTILINE_FILES: tuple[str, ...] = (
    "MSFT_10K_2022Q2_2022-07-28_full.txt",
    "MSFT_10Q_2022Q1_2022-04-26_full.txt",
    "MSFT_10Q_2022Q3_2022-10-25_full.txt",
    "MSFT_10Q_2022Q4_2023-01-24_full.txt",
)
# The single zero-iXBRL outlier: GE predates inline XBRL, so its body is a clean passthrough.
_GE_FILE: str = "GE_10K_2015-02-27_full.txt"


def _has_residual_ixbrl(text: str) -> bool:
    """Report whether any independent iXBRL signature token survives in stripped text.

    Args:
        text: A stripped filing body.

    Returns:
        ``True`` if any token in :data:`_RESIDUAL_TOKENS` appears (case-insensitively).
    """
    lowered = text.lower()
    return any(token in lowered for token in _RESIDUAL_TOKENS)


def count_signature_lines(text: str) -> int:
    """Count lines carrying an independent iXBRL signature token (test-side oracle).

    Defined with the test's own token list, not the stripper's, so the count is an external check
    on the stripper rather than a tautology.

    Args:
        text: Any filing body, stripped or raw.

    Returns:
        The number of lines containing at least one residual token.
    """
    return sum(1 for line in text.splitlines() if any(t in line.lower() for t in _RESIDUAL_TOKENS))


# --- Case A - AAPL: the table-survival gate (the trap). Tables must survive a clean strip.
def test_case_a_aapl_tables_survive() -> None:
    """AAPL 10-K: iXBRL markup is gone but the income-statement rows and section headings stay."""
    body = strip_ixbrl(read_body_text(CORPUS_DIR / "AAPL_10K_2023Q3_2023-11-03_full.txt"))
    assert not _has_residual_ixbrl(body)  # markup gone
    assert "Total net sales | $ | 383,285" in body  # the income-statement row survives
    assert "394,328" in body and "365,817" in body  # prior-year figures survive
    assert "Item 1A" in body or "Risk Factors" in body  # body content intact (TOC/heading survives)


# --- Case B - MSFT: multi-line iXBRL (hundreds of clean URL lines) is removed.
def test_case_b_msft_multiline_removed() -> None:
    """MSFT 10-K: the ~405 signature lines are stripped and the revenue row survives."""
    path = CORPUS_DIR / "MSFT_10K_2022Q2_2022-07-28_full.txt"
    raw = read_body_text(path)
    body = strip_ixbrl(raw)
    assert count_signature_lines(raw) > 50  # raw really has the multi-line markup
    assert count_signature_lines(body) == 0  # all of it removed
    assert "Revenue |  | $ | 198,270" in body  # the real revenue row survives
    assert body.count("\n") < raw.count("\n")  # lines were actually removed


# --- Case C - GE: zero-iXBRL passthrough (the outlier). Byte-identical, no crash.
def test_case_c_ge_passthrough() -> None:
    """GE 10-K (predates inline XBRL): stripping changes nothing, byte-for-byte."""
    raw = read_body_text(CORPUS_DIR / _GE_FILE)
    assert strip_ixbrl(raw) == raw  # nothing dropped, byte-identical, no crash


# --- Case D - corpus sweep: the regression guard that replaces eyeballing all 246 files.
def test_case_d_corpus_sweep() -> None:
    """All 246 files strip without error to a non-empty, iXBRL-free body, in the verified shape."""
    paths = sorted(CORPUS_DIR.glob("*_full.txt"))
    assert len(paths) == 246  # the full corpus is present

    unchanged: list[str] = []
    dropped_many: list[str] = []
    dropped_one: list[str] = []
    other: list[tuple[str, int]] = []
    for path in paths:
        raw = read_body_text(path)
        body = strip_ixbrl(raw)
        assert body.strip(), f"empty body after stripping {path.name}"
        assert not _has_residual_ixbrl(body), f"residual iXBRL in {path.name}"

        # Content guard (the shape checks below only count lines). Case A/B prove tables survive for
        # AAPL and MSFT; the other 239 single-blob files are unchecked for content. A figure-bearing
        # line should only ever get dropped because it is genuine iXBRL markup. If one is dropped
        # without a namespace token, rule 2 or a future ratio heuristic has started eating real
        # numbers - the disqualifying S2 error. (The 6 known files where a dropped blob carries a
        # cover-page figure like shares-outstanding all carry a namespace token, so they pass.)
        body_lines = set(body.splitlines(keepends=True))
        for line in raw.splitlines(keepends=True):
            if line in body_lines or not _COMMA_FIGURE.search(line):
                continue
            lowered = line.lower()
            assert any(t in lowered for t in _RESIDUAL_TOKENS), (
                f"{path.name}: dropped a figure-bearing line with no iXBRL signature: {line[:80]!r}"
            )

        dropped = raw.count("\n") - body.count("\n")
        if body == raw:
            unchanged.append(path.name)
        elif dropped > 50:
            dropped_many.append(path.name)
        elif dropped == 1:
            dropped_one.append(path.name)
        else:
            other.append((path.name, dropped))

    # Exactly one file (GE) is unchanged; the 4 MSFT files drop many lines; the other 241 drop
    # exactly the single blob line. A future refresh that breaks this shape fails loudly here.
    assert unchanged == [_GE_FILE]
    assert sorted(dropped_many) == sorted(_MSFT_MULTILINE_FILES)
    assert len(dropped_one) == 241
    assert other == []  # no file drops an unexpected number of lines


# --- Case E - digit-run safety: rule 2 must not eat tables, but must catch a bare fragment.
def test_case_e_digit_run_safety() -> None:
    """A comma-grouped table row survives; a bare concatenated-digit fragment is dropped."""
    table_row = "Total net sales | $ | 383,285 | (3) | % | 394,328"
    fragment = "0000320193 000032019323000106 P1Y67"
    assert strip_ixbrl(table_row) == table_row  # commas, no 12+ digit run, no namespace token
    assert strip_ixbrl(fragment + "\n") == ""  # the 18-digit run trips rule 2

# FDE RAG - SEC Filings Q&A

Ask a business question about SEC 10-K / 10-Q filings, get back a grounded answer with its
sources. The whole point is that one LLM call produces the answer. Everything else happens before that
call: retrieval, fusion, and balancing the context across companies. So the quality comes from
how that context gets built, not from agent loops or multi-hop tricks.

> Status: still being built, one phase at a time (spine steps S1-S9, then hardening). Done so
> far: **S1**, the parser that reads each filing's header block into a typed `FilingMetadata`,
> company, ticker, filing type, the dates, and the one field that has to be right,
> `calendar_year`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

No API key needed yet. S1 is pure offline parsing. Once embeddings come in at S5, copy
`.env.example` to `.env` and set `OPENAI_API_KEY`.

## Run

```bash
# Tests: golden cases A-F, including the EDGAR oracle check across all 246 filings
.venv/bin/pytest -v

# Rebuild the test-only EDGAR oracle fixture (one-time, hits data.sec.gov)
.venv/bin/python scripts/build_edgar_oracle.py
```

The index build, the Streamlit app, and the eval runner all land in later phases.

## Layout

```
fde_rag/    config.py (data-model contracts) | ingest.py (S1 header parser) |
            index/retrieve/generate/app .py (stubs, filled in later phases)
eval/       question set + eval runner (later)
scripts/    build_edgar_oracle.py (test-only fixture builder)
tests/      test_s1_header.py | edgar_periods.json (committed oracle fixture)
docs/       PROMPT_LOG.md | EVAL_NOTES.md
data/index/ built index artifact (committed, later phases)
```

## Assumptions & decisions

The call that matters most in S1: every bit of metadata comes from the **header block inside each
file**, never the filename. And `calendar_year` means the year the filing *covers*, not the year
it was filed. A fallback chain works that out, because plenty of files don't spell the period out
directly.

> The full assumptions log lives in internal working notes during the build. It ships as
> `docs/ASSUMPTIONS.md` in the final deliverable.

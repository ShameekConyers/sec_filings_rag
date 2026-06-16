# Contributing

A single-call RAG demo over SEC EDGAR 10-K / 10-Q filings. Python.

## Setup
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env   # set ANTHROPIC_API_KEY (only needed for MODE=live; local + embeddings are keyless)
```
Use `.venv/bin/python` and `.venv/bin/pytest` for everything.

## Module layout
```
fde_rag/
  config.py     # data-model contracts (FilingMetadata, Chunk, Citation, QueryPlan) + settings
  ingest.py     # parse filings -> metadata -> sections -> chunks
  index.py      # embeddings + BM25 + inverted index
  retrieve.py   # per-entity filtered retrieval, RRF fusion, balanced context assembly
  generate.py   # the single LLM call + structured output
  app.py        # Streamlit front-end
eval/           # question set + offline eval runner
tests/          # golden tests (real expected values, read from the filings)
data/index/     # the committed, prebuilt index
```

## Conventions
- Clean, readable, **fully typed** Python. Small pure functions. Readability counts toward the grade.
- Google-style docstrings on every function and class (`Args:` / `Returns:` / `Raises:`).
- Comment the *why* when it isn't obvious, not the *what*.
- Secrets come from environment variables only (`ANTHROPIC_API_KEY`). Never hardcode them.
- Metadata comes from each filing's **in-file header block**, never the filename.
- Handle the unhappy paths: empty retrieval, a company that isn't in the corpus, a malformed
  question, an API error (back off, then say something clear).

## The one hard constraint
One LLM generation call produces the answer. Indexing, retrieval, fusion, and query analysis all
run before it; anything after it is non-LLM. Don't sneak a second generation call into the answer
path.

## Tests
```
.venv/bin/pytest -v
```
Every parsing step has a golden test, and its expected values were read straight from the real
filing bytes. Run them before you commit.

## Commits
Semantic format: `<type>: <subject>` (`feat`, `fix`, `docs`, `refactor`, `test`, `chore`), present
tense. Respect `.gitignore`, and never force-add an ignored file.

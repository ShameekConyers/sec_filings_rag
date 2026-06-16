# FDE RAG - SEC Filings Q&A

Ask a business question about SEC 10-K / 10-Q filings, get back a grounded answer with its
sources. The whole point is that one LLM call produces the answer. Everything else happens before that
call: retrieval, fusion, and balancing the context across companies. So the quality comes from
how that context gets built, not from agent loops or multi-hop tricks.

> Status: built one phase at a time. The spine (S1-S9) runs end to end: type a question, get a
> grounded, cited answer in one model call, with a sources panel and a per-entity coverage readout.
> S10 moved the prompt into an editable file (`prompts/answer_prompt.md`) and added conversation
> memory, so a follow-up like "how about its revenue?" resolves against the prior turn. S11 added the
> eval harness. The hardening layers (near-dup dedup, the numeric guard) are the remaining work.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The app works on a fresh clone with no API key, in `MODE=local`. "No key" does not mean "no setup":
local mode still embeds your question and generates the answer through [Ollama](https://ollama.com)
running on your machine, so you need Ollama up with two models pulled:

```bash
ollama pull nomic-embed-text   # query embeddings (both modes)
ollama pull llama3.1:8b         # local generation (MODE=local)
```

For the higher-quality live model (`claude-sonnet-4-6`), copy `.env.example` to `.env` and set
`ANTHROPIC_API_KEY`. The app loads `.env` on startup, so just pick "live" in the sidebar, no need to
export the key yourself. Embeddings stay local and keyless in both modes.

## Run

```bash
# The app: question box -> grounded cited answer + sources panel + query plan
MODE=local .venv/bin/streamlit run fde_rag/app.py

# Eval: deterministic Tier-1 metrics, written to docs/EVAL_NOTES.md (needs Ollama for the embedding)
MODE=local .venv/bin/python eval/run_eval.py

# Tests: the golden suite (S1 header oracle through the S11 eval metrics)
.venv/bin/pytest -v

# Rebuild the test-only EDGAR oracle fixture (one-time, hits data.sec.gov)
SEC_CONTACT=you@example.com .venv/bin/python scripts/build_edgar_oracle.py
```

The index is committed under `data/index/`, so the app loads it on first run (a few seconds to
re-fit BM25) and caches it, since Streamlit re-runs the script on every interaction.

You don't need to build the index for a fresh clone. To rebuild it from scratch you need the raw
`edgar_corpus/` filings (not shipped, too large) and Ollama with `nomic-embed-text` pulled; it makes
no generation call, so it's keyless:

```bash
.venv/bin/python -m fde_rag.index
```

To tune the prompt, launch the app with `APP_ENV=dev` and it re-reads `prompts/answer_prompt.md` on
every question. The default (`prod`) reads it once and freezes it, so a demo stays reproducible.
The offline RAGAS layer (Tier 2) is a separate runner, `eval/run_ragas.py`; see `docs/EVAL_NOTES.md`.

## Layout

```
fde_rag/    config.py (data-model contracts) | ingest.py (header parse + chunking) |
            index.py | retrieve.py | generate.py (the one call) | app.py | pipeline.py
prompts/    answer_prompt.md (the live [SYSTEM]/[USER] prompt, edit and re-run)
eval/       questions.yaml | metrics.py | run_eval.py (Tier-1) | run_ragas.py (Tier-2)
scripts/    build_edgar_oracle.py (test-only fixture builder)
tests/      golden suite (S1 header oracle through the S11 eval metrics)
docs/       PROMPT_LOG.md | EVAL_NOTES.md | ASSUMPTIONS.md
data/index/ built index artifact (committed)
```

## Assumptions & decisions

The call that matters most in S1: every bit of metadata comes from the **header block inside each
file**, never the filename. And `calendar_year` means the year the filing *covers*, not the year
it was filed. A fallback chain works that out, because plenty of files don't spell the period out
directly.

> The full assumptions and decisions log, phase by phase, is in
> [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md).

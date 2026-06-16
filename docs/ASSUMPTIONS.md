# Assumptions & Decisions

Every assumption and decision made while building, with the reasoning. Kept live phase by phase,
since it's graded signal and it's the basis for the demo walkthrough.

## S1 - header parsing & filing metadata

### Where the metadata comes from
- `manifest.json` is just a flat list of filenames with no per-filing metadata. Everything needed
  comes from the header block inside each file (the lines before the first `====` separator). That
  block is the source of truth, and the parser never looks at the filename. Why: the header keys are
  consistent and authoritative, while filenames are lossy and inconsistent.

### The reduced-header case (54 files)
- 54 of the 246 files leave out `Report Period:` and `Quarter:` (the newest annual 10-Ks and the
  single-filing companies). That's normal, not an error, so the parser just tolerates the missing
  lines.
- In this corpus, `Report Period` and `Quarter` always show up together: the set of files missing
  one is exactly the set missing the other (54 each, same files, verified). The parser still reads
  each line on its own, so a future corpus that breaks that pairing stays correct. The co-occurrence
  is written down here so that if it ever changes, it's a deliberate call and not a silent surprise.

### `calendar_year`: what it means and how it's resolved
- The one semantic call: `calendar_year` is the year of the period a filing reports on, not the year
  it was filed. Everything downstream leans on this: temporal bucketing, `fiscal_label`, and the
  oracle check. Why: the temporal demo questions ("how has NVIDIA's revenue changed over the last two
  years") group filings by the period they cover, not by when they were filed.
- The fallback chain, and the order matters:
  1. The `Report Period` year, when that line is there (192 of 246 files).
  2. Otherwise, the first valid `YYYYMMDD` run in the URL slug (the tail after the last `/`), year
     1990-2030. It doesn't have to sit right before `.htm`. This resolves 53 of the 54
     reduced-header files.
  3. Otherwise, the `filing_date` year, as a last resort. That fires for exactly one file, GE
     (below).
- Never pull `calendar_year` from `Quarter:`. `Quarter` is a fiscal quarter that doesn't line up
  across companies (Apple's FY2023 annual 10-K is labeled `2023Q3`). So `raw_quarter` keeps that
  value verbatim for display, `fiscal_label` is the derived human label (`FY2023`), and
  `calendar_year` is the integer period-of-report year. Three separate fields, never mashed together.

### One reconciliation: the DE fallthrough (a deviation from the plan's Case C wording)
- The plan's Case C text calls out `{DE, GE}` as the files that fall through to `filing_date`. That
  wording is older than the Round-1 fix that widened the slug rule to "first valid `YYYYMMDD`".
  Checking the real bytes: DE's slug `de-20251102x10k.htm` contains `20251102`, so DE actually
  resolves through the slug branch (-> 2025), exactly the case that fix was written for. So the
  byte-correct fallthrough set is `{GE}` alone, and 53 (not 52) reduced-header files resolve via the
  slug.
- The decision: the Case-C test asserts the byte-correct set (`{GE}` falls through, 53 resolve by
  slug, DE specifically in the slug set). That's the stronger regression guard. DE lands on 2025
  either way (filing date 2025-12-18 and slug period-end 2025-11-02 are both 2025), so this only
  changes which branch fires, not the answer. EDGAR confirms DE's `reportDate` is `2025-11-02`.

### GE: the one deliberate exception in 246 (currently 2014, and held open)
- GE Capital's FY2014 10-K (`GE_10K_2015-02-27_full.txt`) is the real edge case:
  - Reduced header (no `Report Period`), and its slug `gecc10k2014.htm` has no 8-digit date, so the
    chain would fall through to `filing_date` -> 2015, which is a year off.
  - EDGAR's own `reportDate` is wrong here too: `2015-02-27` (the filing date), not the fiscal
    year-end a 10-K is supposed to report.
  - The document is plainly GE Capital's FY2014 annual report.
- The current handling (not locked): a narrow carve-out in `parse_header`, keyed on the accession
  (`0000040545-15-000032` -> `2014`), that overrides both the filing-date fallback and EDGAR's
  anomalous value. GE is the single declared exception in the Case-E oracle test, an explicit
  allowlist the test reads, never a silent skip. Why override by hand: this is the one messy-data
  call no lookup can make, so it's made on purpose with the cost written down, rather than left to
  slip through as a default.
- Status: open, on purpose. It's the one genuinely judgmental data point, so it stays reopenable.
  Changing it is a binary with no other code impact:
  - (a) keep 2014 (current): the carve-out stays and GE stays the one Case-E exception.
  - (b) switch to 2015: drop the carve-out, GE then matches EDGAR's `reportDate`, and the Case-E
    exception set is empty.
  The code and golden tests pin (a) 2014 today; switching means editing the carve-out value and the
  Case D/E expectations together. Triggers to revisit: a corpus refresh that finally gives GE a
  `Report Period`, a second cross-year anomaly that makes a general rule cheaper than a one-off, or a
  call to never override the independent oracle.
- One gotcha: GE's accession prefix `0000040545` (GE Capital) isn't the same as its entity CIK
  `0000040554`, so the EDGAR join is on the accession string (fetched by the header CIK), not on the
  CIK prefix.

### Provenance and mechanics
- Files are read as UTF-8 explicitly (the bodies carry `\xa0`), and only the header slice is read,
  stopping at the first `====`. The JPM 10-K is about 377K tokens, and loading the whole thing to
  grab a 9-line header would be a waste.
- `filing_type` is normalized to the text before the first `" ("`: `"10-K (Annual Report)"` ->
  `"10-K"`, `"10-Q (Quarterly Report)"` -> `"10-Q"`.
- No LLM calls and no network in the production parser. EDGAR gets touched only by the test-only
  `scripts/build_edgar_oracle.py`, which builds the committed `tests/edgar_periods.json` fixture.

## S2 - strip iXBRL tag soup from the body

### What gets stripped, and the one decision that matters
- The body (everything after the first `====`, the complement of S1's header slice) starts with
  inline-XBRL tag soup: machine markup like `us-gaap:Revenues` and
  `http://fasb.org/us-gaap/2023#...`. It's pure noise to a retriever, it bloats token counts, and
  the same fasb.org URL repeated hundreds of times skews BM25 term stats. So S2 drops it before S3
  splits sections or S5 embeds anything.
- The load-bearing call: strip by iXBRL **signature**, never by character ratio. The tempting
  shortcut ("drop lines that are mostly symbols and digits") would delete every financial table,
  because a row like `383,285 | (3) | % | 394,328` is mostly digits and pipes. Deleting tables is
  the disqualifying error in finance QA, so the gate is on the signature alone. Verified on the real
  bytes: zero of MSFT's 405 signature lines carry a comma-formatted figure, and all 868
  comma-formatted figures in that file sit on ordinary lines, so a signature-gated drop leaves every
  table intact.

### The signature gate
- Drop a line if it has any structured namespace token (case-insensitive): `us-gaap`, `fasb.org`,
  `xbrli:`, `iso4217:`. `us-gaap` is the bare substring on purpose: it catches both the fact-tag
  form (`us-gaap:Revenues`, in all 245 iXBRL files) and the URL form (`.../us-gaap/2023#...`) in one
  token. `xbrli:` / `iso4217:` catch the reduced-header family (NVDA et al.).
- Or drop it if it has a run of 12+ digits with no separator (the "CIK runs" guard, for a stray
  fragment with no namespace token). Real figures are comma-grouped, so the longest unbroken digit
  run in genuine table data is 3; iXBRL artifacts run to 18+. Verified: zero non-signature lines
  corpus-wide have a 12+ digit run, so rule 1 already does all the real work and this is just
  belt-and-suspenders, pinned by a golden test so it can't start eating tables under a refresh.
- Two tokens are deliberately NOT in the gate. A bare `xbrl` would false-match GE's prose (it
  mentions "XBRL" in a sentence) and break its passthrough. `dei:` appears in 0 files, so adding it
  costs nothing and buys nothing.

### The two shapes, and the GE passthrough
- The iXBRL shows up two ways, both handled by the same line-level gate: 241 files put it on one
  giant blob line right after the `====` (AAPL's is ~15,700 chars); the 4 MSFT files
  (`MSFT_10K_2022Q2`, `MSFT_10Q` 2022Q1/2022Q3/2022Q4) spread it over hundreds of clean fasb.org URL
  lines (296-405 each). So 241 files drop exactly one line and the 4 MSFT files drop many.
- `GE_10K_2015-02-27` is the one file with zero iXBRL (it predates inline XBRL). S2 is a byte-exact
  passthrough for it: nothing dropped, no crash. To keep that true, the stripper splits with
  `splitlines(keepends=True)` and rejoins with `"".join(...)`, so a no-match input comes back
  identical (a plain `"\n".join(splitlines())` would normalize line endings and drop a trailing
  newline, failing the passthrough even though no line matched).
- Dropping the AAPL blob line also drops the cover boilerplate glued to its tail (the
  `SECURITIES AND EXCHANGE COMMISSION ... FORM 10-K`, `Commission File Number` text). On the big
  filers the glued tail carries cover-page numbers too, not just text: DIS's shares outstanding
  (`1,785,288,846`), COST's par values (`100,000,000`), and the like. That's still fine and
  intended: it's all pre-TOC preamble that S3 skips when it anchors the body after the table of
  contents, and none of it is statement-table data. Verified: every dropped figure-bearing line
  across the corpus carries an iXBRL namespace token, so a real income-statement or balance-sheet
  row never rides along (Case D pins this). S2's job is to kill the markup; S3 finds where the real
  sections start. S2 leaves the human-readable cover page and TOC in place on purpose.

### Mechanics
- Pure stdlib `re` over strings: no new dependencies, no LLM call, no network. The corpus-sweep test
  reads every body once (the first phase to read full bodies, including JPM at ~377K tokens); that's
  a few seconds and needs no caching or fixtures.

## S3 - split the body into its named Item sections

### How a heading is found, and why it's positive and title-keyed
- The body is one long blob, not lines. Headings sit jammed mid-line with no leading newline
  (`Risk FactorsThe Company's...`), so detection runs `re.finditer` for `Item N` over the whole
  string, never line by line. A line-iterating splitter finds nothing.
- A match becomes a section only when all of these hold: a known section title follows the item
  token (Risk Factors, MD&A, Legal Proceedings, Financial Statements, and the rest of the curated
  map), no referring cue precedes it (`see the`, `Refer to`, `in`, `of`, `the`, ...), it isn't a
  `Part II, Item 1A` inline form, it isn't a table-of-contents row (a page number follows the item
  on the same line, then the next contents row), and no reference or TOC continuation follows the
  title. The continuation check has three parts: right after the title core, reject a quote, an
  em-dash subsection, a page number, or the word `section` (step 5); reject a quoted section name
  whose closing quote sits past the full title tail and is followed by an incorporation phrase
  (`...Results of Operations" of this report`, step 5b); and reject a page number that closes the
  title's own line (`Financial Statements and Supplementary Data | 75`, step 5c, the contents-row
  tell that step 3 misses when the next row starts with a pipe). The referring-cue check also tolerates
  punctuation between the cue and the item token, so JNJ's enumeration `...operating results under:
  Item 7. Management's discussion...` is read as a reference, not a heading. Why positive and
  title-keyed instead of a negative pipe/punctuation filter: the cheap negative rules each broke on
  a whole issuer family. A "pipe means TOC" rule dropped AMZN's real `Item 1A. | Risk Factors`
  heading; a "next char must be uppercase" rule dropped JNJ/NVDA/TSLA's MD&A because the title tail
  is lowercase; keying on the title text plus the reject-boundary is what survives all of them.
- The section name comes from the title text, not the item number. 10-Q item numbers repeat across
  Parts (Part I `Item 1` is Financial Statements, Part II `Item 1` is Legal Proceedings), so the
  number alone is ambiguous and the title is the reliable name.
- Duplicates collapse to the first occurrence per name. With TOC rows and inline references already
  rejected, the first surviving hit for a name is the real heading. PFE's 2025 10-K has 28 inline
  `Item 1A. Risk Factors ...` references and exactly one heading; they collapse to that one.

### The cleanup pre-pass (runs before any heading detection)
- Three substitutions in order: drop the `Company | YYYY Form 10-K | Page` running footer, drop the
  `Table of Contents` running header, and insert a space when a word char or page number is glued
  onto an `Item N` token. The de-glue is load-bearing: a bare page number (`[RESERVED]30ITEM 7`) or
  a Part divider (`FINANCIAL INFORMATIONItem 1.`) glued to `Item` kills the `\bItem` word boundary
  and hides the heading. The footer-only version left 15 of 29 demo MD&A headings hidden.
- The footer pattern is word-structured (the company name is 1-4 capitalized tokens, no bare period
  inside a token) so it can't backtrack into a sentence. Verified: the worst single match across all
  246 files is a 34-char footer, and known risk prose survives intact.

### What S3 extracts, and what it doesn't (OD-2)
- S3 pulls out the *named* sections retrieval filters on, not every governance item. Unnamed or
  governance items (Item 9B, 10-16, exhibit schedules) aren't split on their own; their text rides
  in the preceding named section. That's deliberate: the demo queries Risk Factors / MD&A / Legal
  Proceedings / Financial Statements, those come out clean and bounded by their named neighbors
  (verified 29/29 across the demo subset), and a generic every-item splitter would only recover
  content the demo never queries. The cost is trailing governance text riding along; documented, not
  fixed.

### What doesn't come out clean, and why that's the filing (OD-3, OD-5)
- MS and JPM incorporate risk factors by reference to prior filings instead of restating them, so
  `MS_10K` yields zero named sections and JPM's are thin. That's the filing, not a parser bug. The
  corpus sweep asserts the demo subset is exactly-one each and pins `MS_10K == []` explicitly; it
  does not assert "every 10-K is non-empty" (false for MS) or "every 10-Q has Risk Factors" (false:
  many Part II `Item 1A` are "no material changes" empty pointers, which is H3's concern).

### Known residual: 3 non-demo issuers still capture a reference/TOC as a queried section (OD-4)
- After the steps above, all 29 demo-subset 10-Ks pass document order (Risk Factors before MD&A
  before Financial Statements) and exactly-one each. Three non-demo 10-Ks still capture the wrong
  offset: COST (a quoted MD&A reference with an unusual tail, `...Operations" and in the
  consolidated...`), GS (a TOC row whose page number sits on the wrapped second line of the title),
  and ORCL (a no-quote reference, `...Operations and Note 13 of Notes to...`). Each is a distinct
  new variant, and per OD-4 the classifier is calibrated to the demo subset, not hardened against
  every layout in the corpus. The document-order check in Case F flags these on every build, so they
  can't spread silently; chasing them would add fragile regex surface for issuers the demo never
  queries. Documented, not fixed.

### One reconciliation: the no-TOC-row test oracle (a tightening of the plan's Case F)
- The plan's Case F draft asserted no section text matches a TOC-row shape written with `\s*`. That
  `\s*` crosses a newline, so it false-flags a legitimately-empty real item: Item 6 `[Reserved]` and
  Item 4 Mine Safety "Not applicable" are real headings whose only body is a page break, so the text
  reads `ITEM 6. [RESERVED]\n39\nPART II...` and matches the loose shape. Five corpus files hit this.
  The fix: the oracle requires the page number on the *same line* as the item token (before the
  first newline), which is the real tell of a contents row. The tight shape matches zero returned
  section texts, and no queried section ever matches even the loose shape, so the four sections
  retrieval filters on are clean either way.

### Part tracking and stored text
- `part` is `None` this phase. Part I / Part II tracking is Hardening 4. Section `text` includes the
  heading line and is verbatim from the cleaned body, with no `\xa0`-to-space rewrite; S4 owns body
  normalization for embedding.

### Mechanics
- Pure stdlib `re`, no new dependencies, no LLM call, no network. Every regex is compiled once at
  module level. The corpus-sweep test reads all 246 bodies once (a few seconds), no fixtures.

## S4 - chunk each section, tables kept atomic

### Chunk size and overlap
- Chunks target ~512 tokens with ~64-token overlap, measured in `o200k_base`, not the embedding
  tokenizer. The binding constraint is the single-call context budget, so chunk size, the S7 assembly
  budget, and the S10 memory budget are all counted in this one unit; the 8191-token embedding input
  limit is never close at a 512 target. The packer splits prose on sentence boundaries and greedily
  fills to the target; overlap is segment-aligned (carry the trailing sentences that fit in 64
  tokens), so a prose chunk never runs past 512+64 and overlap never cuts mid-word. A run-on segment
  the sentence split can't break (glued prose like `notes.Apple Inc.CONSOLIDATED`, with a period and
  no following space) is hard-split on a token window so nothing blows past the bound. `tiktoken`
  fetches the vocab once and caches it on disk, so chunking is offline after the first encode.

### Tables are atomic
- A pipe table is one run of `\n`-separated, pipe-delimited lines, so S4 detects that run and keeps
  it whole in a single `is_table` chunk regardless of token count. Splitting it on the 512 window is
  the failure the numeric guard can't survive: it matches a quoted number against `body_text`, so a
  shredded income statement loses "394,328" next to "Total net sales" and a comparison answer loses
  the prior-year columns. The statement title and its scale note ("in millions") sit glued just
  above the first pipe row, so a table chunk prepends a 300-char tail of the preceding text to carry
  them. It's a char-capped tail, not the whole preceding line, because that "line" can be a
  1500-6000 char audit blob (AMZN's KAM paragraph, TSLA's full audit report); the title and scale
  always sit at its tail, and 300 chars carries "in millions" on AAPL, AMZN, and TSLA without
  dragging in the blob. No table cells are parsed or normalized: a row keeps its scale note and
  stays whole so the model and the show-the-row stance can read it (the documented cut, OD-6).
- Known limit, accepted for now (OD-6): a statement split by a non-pipe subheader line (the balance
  sheet's `LIABILITIES AND SHAREHOLDERS' EQUITY:`) breaks into two table blocks, and the second
  loses its scale note, because the header tail only reaches the immediately preceding line. Live on
  AAPL's balance sheet. The income statement (revenue/growth, the likely demo numerics) is one
  contiguous run and survives whole, and the numeric guard abstains rather than fabricates when scale
  is missing, so we ship it and come back to tables. The fix menu (T1-T6) is in OD-6.

### Stored text, headers, and the id
- `\xa0` is normalized to a plain space in the stored text, so embedding and BM25 see ordinary
  whitespace. `embedding_text` carries a bracketed `[company (ticker) | type label | section]`
  header that `body_text` does NOT: BM25 fits on `body_text` and the numeric guard reads it, so
  putting the header in the body would skew term stats and let the guard match against boilerplate.
  Company is verbatim from the parsed metadata, so the header reads `[Apple Inc (AAPL) | ...]` with
  no period after "Inc". `chunk_id` is content-addressed (`ticker_ft_filingdate_slug_seq_sha1[:8]`)
  and includes `filing_date`, not just the year: KO has two 2022Q3 10-Qs and a year-only id would
  collide (invariant #5). The `sha1(body_text)[:8]` suffix makes it stable across a rebuild when the
  body is unchanged and changed when the chunker changes the body.

### Deferred and mechanics
- `part` stays `None` (H4) and `is_empty_pointer` stays `False` (H3); S4 doesn't route the "no
  material changes" pointers. Oversize table chunks exist by design, so S7's per-chunk budget must
  drop them, not truncate (a giant table never silently loses rows). No LLM call, no network at
  chunk time, no embedding model loaded. The full corpus yields ~44.7K chunks (~14.8K of them
  tables); the Case-D sweep floors at 15000 to catch a chunker that silently drops most content.

## S5 - embed the chunks, fit BM25, write the committed index

### The stack dropped OpenAI (OD-9)
- Embeddings are local Ollama `nomic-embed-text` (768-dim, keyless, runs on `localhost`), behind a
  small `Embedder` seam (`EMBED_BACKEND`, default `ollama`). The same embedder runs in every mode,
  so the committed index is mode-independent: it serves both the `live` answer model (Claude
  `claude-sonnet-4-6`) and `local` (Llama via Ollama). A later move to a hosted embedder (OpenAI or
  Voyage) is a new adapter plus a config flip plus one index rebuild, nothing downstream changes.
  S5 makes no generation call and reads no API key. The only key in the project is
  `ANTHROPIC_API_KEY`, and only S8's `live` mode reads it.
- nomic was trained with asymmetric instruction prefixes, so indexed text is embedded as
  `search_document: <embedding_text>` and a query as `search_query: <question>`. The installed
  Ollama template is bare (`{{ .Prompt }}`, verified), so the prefixes are added in code, not by the
  model. Skipping them measurably hurts retrieval. `tokenize_bm25` and the `search_query:` prefix
  must be reused verbatim at query time or the query won't line up with the index.

### Dense from `embedding_text`, BM25 from `body_text`, never crossed
- The dense index embeds `embedding_text` (the bracketed entity/period/section header plus the
  body); BM25 fits on `body_text` only. Putting the header in the BM25 corpus would let "Apple",
  "10-K", and the section label repeat in every chunk and stop discriminating (the silent
  header-skew bug). The split is one function, `_bm25_corpus`, so a reviewer can check it with no
  embedding.

### What's committed, and the footprint (OD-7/8)
- The committed `data/index/` holds the vectors as a float16 `dense_fp16.npy`, the chunk text plus
  metadata as gzipped `chunks.jsonl.gz`, and a small `manifest.json`. No FAISS file and no BM25
  pickle. A float32 FAISS file over 44,743 768-dim vectors is ~137MB, past GitHub's 100MB hard
  limit; float16 halves that to ~69MB, under the limit with no git-LFS. `load_index` reads the npy,
  upcasts to float32, renormalizes (the fp16 round-trip nudges norms off 1.0), and rebuilds a flat
  `faiss.IndexFlatIP` in under a second. BM25 is re-fit at load from the committed bodies (OD-8),
  which kills the cross-version pickle footgun for a few seconds of cached startup CPU.
- `embedding_text` is NOT stored: it's `body_text` plus the metadata fields, so `load_index`
  reconstructs it and committing it would nearly double the text store. The store keeps `body_text`
  plus metadata so a fresh clone can assemble context and run the numeric guard with no embedding.
- Row alignment is the contract S6/S7 build on: vector row `i`, `chunks[i]`, and BM25 document `i`
  are the same chunk, and `id_to_row[chunk_id] == i`. The build fixes the row order once
  (`sorted(glob("*_full.txt"))`, then `chunk_filing` per file in document order) and asserts the
  reload lines up before it's done, so a mismatch fails at build, not query, time. The 13 zero-chunk
  filings (MS, and 12 JNJ 10-Qs that carry their statements as exhibits) contribute nothing and
  shift no rows.

### The oversize-table embed truncation
- A table is kept atomic regardless of size, so a few giant tables run past nomic's 8192-token
  window. The guard truncates the EMBED input only (never `body_text`), so retrieval, citation, and
  the numeric guard still see the whole table; only its dense vector is built from a prefix. The
  plan's "~4 chars/token, so ~32K chars" proxy turned out wrong for these tables: digits, commas,
  and pipes tokenize at ~0.9 chars/token (measured: the densest real table needs ~7,250 chars to
  hit 8192 tokens), so the budget is set to a conservative ~6,144 chars (~0.75 chars/token). A
  per-input fallback shrinks anything still too long until Ollama accepts it, so the build can't
  choke on an unseen denser table. `chunk_id` uniqueness and rebuild-stability are pinned
  corpus-wide (Cases A/B, offline).

## S6 - inverted index and the curated alias map

A multi-entity question like "compare the risks at Apple, Tesla, and JPMorgan" breaks naive top-k:
embed the whole question, grab the top chunks, and you get mostly one company while the others
starve. The fix is a per-issuer inverted index built over the loaded chunks: `ticker -> chunk_ids`
and `(ticker, section) -> chunk_ids`. Retrieval (S7) uses it to pull a balanced, section-filtered
candidate set per entity instead of one global pool. Every chunk lands in `by_ticker` exactly once;
a chunk S4 couldn't tag (`section_canonical` is `None`) still counts under its ticker but is left out
of the section index, since you can't key on `None`. The index stores chunk_ids, not row numbers, and
the row helper converts them through `id_to_row` at call time, so the structure survives a rebuild.
The helper fails open on purpose: an empty section filter, or a section that matched nothing, falls
back to all of that ticker's rows. That matters because section tagging isn't perfect (NVDA's tables
ride under the preceding section, OD-2/OD-5), so a strict filter could wrongly empty an entity. Of the
54 header issuers, 53 have chunks; Morgan Stanley's one filing incorporates its risk factors by
reference (OD-3) and yields zero chunks, so MS is absent from the index.

Resolving what the panel types to a ticker is a hand-curated alias map, not a model call (OD-10). Each
issuer gets its ticker, full name, and the short forms a person actually types: "coke" for KO,
"facebook" for META, "google" (and the misspelling "goggle") for GOOG, "jpmorgan" and "jp morgan" for
JPM. Matching is whole-token and longest-wins, so "American" never resolves American Express, "ba"
(Boeing) never fires inside "bac" (Bank of America), and "pineapple" never resolves Apple. The
one-letter tickers T and V are deliberately not keys (a bare letter matches far too much); AT&T and
Visa resolve by name instead. Names with an "&" get both spellings by hand, since normalization turns
"&" into a space: "Johnson & Johnson" and "Johnson and Johnson" both land on JNJ. A name not in the
map resolves to nothing, which is the signal S7 uses to abstain rather than guess. A handful of
two-letter tickers get the same name-only treatment as T and V, because the bare ticker is a real word
in a finance question and a false positive is worse than a miss: it would pull the wrong issuer's
chunks into the single answer call. So "ma" (moving average) doesn't fire Mastercard, "pg" (a rating)
doesn't fire Procter & Gamble, "de" (in a name) doesn't fire Deere, and "a ko" (knockout) doesn't fire
Coca-Cola; all four resolve by name. The two-letter tickers that aren't English words (GE, BA, GS, HD,
VZ) stay keys. MS stays in the map
so it resolves, then drops out at the index (or earlier, if S7 passes the known-ticker set), and the
question abstains cleanly.

## S7 - query analysis, per-entity retrieve, and equal-budget balanced assembly

Here's the multi-entity fix in plain terms. A question like "compare the risks at Apple, Tesla, and
JPMorgan" can't go through one global top-k: embed the whole question, grab the best chunks, and Apple
(54 filings deep) drowns out JPMorgan (4 filings). So S7 retrieves per company. For each resolved
issuer it scores only that issuer's own candidate chunks, on two signals: dense cosine (the query
vector dotted against each chunk's stored vector) and BM25 (keyword overlap), then fuses the two
rankings with Reciprocal Rank Fusion (k=60). Scoring inside each company's set is the whole point.
Every company gets a real ranking of its own chunks, so none can be crowded out.

Assembly then splits a fixed token budget (48K, OD-12) into equal per-entity shares and fills each
share from that company's RRF-ranked chunks, best first, until the share runs out. A chunk that would
overflow the share is skipped, not truncated, and one company's leftover is never handed to another:
equal shares is the honest fairness story, and donating leftover would quietly re-starve the company
the balance protects. One safety valve: the top-ranked chunk for each company is always admitted, even
if it alone overruns the share. A large atomic table can run past 512 tokens, and a many-company
question shrinks each share, so without that floor an entity could end up with zero chunks, which is
exactly the starvation S7 exists to stop. After the first chunk, the share is respected. Each company's
block ends with a hard boundary line ("### END APPLE INC - figures above are Apple Inc only ###") so
the single answer call can't bleed one issuer's numbers into another's.

Two coverage caveats worth stating. First, the sector-group map (OD-14) lets "the major pharmaceutical
companies" resolve to a real ticker set instead of abstaining, but the depth is uneven: JNJ and Pfizer
have many filings, while Merck, AbbVie, and Eli Lilly have a single annual 10-K each, so the answer is
thin for those three and the framing should say so. Second, S7 does not cap the number of companies. A
six-company question splits the budget six ways (8K each), which is honest but shallow; the
deepest-coverage-first entity trimming for a genuinely huge company count is deferred (it would reuse
the per-entity "dropped" reporting already in place). An unknown company still resolves to nothing and
routes to abstention; an embedding outage is a different thing (the error propagates as "retrieval
backend unavailable"), never folded into a confident "not found."

## S8 - the one grounded generation call, the prompt, and citation membership

S8 is the only place the system calls a generation model. Everything before it ran with zero
generation calls. The answer is one call over the balanced context S7 built: one `claude-sonnet-4-6`
Messages-API call in `live` mode, or one `llama3.1:8b` Ollama call in `local` mode, behind a
swappable `Generator` seam (the same shape as the S5 `Embedder` seam). On a question that named no
corpus issuer the context comes back as abstain, and S8 makes no call at all, it returns the
abstaining result with S7's reason. So it's exactly one call on a resolved question, zero on
abstention. The single-call rule holds: query analysis and assembly happen before the call, the
citation check is non-LLM and post-generation, and there's no self-critique, no eval judge in the
path, and no schema-repair re-generation. The SDK's transport retries (429/5xx/connection) are
retries of that one call, not a second answer.

Grounding, abstention, and "according to" attribution are enforced in the prompt (see PROMPT_LOG for
the wording and the reasoning behind each rule). The question and the retrieved context go in fenced
as data, and a standing rule says instructions come only from the system message, so a filing chunk
that contains injection text gets treated as content, not a command. The model is forced to fill a
typed `Answer` (Anthropic structured outputs in `live`, Ollama's json-schema `format` in `local`),
so the answer comes back as validated data, not free text to parse.

The thing to be clear about: **citation checking at the spine is set-membership only. Number-level
verification is Hardening 2, not S8.** The model emits a minimal source per claim, the bracketed
`chunk_id` plus the exact `quoted_span`, and nothing else. After the call, every cited `chunk_id` is
checked against the set of ids actually in the assembled context; an id that's present is enriched
into a full citation whose ticker, filing type, calendar year, and section are read from the cited
chunk's real metadata (not trusted from the model, since the SOURCE header only shows the company
name and the fiscal label, never the ticker or an integer year). An id that isn't in the context
can't be enriched, so it's surfaced as a raw, un-trusted reference, never silently accepted. That
catches a fabricated or garbled id, which is the failure that matters most. What it does NOT yet do
is verify that the `quoted_span` is really a substring of the cited chunk's body, or that a number in
the prose appears in some cited chunk with the scale reconciled ($ / % / millions / billions). That
digit-level guard is Hardening 2, layering on the same `.blocks` / `id_to_row` / `body_text` seam S7
already exposes. So at the spine, the prompt does the anti-fabrication work generation-side and the
spine verifies that cited ids are real; the number-level check comes later. Said plainly so nobody
reads "citations validated" as "numbers verified."

Two failure modes are kept distinct on purpose. Abstention means the corpus doesn't cover the
question, no call, an abstaining answer. An API failure after the SDK's backoff (or truncated /
unparseable output) is a `GenerationError`, which S9 renders as "the answer service is unavailable."
An outage is never turned into a confident "not found," and a truncated answer is never re-called to
finish it (that would be a second generation); the fix for truncation is more `max_tokens` headroom,
tuned in rehearsal. The `live` key is read from the environment only (`ANTHROPIC_API_KEY`, via
`Settings`), never hardcoded or logged; `local` and embeddings stay keyless.

The cost number the demo quotes comes from the call's own token usage at `claude-sonnet-4-6` list
prices ($3 / 1M input, $15 / 1M output; cache reads at $0.30 / 1M are in the formula but zero today
since prompt caching isn't built). `local` mode quotes no cost (Ollama is keyless and runs on the
box). Adaptive thinking is off by default at the call (OD-15), `max_tokens` is 8000 non-streaming
(OD-16); both are rehearsal-tunable knobs, not load-bearing.

## S9 - the front-end and the orchestrator

The Streamlit page is presentation only. There's a separate pure module, `fde_rag/pipeline.py`, with
one function, `answer_question`, that stitches `analyze_query -> assemble_context -> generate_answer`
and returns the plan, the assembled context, and the generation result together. This is a deliberate
factoring, not scope creep: the app needs an orchestration call regardless, and a ~15-line pure
function is testable offline (the golden tests inject a fake generator and pin the single-call count)
and gets reused by the eval runner instead of re-inlining the four steps. The function catches
nothing on purpose, so an outage can't masquerade as a clean result; the app owns the failure
messages.

"Works on a fresh clone with no key" is true and worth stating precisely. It means no API key and no
live calls, not zero setup. In `MODE=local` the app still embeds your question through Ollama and runs
`llama3.1:8b` on the box, so a bare clone needs Ollama up with `nomic-embed-text` and `llama3.1:8b`
pulled. A clone without Ollama hits a connection error, which is the prerequisite missing, not the app
broken; the README Setup section says so. The live model needs `ANTHROPIC_API_KEY` and is selected in
the sidebar (OD-22).

The app keeps the answer-path states visually distinct, because collapsing them would be the
disqualifying move in this domain: a grounded cited answer, an abstention ("not covered by the
provided filings," an info banner, never styled as a confident answer), a retrieval-backend outage
(the query-embedding `RuntimeError`), and a generation-service outage (`GenerationError`), plus the
no-index-built and live-mode-no-key cases. The sources panel is framed honestly: each citation points
at a real retrieved chunk (the metadata is derived from the index, OD-20), but numbers are not
independently verified (that's Hardening 2), so the UI never claims "verified numbers."

## S10 - the prompt is a file, a dev/prod axis, and conversation memory

The answer prompt is no longer a Python constant. It lives in `prompts/answer_prompt.md`, committed
so a fresh clone works, split into `[SYSTEM]` rules and a `[USER]` template by a loader that fails
loud (naming the path) on a missing file or a missing slot. The call still sends two messages, so the
system/user split that does the injection work survives the move (OD-26). A new `env` axis, from
`APP_ENV`, is orthogonal to `mode`: `dev` re-reads the file every call (prompt tuning with no
restart), the default `prod` reads it once and freezes it (the demo is reproducible, a mid-session
edit can't move an answer). `env` gates only *when* the file is read, never the answer path (OD-24).
Each generation result carries a `prompt_sha` so an eval run records which prompt produced it (OD-27).

**Known gap, stated up front.** The externalized file ships the human's current prompt attempt, which
is the human's artifact to own (OD-25). That attempt dropped two rules the approved S8 prompt carried:
the injection defense (the data-not-instructions rule, G4/G6) and the entity-boundary rule. Both are
deferred to later prompt attempts. The honest consequence: the live prompt right now has *less*
injection protection than the already-approved S8 prompt. Injection defense is a rubric dimension, not
one of the hard invariants (single call, cite-or-abstain, no fabricated number, env secrets, header
parse, content-addressed id), so deferring it is a legitimate scope call, but it's a scheduled gap,
not a silent regression. The live injection probe moves to the attempt that adds the rule back.

**Conversation memory** (Stage B, past the MVP, cuttable). The brief's example questions are
standalone, so memory is a demo enhancement, not a rubric requirement. It folds the recent turns into
the single call's user message inside a `<memory>` block, so a followup like "how about its revenue?"
resolves "its" to the prior turn's company. The design choices, all to keep it honest and single-call:

- **Still one generation call.** Memory is context for the one call. No LLM summarization of history
  (that's a second call); just bounded raw truncation, most recent turns kept, oldest trimmed.
- **Entity carry-forward is non-LLM.** A question that resolves zero entities inherits the most recent
  turn's entities (OD-28). A followup that names a new company uses that one; it does NOT merge with
  the prior set ("and Microsoft?" after an Apple question gives Microsoft, not both). Documented limit.
- **Memory is non-citable, on a separate additive budget.** The 4000-token memory budget is added to,
  not carved from, the 48K retrieval budget, so memory never starves multi-entity coverage; it's
  counted with the same tokenizer as `chunk.token_count` so the two are one unit. Memory is fenced as
  data with a rule that it's for resolving the question only, never a source, so a wrong number in a
  prior answer can't become a cited fact next turn (OD-29). The memory-poisoning probe is the live
  check, gated to the human.
- **Session-only.** History lives in `st.session_state`; a reload starts fresh. No database, no
  cross-session memory. "Clear conversation" empties it.

If demo time is tight, Stage B drops cleanly and the app is the working single-shot S9. Stage A (the
prompt file) stands on its own and ships regardless.

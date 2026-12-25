# Project Findings

Consolidated findings for the Hindi/English RAG app. Each result is tagged with its
**provenance** so every number is traceable:

- 🟢 **Repo-verified** — reproducible today from code + saved results in this repository.
- 🟣 **Cloud session** — measured in a separate cloud work session; the code is not yet
  ported into this repo. *Action: port the script/results back to make it reproducible here.*
- ⚪ **Hypothesis** — believed/expected, not yet measured.

Last updated: 2026-12-17.

- 🟢 **Repo-verified (2026-10-19, superseded by §69):** Single-user mode skips application sign-in and treats every request as the local administrator. The production Compose file publishes ports 80/443, so deployment ingress must be restricted at the VM firewall/security group.

- 🟣 **Cloud session (2026-09-16):** The Swadhyay Sadan course page exposed 342 book entries in 12 folders; 59 filename labels were visually truncated with ellipses and should be verified before download.
- 🟢 **Repo-verified (2026-09-16):** `AuthGate` rendered Firebase auth errors as a third item in the sign-in tray's single flex row, allowing long errors to compete horizontally with the Sign in button. The new error state moves the message to a full-width second row; frontend lint and production build both pass.
- 🟢 **Repo-verified (2026-09-16):** The resizable library panel could grow beyond the app grid's fixed 280px first track, leaving an oversized panel over the conversation workspace after reopening. The grid now follows the live library width, and the 480px wide-screen collapse/expand cycle was verified in the browser.
- 🟢 **Repo-verified (2026-09-16):** The fixed bottom-right auth tray could compete with the composer and notifications, especially when a signed-in user's email widened the control. Auth actions now render in the sticky conversation header and wrap to their own row at mobile widths; desktop placement and frontend lint/build were verified.
- 🟢 **Repo-verified (2026-09-16):** Folder uploads already preserved `webkitRelativePath`, but the browser discarded every path deeper than one folder before upload. The picker now sends all supported files recursively; frontend lint/build and the four existing recursive ingestion tests pass.

Section numbers repeat (two §20s; §7–§14 appear both in the block below and in the main
body). They are left as-is so existing references stay valid; cite a section by number and title.

---

## 12. Google Cloud VM deployment

- 🟢 **Cloud session (2026-09-01):** `gyaan-sarthi` is running on an
  `e2-medium` VM in `asia-south1-a` at `8.234.120.96`. Caddy obtained valid
  Let's Encrypt certificates for both DuckDNS hostnames, and the public API
  returned `total_chunks: 21499` after the ChromaDB/data transfer.

- 🟢 **Cloud session (2026-09-01):** Before the privacy hardening, anonymous
  `/health` exposed the shared document inventory and internal ChromaDB path.

---

## 11. Google Cloud deployment boundary

- 🟢 **Repo-verified (2026-08-31):** The current runtime stores approximately
  1.4 GB in local ChromaDB/data directories and uses SQLite for conversations.
  A Compute Engine VM with persistent disk preserves this design; Cloud Run's
  writable filesystem is disposable, so Cloud Run requires a datastore/storage
  migration before it can safely host this workload.

---

## 10. Shared-corpus ownership boundary

- 🟢 **Repo-verified (2026-08-31):** The live Chroma collection contained 21,499
  chunks with no `owner_id`, so authenticated UID-filtered retrieval could not see
  the pre-authentication corpus. All 21,499 rows are now labeled
  `__shared_corpus__`; guests and signed-in users retrieve only that owner, while
  conversation persistence remains Firebase-UID scoped. Chroma rejected the first
  21,499-row metadata update because its maximum batch was 5,461, so ownership
  migration is now bounded to 5,000 rows per update.

---

## 9. Development session persistence

- 🟢 **Repo-verified (2026-08-31):** Local Google login appeared successful because
  `AuthGate` immediately stored the `/auth/session` response in React state, even when
  the browser could not reuse the session cookie after refresh. The development setup
  combined a `Secure` cookie over HTTP with `localhost` frontend and `127.0.0.1` API
  hostnames. The unified launcher now uses a non-Secure cookie only in development and
  one `localhost` site for both ports; production retains Secure-by-default cookies.

---

## 10. Firebase Email/Password sign-in gap

- 🟢 **Repo- and deployment-verified (2026-09-01):** Firebase Email/Password may be
  enabled in the Firebase console, but the deployed interface only invokes
  `GoogleAuthProvider`, and the API rejects every Firebase provider except `google.com`.
  Email/Password users therefore cannot create an application session.

---

## 11. VM Firebase Admin credential scope

- 🟢 **Deployment-verified (2026-09-01):** The production VM's attached Compute
  service account lacked the `cloud-platform` OAuth scope while completed Google
  sign-ins received 401 at `/auth/session`. The scope was corrected and both public
  frontend and API health checks recovered; a real sign-in retry remains required.

---

## 12. VM OS Login and IAP hardening

- 🟢 **Deployment-verified (2026-09-01):** `gyaan-sarthi` now uses VM-level OS
  Login without 2FA. SSH is allowed from IAP only (priority 900), while a VM-tagged
  deny rule blocks public SSH and RDP (priority 1000); HTTPS remains healthy.
  The GitHub deployer has project Viewer, IAP Tunnel User, OS Admin Login, and
  Service Account User only on the VM's attached Compute service account.

---

## 13. OS Login 2FA challenge completion

- 🟢 **Deployment-verified (2026-09-01):** IAM and IAP policy checks succeed for
  `b22cs026@gmail.com`. OS Login offers a ready security-key OTP and proposed
  `AUTHZEN` (Google phone prompt); the reported failures end after selecting the
  alternate challenge while it remains pending, before a response is recorded.

---

## 14. OS Login 2FA removal

- 🟢 **Deployment-verified (2026-09-01):** The instance-level
  `enable-oslogin-2fa` metadata key was removed at the user's request. OS Login,
  IAP-only SSH, and the public SSH/RDP deny remain active; non-2FA IAP SSH was
  verified successfully.

---

## 8. Production identity boundary

- 🟢 **Repo-verified (2026-08-31):** The API verifies Firebase ID tokens against
  `FIREBASE_PROJECT_ID`, and the browser independently initializes Firebase from
  `NEXT_PUBLIC_FIREBASE_*`. These values must name the same project. Changing the
  Firebase/GCP project establishes a new UID namespace, so existing private-library
  ownership cannot be carried across through configuration alone.

---

## 7. Citation rendering contract

- 🟢 **Repo-verified (2026-08-30):** Citation rendering depends on an exact
  delimiter contract between `rag_engine.SYSTEM_PROMPT` and
  `frontend/app/answer-markdown.tsx`. The renderer converts `⟦source, locator⟧` and
  legacy `[[source, locator]]` forms into numbered source buttons only when the source
  name and locator also match a returned source. The renderer now also recovers a
  single-bracket `[source, locator]` form only after that exact source-and-locator match;
  unrelated bracketed prose remains literal. The focused static-render check covers all
  three wrappers, including the single-bracket delimiter drift seen in a saved answer.
- 🟢 **Repo-verified (2026-10-24):** PDF passage labels use
  `filename · पृष्ठ N / Page N`. The citation parser accepts comma, period, or middle-dot
  separators between source and locator, so these labels can render as source buttons
  while existing comma-form citations remain supported.

---

## Codex tooling

- ⚪ **Hypothesis (2026-08-27):** The Codex TUI bootstrap error `thread/resume failed …
  already has an active writer (code -32600)` indicates that a second client/process tried
  to resume a thread currently owned for writing by another live or stale session. The
  exact trigger and recovery procedure are not documented in the official OpenAI docs.

---

## 1. Retrieval quality

### 🟢 Repo-verified (Gemini retriever)
Source: `evaluate.py` + `evaluation/results_baseline.json`. Dataset: **20 questions**
(all from CIL, bilingual `cil-01-en … cil-20-hi`), `top_k = 15`.

| Metric | Value |
|---|---|
| Retrieval hit rate | **1.0 (100%)** |
| Mean Reciprocal Rank | **0.8042** |
| Avg retrieval latency | 0.603 s |

Note: `evaluate.py` computes **hit-rate**, **MRR** and (since `b077950`) **source
precision** over one retriever (`retriever.retrieve()` = Gemini embeddings). It does
**not** compute Hit@1/@3/@5, does **not** record per-chunk `distance`, and does **not**
compare retrievers. The `results_k1 … k15` files are a **top-k sweep of the same Gemini
retriever**, not a retriever comparison.

⚠️ **These numbers are superseded.** They were measured against an index later shown to
be corrupt (see §6.1) and at `top_k = 15` while the app ships `TOP_K = 5`. Treat them as
historical until re-run against a clean corpus. Note also that `evaluate.py --top-k`
defaults to a hardcoded `5` and does *not* read `config.TOP_K`, so the harness and the
app can silently disagree.

### 🟣 Cloud session (retriever comparison — code not yet in this repo)
Measured on a larger eval set (~100 queries) in a separate cloud session:

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| Local MiniLM | 30% | 46% | 59% | 0.399 |
| Gemini embedding | 91% | 100% | 100% | 0.950 |

Gemini handled Hindi, English, paraphrasing and OCR noise far better than MiniLM.
*To reproduce here: port the MiniLM retriever + the Hit@k evaluator and the ~100-query set.*

---

## 2. Reranking

### 🟣 Cloud session (MiniLM → local BGE reranker — code not yet in this repo)

| Pipeline | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| MiniLM only | 30% | 46% | 59% | 0.399 |
| MiniLM + BGE reranker | 65% | 76% | 77% | 0.704 |

- BGE substantially reorders MiniLM candidates, but **cannot recover an answer MiniLM never
  retrieved** (it only re-scores the candidate set).
- CPU reranking ≈ **4 s/query** — expensive.
- The reranker reads the raw *(query, chunk)* text together; it does **not** reuse the
  Gemini/MiniLM vectors.
- Because Gemini retrieval already has high Hit@1, **reranking stays optional** (accuracy-over-
  latency toggle).

---

### 🟢 Repo-verified (query latency audit, 2026-08-27)

- `retrieve_context()` rebuilds the source catalog on every question via
  `get_stats()`, which fetches and aggregates metadata for every indexed chunk.
  This happens even when query rewriting is disabled. The `query_planning_s`
  timer includes this scan, so it does not isolate planner model latency.
- Query planning, embedding/vector search, optional Gemini reranking, and answer
  generation run sequentially. `vector_retrieval_s` combines embedding network
  time with local Chroma work; `reranking_s` also includes rank fusion.
- The frontend waits for the complete `/ask` response before displaying answer
  text. Engine `total_s` excludes subsequent conversation persistence and browser
  delivery, so it is not a measurement of the full user-visible wait.
- ⚪ **Hypothesis:** catalog caching and streaming could reduce repeated local
  work and time to first visible answer respectively. No speedup or dominant
  bottleneck has been measured for the current multi-query pipeline.

---

## 3. TF-IDF (local lexical fallback) — 🟣 Cloud session
- Word TF-IDF works when query and document share literal words.
- Character TF-IDF (3–5 char n-grams) is more tolerant of spelling / OCR errors.
- Word + char combined = a useful **offline** fallback, but semantically weaker than Gemini.

---

## 4. OCR & ingestion

### 🟢 Repo-verified
- **Cross-route identity (2026-08-27):** folder ingestion supplied an absolute
  path as `document_key`, while direct ingestion hashed the displayed filename.
  Deterministic chunk IDs therefore did not prevent copies across routes.
  `test_document_identity.py` verifies content-based identity in temporary Chroma
  databases for PDF/TXT/MD in both upload orders, including renamed copies,
  distinct same-name documents, partial retries, and legacy citation-ID preservation.
  These tests do not constitute cleanup of pre-existing duplicates in the live index.
- **OCR cache collision (2026-08-27):** same-name files can share size and mtime
  yet contain different bytes. The new regression fixture reproduces those
  conditions; a file-content fingerprint now prevents their OCR cache reuse.
- **Resolved 2026-08-27:** the interactive CLI banner advertised the removed EasyOCR
  integration. It now describes Gemini-powered retrieval and adaptive text-layer/OCR
  routing without hardcoding one of the configurable OCR backends (Google Vision,
  Tesseract, or Gemini).
- **Per-page routing is now wired into `ocr_engine.py`**: each page's text layer goes through
  `text_quality.choose_method()` → `direct` (trust layer) or `ocr` (rasterize + Tesseract).
  No more OCR-ing clean digital pages. CIL now reads `COAL INDIA LIMITED` (was `Coall IIndia`).
  Verified: CIL 15/15 direct (OCR model never loads); Dharma-Sastra 0/638 direct (pure scan).
- **OCR engine is now Tesseract** (`pytesseract`, `lang="eng+hin+san"`), replacing EasyOCR.
  On Dharma-Sastra (old English scan), Tesseract beat EasyOCR on `engword%` on all 3 sampled
  pages: 56.7→65.1, 71.2→75.2, 77.9→84.6. Common English words much cleaner; residual errors
  concentrate on IAST-diacritic Sanskrit names. See `OCR_NOTES.md`.
- `text_quality.py` routes per page using deva% / latin% / junk% / real-word%. Validated on
  CIL, essence, 027 (legacy-font gibberish caught), bhagya (scanned), Dharma-Sastra (pure scan).
- **Language-agnostic corrupt-layer defense wired** (`ocr_engine._verify_text_layer`): OCR a few
  `direct` pages and compare to the text layer (difflib similarity). Manusmriti's broken Unicode
  layer (median 0.02) is caught and forced to OCR; clean layers (CIL 0.93, essence 0.999) stay
  `direct`. Threshold 0.4. Catches corrupt layers `deva%`/`junk%`/`engword%` cannot.

### 🟣 Cloud session
- Tesseract ≈ **5× faster** than EasyOCR per page (directionally consistent with repo runs:
  no 100MB model preload, visibly faster — not yet rigorously timed here).

### ⚪ Hypothesis / conventions to keep
- ✅ *Done 2026-08-22 (§6.4):* preserve **page number, source filename, extraction method,
  chunk id** as metadata — plus `source_type`, `document_id` and `content_hash`.
- Character-based chunks with overlap are resilient to imperfect OCR — but see §6.2:
  overlap needs a **ceiling** as well as a floor, or it degenerates into duplicates.
- ~~Deterministic **SHA-256 chunk ids** prevent duplicate ingestion.~~ **Corrected by
  §6.1.** Determinism alone is not sufficient and was actively harmful here: the ids were
  MD5, derived from the chunk *text*, and omitted the source. Re-extracting a page changed
  the text, changed the id, and therefore *added* a duplicate rather than replacing it.
  Ids must be derived from **document identity + position**, and writes must use `upsert`.

---

## 5. Model & pipeline decisions

```text
PDF → OCR/route → cleaning → chunking → Gemini embeddings → ChromaDB
Query → Gemini embedding → top-k chunks → optional BGE rerank → answer + page citations
```

- **Primary embedding:** Gemini.
- **Local fallback:** word + char TF-IDF, or MiniLM.
- **Reranker:** BGE, enabled only when accuracy > latency.
- **EmbeddingGemma:** deprioritized (official model gated; Gemini already strong).

---

## 6. Indexing integrity & chunking (2026-08-22)

### 6.1 🟢 The index held two code generations of the same pages (keystone finding)
`CIL.pdf` had **61 of 91 chunks containing a literal `\n`** — impossible under the current
`_split_units`, which runs `re.sub(r'\s+', ' ', sent)` on every unit before joining. So
those chunks were written by an **older indexer**. `Bhagya` (indexed later) had 0/30.
Per-page breakdown: **13 of 15 CIL pages carried chunks from both generations**. The
corpus contained both `Coall` / `CMAHARATNA` (pre-routing EasyOCR garbling) *and*
`COAL INDIA LIMITED` (clean post-routing text) — the same content at two extraction
qualities, competing for the same top-k slots.

**Root cause:** `chunk_id` was `md5(f"p{page}_c{i}_{chunk[:50]}")` — derived from the
chunk **text** and omitting the source. Improving extraction changed the text, which
changed the id, so Chroma **added** new chunks and kept the old ones. Nothing replaced
anything. This also explains the earlier "✅ Indexed 30 chunks!" that left the total at
121: identical text → identical ids → silent no-op.

**Fixed:** ids are now `{document_id}_p{page:04d}_c{index:03d}` (document + position, not
text) and writes use `upsert`. The database was reset on 2026-08-22.

### 6.2 🟢 Chunk overlap had a floor but no ceiling
`CHUNK_OVERLAP` was enforced as "carry whole trailing sentences until ≥ 100 chars" with no
upper bound, so **one long trailing sentence satisfied the floor on the first carry-back
and was copied whole**. Measured on varied prose with a 760-char trailing sentence:

| | before | after |
|---|---|---|
| worst neighbour overlap | **95%** | **23.8%** |
| fully-nested chunk pairs | yes | 0 |
| duplicate `content_hash` | — | 0 |

**Why it mattered:** two near-identical chunks embed to near-identical vectors, score
almost the same, and occupy **two of five top-k slots with one idea** — silently halving
effective `TOP_K`.

**Fixed:** `MAX_CHUNK_OVERLAP = 250`, checked *before* accepting each sentence; the
ceiling wins over the floor. Carry-back skips the first unit so consecutive chunks can
never be fully nested. Confirmed on real OCR data (`bhagya` p6: 115 and 113 chars carried,
inside the 100–250 band).

**Method note:** the first verification pass produced a false positive — the synthetic
text repeated one identical sentence, so every chunk was trivially a substring of another.
Containment checks need *distinct* content to mean anything.

### 6.3 🟢 The indexer's rate-limit pacing never executed
`index_document` pre-slices into batches of 20 and then calls
`_embed_texts(batch, batch_size=len(batch))`, so `_embed_texts`'s internal loop always
runs exactly one iteration and its guard `if i + batch_size < len(texts)` is never true.
Measured sleeps: **0 at every corpus size** (20/45/91/200 chunks). The 30-second 429 retry
still works; the proactive 1 s spacing does not.
`retriever.retrieve` has no batching, pacing *or* retry — one unpaced call per query,
which is why a 20-question `evaluate.py` run trips a burst-rate quota while indexing the
same corpus succeeds. The limit hit is requests-per-minute, not volume.

**Confirmed in production 2026-08-24, then fixed.** Indexing `essence-of-hinduism.pdf`
(566 chunks, 29 batches) died with an uncaught
`429 RESOURCE_EXHAUSTED … online_prediction_requests_per_base_model`. Two separate
defects, not one:
1. The pacing sleep never ran (double-batching, above).
2. The single retry was **not itself inside a `try`**, so a second 429 escaped as a raw
   traceback and abandoned the document. One fixed 30 s wait cannot reliably clear a
   per-minute window that has already been saturated.

Fix: `_embed_batch()` retries with exponential backoff (10 → 20 → 40 → 80 s,
`EMBED_MAX_ATTEMPTS=5`) and raises a clear RuntimeError if still exhausted;
`_embed_texts()` now receives the full list and does its own batching, so
`EMBED_BATCH_DELAY_S` genuinely fires between batches. Non-quota errors are re-raised
immediately rather than retried. Verified with a fake client: pacing sleeps now equal
batches−1 at every size (20→0, 45→2, 91→4, 200→9, 1459→72), backoff doubles, a transient
429 recovers, and a `ValueError` raises without retrying.

**Cost of the pacing:** 72 s across the entire 1877-page corpus — negligible against one
429 that discards a whole document's embeddings.

**Method note:** the first verification reported exactly 2× the expected sleeps. The cause
was a leftover `time.sleep(1)` from the original implementation sitting directly below the
new pacing block — the edit added the fix without removing what it replaced. Found by
patching `time.sleep` with a stack-capturing stub and printing call sites, which named
both lines immediately. Counting an effect is not the same as knowing what produced it.

### 6.4 🟢 Chunk metadata rebuilt
Was `{page, source}`. Now: `source_type`, `document_id`, `source_name`, `page_number`,
`chunk_index`, `extraction_method`, `content_hash`. `extraction_method` was **already
returned per page by `ocr_engine` and silently discarded** — so until now there was no way
to ask whether retrieval failures concentrate in OCR'd pages versus text-layer pages.
`document_id` hashes the **casefolded** name, which neutralises the macOS
case-insensitivity bug (`bhagya-…` typed, `Bhagya-…` stored, two documents from one file).

### 6.5 🟢 The evaluation set cannot measure what we most need to measure
All 20 questions in `evaluation/questions.json` expect `CIL.pdf`, and CIL was ~75% of the
indexed corpus (91/121 chunks). `source_precision` therefore scored ~1.00 for **structural
reasons** — the majority document wins by default. The set contains **no negative
questions** (no answer in the corpus), so it also cannot detect that retrieval returns
`TOP_K` chunks whether or not any are relevant. *The dataset, not the metric, is the
bottleneck.*

### 6.6 🟢 Generation-side contamination: the prompt omits the source
`rag_engine` builds context as `[पृष्ठ {page} / Page {page}]:\n{text}` — page only, **no
source name**, in both `ask` and `ask_with_sources`. With several books indexed the model
receives five "Page N" blocks from different documents with no way to attribute them,
while rule 4 instructs it to cite page numbers. Citations are therefore ambiguous across
books, and facts from unrelated documents can be blended as one source. The console
*display* was fixed in `b077950`; the **prompt** was not.

**Fixed 2026-08-22.** Context lines are now `[{source} · पृष्ठ {page} / Page {page}]`,
built by a single `_build_user_message()` shared by both callers — the duplication was
what let the two paths drift apart in the first place. Also in the same pass: `ask` now
**raises** instead of returning failures as answer text (it previously caught bare
`Exception` and returned `"❌ Error generating answer: …"`, which the evaluation harness
would have scored as a real answer, and which gave the two sibling functions opposite
error contracts); `response.text` is checked for None/empty via `_answer_text()`, since a
safety block or early stop otherwise propagates `None` as an answer; and the dead
`ask_simple()` plus unused `Panel`/`Markdown` imports were removed. The two CLI call sites
in `app.py` now render a raised error as a message — `cmd_chat` continues the session and
skips the failed turn rather than writing it into `chat_history`.

**Correction to an earlier note in this session:** `chat_history` is *not* unbounded.
`app.py` trims it to the last 6 messages and stores only the bare question/answer text,
not the ~4 KB context block. The context is rebuilt fresh each turn.

### 6.7 🟢 OCR interleaves page artwork into prose
`bhagya-bada-ya-karm.pdf` p6, seen in the new `inspect` viewer: structurally intact Hindi
with garbage spliced **inside** sentences — `ऐसी घटनाएं हो जाती हैं KS जिनसे…`,
`कई बार ऐसा भी ॥ (6 "1 Lhe कि…`. Almost certainly decorative illustrations being read as
text. This is not edge noise that could be trimmed; it sits inside the text that gets
embedded, degrading every vector on the page — and it is invisible to hit-rate/MRR.

### 6.8 🟢 Answer-language mismatch is a weak-instruction problem, not a bug
English questions were answered in Hindi. Three compounding causes: the system prompt's
**first line** (strongest position) said "Hindi textbooks"; the language rule was #3 of 7;
and Hindi answers re-entered `chat_history`, reinforcing themselves. Diagnostic tell: the
answer language *flipped* between two same-language turns — a hard rule never flips.
Rule ordering has since been changed so the language rule is #1. ⚪ Untested whether that
alone is sufficient; flipping the opening line's language would likely invert the bug
rather than remove it.

### 6.9 ⚪ No relevance threshold / abstain path
`retrieve()` always returns `TOP_K` regardless of distance, and nothing inspects
`distance`. There is no "I don't know" path. Intended approach is to calibrate a distance
cutoff the way `text_quality.py` calibrated `engword%`/`junk%` — find the gap between
clusters — **but it is not yet known that a gap exists**, because `evaluate.py` does not
persist `distance` into its result rows. Instrument first, look at the distributions, and
only then choose the mechanism; if they overlap, prompt-side abstention is the right tool
instead.

### 6.10 Tooling added
`python app.py inspect [source]` — chunk viewer: picks from indexed documents, prints each
chunk with page, index, length, extraction method and content hash, and **highlights the
region carried over from the previous chunk**. Built because 6.1 went undetected for weeks
purely because nothing rendered the stored text.

## 7. OCR backend benchmarking (2026-08-22)

### 7.1 🟢 Local Tesseract baseline
`benchmark_ocr.py`, `bhagya-bada-ya-karm.pdf` (12 pages, fully scanned), 300 DPI, M-series
Mac. Saved to `evaluation/ocr_bench_tesseract.json`.

| Metric | Value |
|---|---|
| Wall total | **32.8 s** for 12 pages |
| OCR | 28.3 s (**86.4%**) |
| Rasterization | 4.4 s (13.6%) |
| Median OCR / page | 2.57 s |
| Avg page | 7.11 MP, **4.0 MB PNG** |

### 7.2 🟢 The page image size, not the compute, is the constraint on a hosted OCR API
At 300 DPI a page renders to **~4 MB of PNG**. Sending 12 pages to a hosted API means
uploading ~48 MB. At a 10 Mbps uplink that is ≈38 s of upload alone — **longer than the
entire local run (32.8 s)**. Any "move OCR to the cloud for speed" argument has to clear
that bar first, and neither compute location changes it. Implications before deploying
anything: send JPEG rather than PNG, or hand the API the PDF directly and skip local
rasterization entirely. Choosing the transport matters more here than choosing the host.

### 7.3 🟢 Tesseract time tracks text density, not pixel count
Every page is ~7 MP, but OCR time ranges **0.59 s → 3.38 s**, correlating with character
count (83 chars → 2032 chars), not with page area. Rasterization is the pixel-bound half
and is roughly constant. Consequence: per-page timings cannot be extrapolated across
documents of different text density, so a benchmark must state which document it used.

### 7.4 🟢 Local Tesseract has no cold-start penalty
Page 1 (2.21 s) was *faster* than the median (2.96 s) — it is a sparse cover page.
`pytesseract` shells out to the binary with no model preload, unlike EasyOCR's ~100 MB
load. This matters for the comparison: a scale-to-zero Cloud Run service **would** pay
container start-up, so cold and warm requests must be reported separately rather than
averaged.

### 7.5 ⚪ Not yet measured
Cloud Vision `DOCUMENT_TEXT_DETECTION` and Tesseract-on-Cloud-Run. Both need APIs enabled
on the GCP project (`cloudexplore-502215`) and will incur charges. Only 86.4% of local
wall time is OCR, so relocating that compute cannot beat a ~1.16× ceiling on this document
before network and cold start are added.

## 8. Upload and folder ingestion (2026-08-26)

### 🟢 Repo-verified
- A file on disk is **not proof that it is indexed**. Upload checks the vector index first;
  an existing but unindexed file can now be indexed instead of returning `409`.
- Folder upload keeps each file's relative path, accepts top-level PDF/TXT/MD files, and
  skips nested, unsupported, or over-500 MB files.
- Folder selection depends on browser-provided `webkitRelativePath`. A native label linked
  to the directory input is more reliable than programmatically clicking a hidden input.

## 9. Application state and source navigation (2026-08-26)

### 🟢 Repo-verified
- React memory alone loses conversation history on reload. SQLite now stores threads,
  answers, citations, timings, and timestamps across sessions.
- A working click handler can still look broken when its destination scrolls off-screen.
  The evidence panel now stays viewport-fixed while the conversation scrolls.
- Document citations need a safe file-serving route, not only a source name. Nested local
  PDF/TXT/MD sources now open without allowing paths outside `data/`.

## 10. Embedding quota: two metrics, and which one binds is your choice (2026-08-26)

There are **two** enforced limits, and batch size decides which one you hit:

| metric | triggered by | seen at |
|---|---|---|
| `online_prediction_requests_per_base_model` | many small requests | `EMBED_BATCH_SIZE = 20` |
| `embed_content_input_tokens_per_minute_per_base_model` | few large requests | 250 x 1010 chars |

This reconciles two readings that looked contradictory during the session. The
token limit is the true ceiling; the request limit is one a small batch size
walks into needlessly. An earlier version of this section asserted the quota was
purely token-bound -- that was measured on oversized batches only.

### 🟢 Measured

**The metric, named by the API itself:**
`aiplatform.googleapis.com/embed_content_input_tokens_per_minute_per_base_model`
(Vertex express mode, `gemini-embedding-001`, `LLM_BACKEND=vertex`.)

**The value: ~100,000 input tokens/minute.** Not published anywhere reachable --
`serviceusage.googleapis.com` returns 403 and the 429 body carries NO numeric
limit. Measured by bisection instead: a 250 x 1010-char request (~99,400 tokens
at the measured 2.54 chars/token for Devanagari) succeeds, and the very next
request fails regardless of size -- so one such request consumes essentially the
whole window.

**It is NOT an express-mode artifact.** Tested directly: a second client built
with ADC + explicit `project`/`location` (standard Vertex, `us-central1`, not
express) hits the *same* metric at the *same* threshold -- one 99,400-token
request accepted, the next rejected. Switching auth from `VERTEX_API_KEY` to a
service account would gain nothing, so don't spend time on it. The limit is the
project's real regional quota.

**Correction on an earlier reading.** The `serviceusage` 403 was first attributed
here to "no billing account" (`PreconditionFailure` subject 110002). That was
wrong: billing IS enabled on the project. The actual cause is that
`cloudbilling.googleapis.com` and `serviceusage.googleapis.com` are not enabled
for this principal, so the quota simply cannot be read via API -- an
API-activation issue, not a billing one. Read it in the Console instead:
IAM & Admin -> Quotas, filtered to `aiplatform.googleapis.com`.

**Caveat on the 429 body (Vertex express):** it contains only
`{code, message, status}` -- no `google.rpc.QuotaFailure`, no `RetryInfo`. The
RetryInfo parsing added in `3290e16` therefore never fires on this backend
(it degrades to exponential backoff, and does work on the Developer API).

Google does not publish per-model embedding limits for express mode, and three
doc pages fetched during this session were JS nav shells with no quota tables.
The 429 payload is the only reliable source: `google.rpc.QuotaFailure` names the
metric, `google.rpc.RetryInfo` gives the wait the server actually wants.

**The proof that it is tokens, not requests** — three consecutive probes:

| probe | instances x chars | total chars | result |
|---|---|---|---|
| 1 | 250 x 1010 | 252,500 | OK (21.9s) |
| 2 | 200 x 1010 | 202,000 | **429 tokens_per_minute** |
| 3 | 250 x 795 | 198,750 | **429 tokens_per_minute** |

Probes 2 and 3 were *strictly smaller* than probe 1 and still failed, because
probe 1 had drained the per-minute token window. Under a request-count limit the
smaller requests would have been safer. They were not.

**Why this matters more than it sounds.** `config.py` carried a comment asserting
"the binding constraint is requests-per-MINUTE". That is wrong, and it points at
the opposite fix: under an RPM limit, raising `EMBED_BATCH_SIZE` gives
proportional relief; under a TPM limit it gives **none**, since 250 chunks carry
exactly the tokens of 20 chunks x 12.5. Comment corrected in place.

**Batch size is still worth tuning — for throughput, not for quota.**
- API ceiling is **250 instances**; `n=400` returns HTTP 400 "too many instances".
- Larger batches are *faster per chunk*: 23.8 chunks/s at n=250 vs 13.0 at n=50.
- 250 x 1010 chars (252,500) is proven to fit in one request.

### 🟢 The cost of a non-resumable embed stage, observed

`मनुस्मृति-सम्पूर्ण.pdf` (509 pages, 1030 chunks) failed at **54%** of embedding
during the folder run. `index_document` computes every batch before storing any,
so ~556 successfully embedded chunks were discarded — token quota spent, nothing
kept — and a rerun must spend it again. Quota exhaustion causing work loss
causing more quota pressure.

Note the OCR cache did not help here: the router sent only **4 of 509** pages to
Vision (`505 direct · 4 ocr`), so the loss was entirely in the stage that is not
yet resumable. Making the embed loop checkpoint per batch makes *hitting* the
limit cheap, which is more robust than trying never to hit it.

### 🟢 Fixed, and verified on the file that failed

`index_chunks` now stores each batch as soon as it is embedded, and a rerun
re-embeds only what is missing. Chunk ids are already deterministic, so Chroma
serves as its own checkpoint -- no second on-disk format to keep in sync.

**Verification:** the same `मनुस्मृति-सम्पूर्ण.pdf` that died at 54% completed
cleanly on the next run -- 1030 chunks, from cached OCR, at $0 Vision cost.
Progress is now observable mid-document: during a 4842-chunk file the collection
count rises continuously instead of staying frozen until the end.

**One trap worth remembering.** The natural way to write the resume check --
`already.get(chunk_id) != chunk.get("content_hash")` -- looks correct and is not.
A missing id yields `None`, an absent `content_hash` yields `None`, and
`None == None` marks an unstored chunk as already embedded, dropping it
silently and forever. Resume must require POSITIVE evidence: id present, both
hashes present, hashes equal.

Partial documents also had to become detectable. Chunks now carry `chunk_total`
and `indexed_file_names()` counts a document as indexed only when complete --
otherwise a document killed partway would look done and never be finished.

### 🟢 Multi-region round-robin DOES multiply throughput -- tested

Embedding quota is enforced per project, per region, per base model, so
spreading requests across regions multiplies aggregate throughput. Verified
directly rather than assumed (project `cloudexplore-502215`, ADC auth):

| check | result |
|---|---|
| 5 regions reachable | us-central1, us-east4, europe-west1, asia-east1, asia-southeast1 -- all OK, dim=3072 |
| **quota independent per region** | us-central1 saturated to a confirmed 429, then **all four other regions served immediately** |
| **vectors identical across regions** | `exact=True`, `max_delta=0.00e+00`, `cosine=1.00000000` |

**The vector-identity check is the one that decides usability.** Round-robin is
only safe because the same input yields a byte-identical vector in every region.
Had they differed even in the last decimal, mixing regions would have quietly
degraded every future search -- worse than being rate limited, and invisible.
Re-verify this before adopting round-robin for any NEW embedding model.

**Unexpected: `us-central1` is among the slowest regions from here.**

| region | single-content latency |
|---|---|
| asia-southeast1 | 1216 ms |
| asia-east1 | 1416 ms |
| us-central1 | **2692 ms** (what the pipeline used) |
| us-east4 | 2725 ms |
| europe-west1 | 2984 ms |

So region choice is worth ~2.2x on latency independently of the quota gain.

**Two flaws in the round-robin snippet as usually written:** it builds a fresh
`genai.Client` per request, re-paying credential lookup and TLS setup every time
-- the same bug already fixed for the Vision client (`ocr_engine._get_vision_client`)
-- and it shuffles randomly, which wastes calls on regions already known to be
limited. Cache one client per region and rotate deterministically, skipping
regions with a live cooldown.

**No ADC migration needed -- the API key works regionally.** An earlier version
of this note claimed round-robin required moving off `VERTEX_API_KEY` to ADC.
Tested and wrong on both halves:

* The project API key authenticates fine against regional endpoints
  (`{region}-aiplatform.googleapis.com/v1/projects/{p}/locations/{region}/...`),
  returning 200 from us-central1, asia-southeast1, europe-west1 and asia-east1.
  Google's express-mode docs say endpoints "use the global endpoint and don't
  include projects or locations" -- that describes what express mode *provides*,
  not a restriction on where the key is accepted.
* Quota is independent per region under key auth too: us-central1 was saturated
  to a 429 and the other three regions served immediately.

**The SDK accepts a key together with a region**, so no hand-rolled HTTP is
needed either:

```python
genai.Client(vertexai=True, project=PROJECT, location=REGION, api_key=VERTEX_API_KEY)  # works
genai.Client(enterprise=True, location=REGION, api_key=VERTEX_API_KEY)                 # 403
```

The comment in `llm_client.get_client()` -- "Passing project/location alongside
api_key is rejected by the SDK" -- is true only for `enterprise=True`. With
`vertexai=True` it works, which is what makes regional rotation a small change
rather than an auth migration.

**Never pass the key as `?key=...` in the URL.** Round-robin snippets usually do.
Query strings land in server logs, proxy logs and history; use the
`x-goog-api-key` header (or the SDK, which handles it).

### 🔴 `gemini-embedding-2` is not an escape from the quota -- tested

Proposed on the theory that it runs on global rather than regional per-model
limits and would bypass the bottleneck. **It does not.** Probed directly
(script kept out of the repo; project `cloudexplore-502215`, `us-central1`):

| claim | result |
|---|---|
| `gemini-embedding-2` is available | **404** -- not found on this project. Only `gemini-embedding-2-preview` resolves. |
| bypasses the request bottleneck | **No.** 429 after **4 requests in 4.6 s**, naming the SAME metric `online_prediction_requests_per_base_model`. |
| higher throughput | **No** -- it cannot batch, so a corpus needs ~1 request per chunk. |

**The batching failure is silent, which makes it dangerous.** Sent 5 *distinct*
texts, it returns **1 embedding** -- no error, no warning, four inputs dropped.
Confirmed with distinct inputs specifically to rule out deduplication of
identical strings. Wired naively into `index_chunks`, `upsert()` would receive
20 ids and 1 vector: a length mismatch at best, silently misaligned vectors at
worst.

The SDK's `t_is_vertex_embed_content_model()` predicate flags the model as
one-content-per-request and is *correct*, but its `ValueError` guard does not
fire, because `t_contents()` first collapses a list into a single Content with
multiple parts. `gemini-embedding-001` is explicitly exempted from that
predicate and takes the PREDICT path, which is why 20-per-call works today.

Two quota metrics exist and which one binds depends on batch size:
`online_prediction_requests_per_base_model` (hit by many small requests, e.g.
`EMBED_BATCH_SIZE = 20`) and `embed_content_input_tokens_per_minute_per_base_model`
(hit by few large ones, e.g. 250 x 1010 chars). Tuning batch size trades one
for the other; the token limit is the real ceiling.

---

## 11. Latency reference (measured to 2026-08-26)

Compact index of every timing measured so far, so future tuning starts from data
rather than from re-running the same experiments. Detail and method live in
`OCR_NOTES.md`; this is the summary sheet.

### Where the time actually goes

Two independent bottlenecks, with different fixes:

| Stage | Bound by | Fix that works | Fix that does NOT |
|---|---|---|---|
| OCR | **upload bandwidth** (page image size) | grayscale encoding, parallel workers | more CPU |
| Embedding | **input tokens/minute quota** | pacing, resumability, raising quota | bigger batches |

### OCR — per page (Google Vision, 300 DPI)

Encoding dominates, because latency tracks *bytes uploaded*, not page content:

| Encoding | Size | Latency | Similarity vs RGB |
|---|---|---|---|
| RGB PNG (original) | 6437 KB | ~9.0 s | 1.0000 |
| **Grayscale PNG (adopted)** | 1626 KB | **2.64 s** | **0.9994** |
| JPEG q85 (rejected, lossy) | 618 KB | 1.33 s | 0.9967 |

### OCR — parallelism (8 dense pages, interleaved across 3 reps)

| workers | median | speedup |
|---|---|---|
| 1 | 32.2 s | 1.00x |
| 2 | 12.2 s | 2.63x |
| 4 | 11.6 s | 2.78x |
| **8 (default)** | **9.8 s** | **3.27x** |

Effective throughput at 8 workers: **~1.2 s/page**, so a 428-page scan OCRs in
roughly 9 minutes. Sequential would be ~19 minutes.

### OCR — backend medians (90 pages, warm)

| backend | Gita | Arthasastra | History | $/page | failures/90 |
|---|---|---|---|---|---|
| tesseract | 3.31 s | 3.76 s | 5.74 s | $0 | 3 |
| **vision** | 8.57 s* | 2.12 s | 1.84 s | $0.00150 | **0** |
| gemini | 6.62 s | 3.96 s | 5.32 s | ~$0.0016 | 21† |

\* pre-grayscale figure.  † harness lacked backoff; not a model verdict.

### Embedding — quota-bound, not latency-bound

Raw speed is fast; the quota is what costs time.

| batch size | throughput |
|---|---|
| 50 | 13.0 chunks/s |
| 100 | 17.2 chunks/s |
| **250 (API max)** | **23.8 chunks/s** |

But the effective ceiling is **~100,000 input tokens/minute** (§10). Devanagari
measures **2.54 chars/token**, so:

| | value |
|---|---|
| Effective embedding rate | **~254,000 chars/minute** |
| One 250 x 1010-char request | ~99,400 tokens -- nearly the whole window |
| Chars per page (measured, 1178 pages) | ~1,292 |
| **Embedding floor** | **~0.24 s per 1000 chars = ~0.31 s/page** |

A 500-page book is ~646,000 chars = ~254,000 tokens = **~2.5 minutes of
quota-limited waiting minimum**, no matter how fast the network is.

### Whole-file observations (folder run, 2026-08-26)

| file | pages | routing | chunks | outcome |
|---|---|---|---|---|
| Jateen_Resume | 1 | 1 direct | 6 | 7.06 s cold / **2.56 s cached** |
| essence-of-hinduism | 241 | 239 direct, 2 ocr | 809 | indexed |
| मनुस्मृति-सम्पूर्ण | 509 | 505 direct, 4 ocr | 1030 | **failed at 54% embedding** |
| SRIMAD-BHAGAVAD-GITA | 428 | **0 direct, 428 ocr** | 857 | indexed, ~$0.64 |

**The router is the single biggest cost lever, and it is invisible in latency
terms.** essence-of-hinduism and Manusmriti are 750 pages combined but sent only
**6 pages** to Vision -- $0.009 instead of $1.13. Any change that bypasses the
router (e.g. Vision async batch on whole PDFs) forfeits that.

### Cache effects

| operation | cold | cached |
|---|---|---|
| 12-page PDF extract | 23.3 s | **0.0 s** |
| 1-page PDF, full index | 7.06 s | 2.56 s |

---

## 12. Vision failures can originate in the execution environment (2026-08-27)

### 🟢 Repo-verified
- The restricted indexing run reported repeated `ServiceUnavailable` errors. A controlled
  DNS check could not resolve `vision.googleapis.com` there but succeeded with network
  permission. ADC refresh, one Vision call, and eight concurrent blank-image calls then
  succeeded; this supports a local network restriction, not a confirmed Google outage.
- OCR logging prints only the exception class, then replaces the underlying error with
  generic credentials/billing/quota advice. Preserve the cause to distinguish DNS failures
  from service errors. Blank-image success does not establish full-page OCR performance.
- Interrupted Upanishad extraction left no OCR cache or indexed document. Dharma-Sastra
  remained at 1,500 stored chunks: an attempted resume is not evidence of completion.

## 13. The frontend degrades clearly when the API is offline (2026-08-27)

### 🟢 Repo-verified
- With the Next.js server listening on port 3000 and nothing listening on port 8000, the
  workspace loaded without browser console errors, labelled the library `Server unavailable`,
  and converted a submitted suggestion into a retryable inline error. Sidebar toggling and
  conversation reset still worked, but library data, retrieval, uploads, and source links
  could not be exercised without the FastAPI server.
- Older folder-indexed sources retain a repository-relative `data/` prefix. Retrieval still
  works because ChromaDB uses that stored source verbatim, but the document endpoint previously
  resolved it as `data/data/...` and returned 404. Accepting both prefixed and canonical paths
  restored original-document links; a live evidence link opened the cited PDF at Page 82.

## 14. Citation UI consistency depends on durable chunk identity (2026-08-27)

### 🟢 Repo-verified
- Some saved citations opened the original document while others opened the evidence dialog.
  The difference was not source type: `rag_engine` had omitted Chroma's stable `chunk_id`, so
  rows without an ID fell back to direct links. The retriever and response serializer now
  preserve that ID. Legacy rows resolve only when `source + page + stored preview` identifies
  exactly one indexed chunk; a live pre-ID Mahabharata citation recovered its complete passage.

## 15. Website conversations are stored but not sent back to the model (2026-08-27)

### 🟢 Repo-verified
- The `/ask` endpoint accepts a `conversation_id` and records each exchange, but calls
  `ask_with_sources(question)` with only the latest question. That function sends one user
  message containing the retrieved passages and current question; it does not load or include
  earlier exchanges. Conversation history therefore supports display and persistence, not
  contextual follow-ups. A question such as “What happened after that?” cannot rely on the
  previous answer unless its missing subject is independently recoverable from the new query.

## 16. Source language can overpower an underspecified response-language rule (2026-08-27)

### 🟢 Live-verified
- With predominantly Hindi passages, the English question `Hi, what is "Bhagya"?` produced
  Hindi when the prompt merely said to identify the user's language. Selecting language from
  the question's grammatical structure *before* considering passages fixed that observed case.
  Four live Vertex/Gemini trials then behaved as specified: English framing → English,
  Romanized-Hindi framing → Hindi, and explicit English/Hindi requests each overrode the
  surrounding sentence language. This is a four-case regression check, not proof over every
  possible code-switched question.

## 17. Configured Gemini model limits (verified 2026-08-27)

### 🟢 Repo + API verified
- The effective runtime configuration is Vertex AI with `gemini-2.5-flash`; retrieval uses
  `TOP_K=5`. A live Gemini Developer `models.get` call for the same model returned
  `input_token_limit=1048576` and `output_token_limit=65536`, matching Google's model page.
  These are model capacity limits, not request, rate, or embedding quotas. Vertex Express
  prediction accepts its API key, but its `GetPublisherModel` metadata endpoint rejected that
  key with HTTP 401 and requires principal-bearing OAuth credentials; the Developer Models API
  therefore supplied the direct metadata verification.

## Main conclusion
*(Revised 2026-08-22.)* The earlier conclusion — "retrieval experimentation is no longer
the bottleneck, Gemini retrieval is reliable" — **does not survive §6**. It rested on
numbers measured against a corpus that held two generations of the same pages (§6.1), with
chunks that could be 95% duplicates of each other (§6.2), scored by a question set
structurally incapable of detecting the failure mode in question (§6.5).

None of that means Gemini retrieval is bad. It means **we do not currently know how good it
is.** The real bottleneck was never the retriever — it was the absence of anything that
could look at the stored data. That is now addressed (§6.10), the storage layer is fixed,
and the index has been reset.

Next focus, in order: re-index at 300 DPI on the fixed chunker → instrument `distance` in
`evaluate.py` → write negative and multi-document eval questions → re-baseline → only then
decide about thresholds, rerankers or embedding-model comparisons.

## Reproducibility backlog (port from cloud session → this repo)
- [ ] MiniLM retriever + Hit@1/@3/@5 evaluator + the ~100-query eval set.
- [ ] BGE reranker stage (+ latency measurement).
- [ ] Word/char TF-IDF fallback retriever.
- [ ] Tesseract-vs-EasyOCR speed benchmark script.

## Open items (this repo, from §6)
- [ ] Re-index every PDF at `PDF_DPI = 300` on the fixed chunker (config says 300; the old
      corpus was built at 200, so committed config and measured results disagreed).
- [ ] Record per-chunk `distance` in `evaluate.py` rows — blocks §6.9.
- [x] ~~Negative eval questions (no answer in corpus) + questions targeting non-CIL
      documents~~ — done: 14 unanswerable questions (§8.2) and a corpus-wide set with a
      hard tier (§12). The v1 `questions.json` has been deleted; it is recoverable from
      git history if an old result ever needs reproducing.
- [x] ~~Put `source_name` into the generation prompt~~ — done, §6.6.
- [x] ~~Collapse the duplicated context/prompt construction in `rag_engine`; make `ask`
      raise like `ask_with_sources`~~ — done, §6.6.
- [ ] Pace / retry `retriever.retrieve`, or batch it in `evaluate.py` — §6.3.
- [x] ~~Make the embedding loop resumable per batch~~ — done, §10. Verified on the
      file that had failed at 54%.
- [ ] Raise `EMBED_BATCH_SIZE` from 20 — §10. At 20 the run hits the *request*
      metric needlessly; a larger batch shifts it onto the token ceiling, which is
      the real limit. API max is 250 instances.
- [ ] Round-robin embeddings across regions — §10. Quota is per-region and vectors
      are byte-identical across regions, so this is ~5x aggregate throughput.
      Needs ADC with an explicit `location`; keep generation on its own client
      rather than switching `llm_client.get_client()` wholesale.
- [ ] Switch the embedding region away from `us-central1` — §11. It is among the
      slowest from here (2692 ms vs 1216 ms for `asia-southeast1`).
- [ ] `app.py` still stores the *typed* filename casing; `document_id` makes this harmless
      for identity, but `status` can display a name that differs from the file on disk.
- [ ] Derive `COLLECTION_NAME` from the embedding model before any cross-model
      comparison, or two models' vectors mix in one collection. Note the
      embedding-001 vs embedding-2 comparison that originally motivated this is a
      dead end (§10): `gemini-embedding-2` 404s on this project and cannot batch.
      Multi-region round-robin is NOT affected — same model, byte-identical vectors.

## 8. RAG evaluation on the current corpus (2026-08-27)

Corpus at time of run: **21,360 chunks** — 17,472 PDF, 3,241 plain text, 407 YouTube;
13,903 of them OCR'd. State this number with any result: §8 is not comparable to the
Jul 18 `results_*.json` files, which ran against a ~50x smaller corpus with the same
questions. Reporting those side by side would attribute corpus growth to retrieval quality.

### 8.1 🔴 The old question set could no longer measure anything
All 20 questions in `questions.json` target `CIL.pdf` — **64 of 21,360 chunks (0.3%)**.
Written 2026-08-14, when that PDF was most of the corpus. A sample retrieval for its first
question returned five chunks of ancient Indian history at distances 0.4815–0.4880, i.e.
no discrimination at all. The set measures needle-in-a-haystack retrieval of a recruitment
notice, not the study-assistant use case.

### 8.2 🟢 `questions_v2.json` — 25 questions, weighted to the corpus
18 factual, 6 unanswerable, 1 interpretive; 16 hi / 9 en. Every question carries an
`evidence` field: a verbatim snippet from the source chunk, authored **from** text pulled
out of Chroma rather than from knowledge of the books. `verify_questions.py` re-checks all
25 against the live index (evidence present for answerable; no lexical support for
unanswerable). 25/25 pass.

### 8.3 🔴 `page_number` only locates content in PDFs
| source_type | chunks | distinct page_number |
|---|---|---|
| pdf | 17,472 | 889 |
| text | 3,241 | **1 (always 1)** |
| youtube | 407 | **all None** |

The old `_rank_expected_source` required `chunk["page"] in expected_pages`, so it matched
plain text *trivially* and YouTube *never* — the Mahabharata and every transcript were
invisible to scoring. v2 adds `match: page | source | none`.

### 8.4 🟢 Results at k=5 (retrieval only)
| Metric | Value |
|---|---|
| retrieval_hit_rate | **1.0** (19/19) |
| mean_reciprocal_rank | 0.9605 |
| mean_source_precision | 0.8421 |
| hit_rate_hi / hit_rate_en | 1.0 / 1.0 |
| avg retrieval latency | 1.193 s |

MRR < 1.0 comes from one question: `arth-01-hi` ("how should the king divide day and
night?") found the Arthasastra only at **rank 4** — the history textbook outranked it for a
question naming a specific text.

**Read the hit rate as an upper bound, not a grade.** The questions were authored from
distinctive passages, which is what makes ground truth auditable but also makes them easier
than organic student questions. It shows retrieval is not broken; it does not show it is
good on hard queries.

### 8.5 🟢 Distance separates answerable from unanswerable perfectly — no threshold exists yet
| | min | median | max |
|---|---|---|---|
| answerable (19) | 0.127 | 0.227 | **0.307** |
| unanswerable (6) | **0.330** | 0.397 | 0.482 |

**Zero overlap.** A gate at ~0.32 would have rejected all six unanswerable questions and
none of the nineteen answerable ones. Nothing in the pipeline does this today: retrieval
always returns k chunks, so an unanswerable question still reaches the LLM with five
confident-looking passages, and refusal depends entirely on `SYSTEM_PROMPT` rule 2. This is
the cheapest available accuracy win — it costs one comparison and saves a generation call.
Six points is a small sample; widen before hard-coding the constant.

### 8.6 🔴 Duplicate indexing is spreading, and it understates the metric
Documents indexed under **both** `X.pdf` and `data/X.pdf`, 2026-08-27:

| document | copy A | copy B |
|---|---|---|
| SRIMAD-BHAGAVAD-GITA.pdf | 857 | 240 (partial) |
| CIL.pdf | 64 | 64 |
| 027. Bhagya Likhne Ki Kalam - Karm.pdf | 79 | 81 |
| bhagya-bada-ya-karm.pdf | 30 | 30 |
| Jateen_Resume.pdf | 6 | 6 |

Three documents at 11:30, five by 12:10 — this is ongoing, not historical. Cost is
measurable: listing both spellings in `expected_sources` moved `mean_source_precision`
**0.8105 → 0.8421**, so the bug was understating retrieval quality by 3.2 points. The two
copies also carry *different* `content_hash` values, meaning the same PDF OCR'd twice
produced different text.

### 8.7 ⚪ Not yet measured
`--generate`: citation accuracy, keyword recall, and `refusal_rate_on_unanswerable` — the
first real test of rule 2. The harness now passes `top_k` through to `ask_with_sources`
(it previously retrieved a second time at the config default, so citation scores described
a *different* retrieval than the ranks beside them). Not run here to avoid generation spend.

## 9. OCR concurrency: first execution, and two defects (2026-08-27)

The parallel OCR path had been committed, merged to `main` and pushed without ever
running. `test_ocr_concurrency.py` stubs the backend and `_prepare_page`, so it exercises
the real control flow offline at zero API cost.

### 9.1 🟢 The reassembly was already correct
4 of the 7 tests passed against the unfixed code. `as_completed()` returns futures in
completion order, and the `futures[fut] -> page number` mapping restored page order
correctly for contiguous ranges, non-contiguous page lists, and batch sizes that are not a
multiple of `workers * 2`. Sequential and parallel produce identical dicts. The concurrency
design was sound; only its error handling was not.

### 9.2 🔴 One corrupt page aborted the whole document — but only at workers > 1
`prepared = [(n, _prepare_page(doc[n])) for n in batch]` sat OUTSIDE any `try`, while the
sequential path had the same call INSIDE one. So a page that PyMuPDF could not render was
tolerated at `OCR_MAX_WORKERS=1` and fatal at `OCR_MAX_WORKERS=8` — the docstring claimed
the two paths matched. Confirmed by test: `ValueError: corrupt page` escaped `_ocr_pages`
and would have discarded the other 19 pages. Each page is now prepared in its own `try`.

### 9.3 🔴 Systemic failure produced a complete-looking index built from nothing
A blanket per-page `except Exception` meant rejected credentials or a disabled Vision API
yielded `""` for every page, printed 1877 red lines, and returned normally — so indexing
proceeded and stored empty text. Before concurrency, the first page's exception aborted the
run with one clear error.

Fixed with a per-run tally: once the first `min(5, pages)` pages have all failed and NO page
has succeeded, raise. Threshold rather than "every page failed" because waiting for a
1877-page document to fail costs the full retry schedule (4 attempts, 2-8s backoff) on each
one. Trade-off: a document whose first five pages genuinely fail but whose sixth would have
succeeded now raises. That is the right default — five consecutive failures with nothing
working is far more often a config problem than five bad scans.

### 9.4 ⚪ Still unmeasured
Real end-to-end throughput at `OCR_MAX_WORKERS=8`. The 3.3x figure in commit `7813768`
came from a run whose provenance this session did not verify.

## 10. Distance gate: separation holds at 33 questions (2026-08-27)

Widened §8.5 from 6 unanswerable questions to 14 (terms scanned for absence first, not
guessed).

| | n | min | max |
|---|---|---|---|
| answerable | 19 | 0.127 | **0.307** |
| unanswerable | 14 | **0.330** | 0.498 |

**Gap +0.023.** Any threshold in (0.307, 0.330) separates all 33; midpoint **0.318**.

> ⚠️ **Superseded by §12.** Measured against the hard question tier the gap becomes
> **−0.010** and the bands overlap. The 0.318 threshold below would wrongly refuse 4
> answerable questions. The warning in this section turned out to be correct; read §12
> before using any number from here.

🟢 **Adjacency does not fool it.** "Who killed Gandhi?" asked against a corpus containing
Gandhi's own writings scored 0.405 — mid-band, not borderline. The gate keys on whether the
answer is present, not on topic overlap.

🔴 **Do not hard-code 0.318 yet.** The 19 answerable questions were authored from
distinctive passages, so that side is optimistically low; a vaguer real question would score
higher and could cross the line. The gap is 0.023 wide — roughly one question's noise.
Before shipping a hard refusal, add answerable questions written *without* looking at the
source text and re-measure. Until then it is a good soft signal (warn/log), not a gate.

⚪ Method note: a naive substring scan for absence gives false positives on short tokens —
"gst" matched 340 times inside unrelated words. Absence terms are now >= 6 characters.

## 11. System prompt rewritten against measured corpus properties (2026-08-27)

Corpus the prompt actually serves: 21,360 chunks, 45 documents. **68.1% OCR**, 15.2% text,
14.8% direct PDF, 1.9% transcript.

| Defect in the old prompt | Evidence | Fix |
|---|---|---|
| Never forbade parametric knowledge | corpus is famous texts (Gita, Gandhi, Mahabharata) | rule 1: no prior knowledge, *even when certain* |
| "Answer from context" invited using *all* context | `mean_source_precision` 0.842 → ~16% of retrieved chunks are off-document | rule 5: ignore irrelevant passages; flag disagreement |
| Refusal was untemplated | `_is_refusal` is a heuristic that can miss | rule 2: fixed opening sentence, EN + HI |
| No citation format at all | 3 label shapes exist in `_build_user_message` | rule 4: `(source, locator)`, copied verbatim |
| Silent about OCR noise | 68.1% of chunks | rule 6: read through damage, quote as-is, admit corruption |

🟢 **Rule numbers are load-bearing.** Five references across `evaluate.py`, `rag_engine.py`
and this file cite "rule 2" (refusal) and "rule 4" (citation). Both kept at their numbers;
a comment above `SYSTEM_PROMPT` now says so.

🔴 **`_has_expected_citation` cannot score text-file documents.** Its regex is
`(?:page|पृष्ठ)\s*[:#-]?\s*N`, but text chunks are labelled "Document section N". Verified:
`(mahabharata.txt, Document section 301)` → `False`. A *correct* citation on 15.2% of the
corpus scores as a miss. Harness bug, not a prompt bug — fix before trusting citation
accuracy.

⚪ **Unmeasured, and deliberately so.** `--generate` has never run, so there is no before
baseline; this change rests on reasoning about the numbers above, not on a measured
improvement. Baseline prompt is preserved at `git show 018e208:rag_engine.py` for a later
A/B. Success is a *pair* of metrics: `refusal_rate_on_unanswerable` up **and**
`false_refusal_rate` still 0 — a prompt told to distrust famous texts can start refusing
answerable ones. Cheapest next test: `--generate` on the 14 unanswerable questions plus 4-5
answerable Gita/Gandhi questions (~19 calls, not 33).

⚪ Caveat: rule 2 now mandates wording that `_is_refusal` matches, so that metric partly
measures instruction-following rather than honesty. Read it alongside answer text.

## 12. Hard question tier: the easy set was measuring phrasing (2026-08-27)

§8.4's hit rate of 1.0 was an upper bound, as flagged. Confirmed by building a **hard twin
for each of the 19 answerable questions** — same `evidence`, same page, same match mode,
only the question wording changed. One variable, so the delta is attributable.

🟢 **The old questions leaked their own answers.** `evaluation/check_leakage.py` scores two
channels — a token shared with `answer_keywords`, and naming the source document:

| tier | leaking |
|---|---|
| easy | **14 / 19** |
| hard | 0 / 19 |

`arth-04-hi` asked "अर्थशास्त्र के अनुसार 'त्रिपौरुषी' छाया किसे कहते हैं?" — the document
name *and* both answer keywords, in the question.

🟢 **Retrieval degrades, but does not collapse.**

| metric | easy | hard |
|---|---|---|
| hit_rate (page granularity) | 1.0 | 0.9474 |
| hit_rate (source granularity) | 1.0 | **1.0** |
| MRR | 0.9605 | 0.8246 |
| source_precision | 0.8421 | 0.7789 |

Rank worsened on 4/19, `source_precision` on 7/19. **Contamination falls faster than hit
rate** — removing the document name is precisely what stopped the retriever discriminating
between books, so this is the expected shape, not a regression.

🔴 **The distance gate from §10 is dead as specified.** §10 warned "a vaguer real question
would score higher and could cross the line." It does:

| | easy | hard | unanswerable |
|---|---|---|---|
| max | 0.307 | **0.340** | — |
| min | — | — | **0.330** |

**Gap +0.023 → −0.010.** The bands now overlap. The 0.318 midpoint would wrongly refuse
4 answerable questions (`ess-03-en-hard` 0.340, `hist-03-en-hard` 0.338, `yt-01-hi-hard`
0.334, `arth-03-en-hard` 0.320).

**The finding is that the gate does not survive harder phrasing — not that the threshold
needs retuning.** No re-fitted constant should be quoted from here: any value that looks
good on these 52 points was chosen using those same 52 points. Distance stays a soft
warning signal (log/warn), never a refusal gate.

⚪ The one hard miss, `arth-03-en-hard`, is a *page* miss, not a source miss
(`source_precision` 1.00): it found the right book, wrong page. With `match: "page"` that
scores identically to retrieving nothing, which overstates the failure.

⚪ Method bug worth remembering: the first version of `check_leakage.py` reported 0 leaks in
Hindi because `[^\W\d_]+` drops Devanagari matras (Unicode Mn/Mc), shattering every Hindi
word into single consonants below the length floor. A checker that silently passes
everything looks exactly like a clean result.

## 13. Development reload needs two layers (2026-08-27)

🟢 **Repo-verified mechanics:** `dev.py` delegates ordinary Python and React/CSS edits
to Uvicorn reload and Vinext/Vite HMR, while its own small fingerprints restart processes
for Git branch changes, backend/frontend environment files, and frontend dependency
manifests. Seven unit tests cover restart classification, Git worktree pointer resolution,
and fixed command construction. The launcher refuses occupied ports instead of killing an
unrelated process and owns both child process groups for one-step shutdown.

⚪ **Not live-verified in this session:** the complete dual-server lifecycle was not started
because ports 3000 and 8000 were already occupied by the user's running application. The
process-level restart and `Ctrl+C` behavior should be smoke-tested after those servers stop.

## 14. Saved history reaches generation, but not retrieval (2026-08-29)

🟢 **Code-path verification:** `/ask` loads the selected conversation's recent exchanges
from SQLite and passes them to `ask_with_sources`. That function bounds the history and
includes it in Gemini's generation contents, so persistence and prompt delivery are wired.

🟢 **Fixed:** retrieval previously called `retrieve(question, ...)` with only the latest
user text. A conservative bilingual gate now detects likely references and continuations;
one constrained model call rewrites those into a standalone search query before embedding.
Self-contained questions skip the extra call, and API/malformed-output failures fall back to
the original question rather than blocking an answer. Generation still receives the user's
original wording plus bounded history and retrieved evidence.

🟡 **The unmerged multi-query branch did not close this gap.** Commit `c8655de`
plans searches from the current question plus the document catalog, but its planner also
receives no conversation history. The new contextualizer is therefore a separate prerequisite
that can later feed that branch's multi-query planner.

🟢 **Runtime-verified:** 96 offline unit tests pass in the project `.venv`, including
English, Hindi, and Romanized-Hindi follow-ups, self-contained-query bypass, malformed rewrite
fallback, conversation isolation, and preservation of history in the generation request.

## 15. Generated answers use multi-locator citations (2026-08-29)

🟢 **Live UI evidence:** the model does not always emit one page per citation. A saved answer
contained `(panchatantra.pdf, पृष्ठ 82, 87)`, so a renderer limited to one numeric locator
left disruptive citation text in the prose. The citation renderer now resolves each listed
page against that answer's retrieved-source metadata and renders one compact, hover/focusable
marker per matching passage. At a 1280×717 viewport, the literal citation count was 0, both
source markers were present, and the retrieved-preview tooltip became visible on hover.

## 16. One citation can contain several unsupported locators (2026-08-29)

🟢 **Live UI evidence:** a generated answer combined three documents and several page numbers
inside one parenthetical citation; some pages were absent from the five retrieved passage
labels. The renderer correctly left that unmatched text visible instead of presenting it as
verified evidence. Citation rule 4 now requires one exact retrieved source/locator per pair of
parentheses, separate citations for separate passages, and forbids invented locators.

## 17. Persisted prompt editing needs the exchange identity (2026-08-29)

🟢 **Repo- and live-verified:** saved exchanges already had stable UUIDs, but `/ask` returned
only the conversation UUID while the frontend displayed a temporary client UUID. A newly sent
prompt therefore could not be edited reliably until the conversation was reloaded. `/ask` now
returns the persisted exchange UUID. Editing regenerates with history strictly before that
exchange, preserves its UUID, and deletes later exchanges as the abandoned conversation branch.

## 18. Citation prose and citation transport need different syntax (2026-08-29)

🟢 **Repo-verified:** parsing ordinary parenthetical citations made document references
indistinguishable from normal prose and encouraged multi-source lists inside one parenthesis.
Rule 4 and the renderer now share an explicit `⟦source, locator⟧` transport format. Only a
delimiter pair matching retrieved metadata becomes a numbered hover marker; unmatched markup
remains visible so unsupported citations are not silently presented as verified evidence.

## 19. Prompt images should be ephemeral, not conversation memory (2026-08-29)

🟢 **Repo-verified design:** an optional PNG, JPEG, or WebP attachment is passed directly to
Gemini alongside the grounded prompt for one generation. SQLite stores only the typed question,
answer, and retrieved sources, so later turns cannot silently reuse an image the interface no
longer displays. Clipboard and file-picker inputs converge on the same client/server validation.

## 20. Stored answers make citation syntax a compatibility contract (2026-08-29)

🟢 **Repo-verified design:** conversation answers persist as rendered model text, so changing the
prompt's citation delimiters does not migrate earlier answers. The renderer must recognize legacy
syntax while still requiring an exact returned source-and-locator match before showing a marker.
🟢 **Live-data/code verification:** a mixed-format snake answer showed this compatibility boundary:
citations emitted with ordinary single brackets remained readable literal text, while exact
machine-delimited citations became numbered markers. The current tokenizer recognizes `⟦…⟧` and
legacy `[[…]]`, but not single-bracket `[source, locator]` text.

## 20. Web fallback needs an explicit sufficiency contract (2026-08-29)

🟢 **Repo- and API-doc-verified:** nearest-neighbor retrieval always returns top-k passages when
the collection is nonempty, so an empty result cannot represent semantic insufficiency. The
document-grounded generation now returns a typed sufficiency decision. Only an insufficient
latest exchange offers an opt-in Google Search call; grounding annotations, rather than model-
invented URLs, supply the clickable web citations. This also keeps potentially billable search
requests behind an explicit user action.

## 21. Follow-up answers can outlive their retrieval set (2026-08-30)

🟢 **Live-data/code verification:** a language-only follow-up reused exact citations from its
preceding grounded answer, while the new turn stored five unrelated retrieval results. The UI
therefore left citation transport syntax visible because none of that turn's source metadata
could validate it. Language-only transformations now trigger contextual retrieval, and answer
sources are reconciled against current plus previously validated conversation sources in exact
citation order. Stored conversations are repaired when read; their SQLite rows are not rewritten.

## 22. A top-k limit can be consumed by repeated evidence (2026-08-30)

🟢 **Repo-verified:** stable chunk-ID fusion removes the same physical passage returned by
several query rewrites, but it does not remove different chunks containing the same copied text.
Three-word-shingle containment catches exact hashes and heavily overlapping near-copies before
they occupy the reranker shortlist. The former post-rerank character packer could silently remove
model-selected evidence, so normal answers now preserve the reranker's validated 5–15 passage
selection exactly; explicit evaluation cutoffs remain fixed and comparable.

🟢 **Official-model-doc-verified:** `gemini-2.5-flash-lite` is a stable endpoint with structured
output support and is described by Google as optimized for high-frequency, lightweight work.
The reranker uses it through a dedicated setting instead of inheriting the answer model. Source:
https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash-lite

## 23. Gemini 2.5 Flash has a dated migration boundary (2026-08-30)

🟢 **Official-doc- and live-verified:** Google lists Gemini 2.5 Flash retirement as October 20,
2026, while Gemini 3.5 Flash-Lite is GA and has a retirement date of July 21, 2027 or later.
Google also recommends `google-genai` 2.0.0+ and model-managed sampling for Gemini 3.x. The
application now uses `gemini-3.5-flash-lite` for generation, query planning, and reranking;
Vertex smoke tests completed both plain-text generation and schema-constrained passage reranking
without fallback. This supersedes the model choice recorded at the end of finding 22. Source:
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/migrate

## 24. Adaptive reranking improves source purity, not every retrieval metric (2026-08-30)

🟢 **Matched-evaluation evidence:** on the same 52 questions, direct top-5 retrieval and the
planner/RRF/Gemini 3.5 Flash-Lite pipeline both achieved 0.9737 hit rate. The pipeline raised
overall source precision from 0.8105 to 0.8298 and hard-question precision from 0.7789 to
0.8333, while overall MRR fell from 0.8925 to 0.8728 and average retrieval latency rose from
1.116s to 5.066s (4.54×). It selected 5.654 chunks on average; one unanswerable case returned
three because only three distinct candidates survived deduplication. This is evidence of a
source-purity/context improvement, but not an unconditional robustness or speed improvement.

## 25. Document image generation should share retrieval evidence (2026-08-30)

🟢 **Repo-verified design:** document Image mode previously grounded the image model only in the
user question and the already-generated text answer. It now prepares the visual prompt while the
RAG engine still holds the selected chunks, so the answer and image calls share one retrieval run
and the image model receives the original user request plus source-labelled retrieved passages.
The generated text answer remains in the response but is not used as the document image's factual
input. Web + Image mode retains its answer-based prompt because that path has no retriever context.

## 26. One API request is not one provider request (2026-08-31)

🟢 **Repo-verified design:** a conversational document question can fan out into a
contextualization call, query-planning call, batched query embedding, reranking call, and final
generation call. One ingestion request can fan out further into concurrent OCR calls and many
embedding batches. Public protection therefore combines per-user endpoint buckets with global
operation concurrency; endpoint requests-per-minute alone cannot represent or cap upstream quota
consumption. Redis-backed atomic state is required when multiple API workers or replicas share the
same paid provider credentials.

## 27. Authentication without storage filters is not tenant isolation (2026-08-31)

🟢 **Repo-verified design:** before authentication, conversation IDs, source paths, generated-image
IDs, document fingerprints, and vector queries all addressed global stores. Verifying a user only
at the HTTP boundary would therefore still permit horizontal data exposure or retrieval leakage.
Private tenancy now carries the verified Firebase UID through SQLite predicates, opaque filesystem
roots, tenant-specific Chroma document IDs and metadata, catalog aggregation, citation lookup, and
the vector query's `where` filter. Security tests exercise denial across all four storage surfaces.

## 28. A passing suite is not a verified boundary (2026-08-31)

🟢 **Repo-verified:** every pre-existing API test overrides `get_current_user` with an
`is_admin=True` stub, so 143 green tests described the happy path of a stubbed identity and said
nothing about denial. Three gaps survived that suite. The frontend had never been compiled:
`tsc --noEmit` failed on `auth-gate.tsx` because `@cloudflare/workers-types` retypes
`Response.json()` as `Promise<unknown>`, so `payload.detail` was an error rather than the usual
silent `any`. Nothing ever wrote the `admin` custom claim that `require_admin` reads — Firebase
claims are settable only through the Admin SDK — leaving `POST /index/folder` unreachable until
`grant_admin.py` was added; note that `LEGACY_ADMIN_UID` assigns legacy rows and does *not* confer
the role. And `_require_trusted_origin` guarded only the two `/auth/*` routes, which is harmless
under the default `SameSite=Lax` but not under the `SESSION_COOKIE_SAMESITE=none` deployment the
README itself documents; the origin check now runs as middleware over every state-changing method that arrives with
an `Origin` header. A request without one still passes, so this stops browser-driven CSRF
and not scripted clients, which is the whole threat it is meant to cover. Verified
empirically: an allowed origin preflights and POSTs normally, a forged origin gets a 403.

## 29. Tenant filters that fail open on `None` (2026-08-31)

🟢 **Repo-verified design, deliberate:** `conversation_store` predicates read
`(? IS NULL OR c.owner_id = ?)` and `retriever.retrieve_many` omits the Chroma `where` clause
entirely when `owner_id is None`. Passing no owner therefore returns *every* tenant's rows rather
than none. Every API call site passes the verified `user.uid`, and cross-tenant denial is tested
across conversations, generated images, document paths, and vector queries — so there is no leak
today. The default exists because CLI and maintenance tools legitimately need unscoped access. It
is recorded here because it inverts the safe default: a forgotten argument degrades silently into
a full-corpus read instead of raising `TypeError`. Making `owner_id` required on the API-facing
functions, with an explicit unscoped entry point for the CLI, is the follow-up.

## 30. The rate limiter has not run against Redis (2026-08-31)

⚪ **Not live-verified in this session:** every rate-limit test uses `enabled=False` or a stub
context manager, and `fakeredis` is not installed, so no Lua script has executed against a real or
emulated Redis. Reading them, the `KEYS`/`ARGV` index arithmetic matches each caller's argument
layout and the `{identity_tag}` / `{global}` hash tags keep multi-key scripts in one cluster slot,
but reviewed-and-plausible is not verified. Installing `fakeredis` and exercising bucket
exhaustion, refill, lease expiry, and heartbeat renewal is the outstanding work before the
concurrency claims can be stated as fact.

## 31. VM public IP is now static (2026-09-01)

🟢 **Cloud-verified:** the VM `gyaan-sarthi` in `asia-south1-a` uses regional address
`gyaan-sarthi-static-ip` (`8.234.120.96`), whose status is `IN_USE`. Reserving the existing
ephemeral address preserves the current DuckDNS endpoints while preventing stop/start IP changes.

## 32. Upload regression fixture assumed a missing directory (2026-09-01)

🟢 **CI-verified:** `test_existing_unindexed_pdf_is_indexed_without_overwrite` failed before
its assertions because `_tenant_data_root()` already created the temporary parent directory. The
fixture now uses `exist_ok=True`, preserving the test's intended upload behavior coverage.

## 33. Corpus selection now follows authentication role (2026-09-01)

🟢 **Code-verified:** guest requests and administrator sessions resolve to
`SHARED_CORPUS_OWNER_ID`; every other verified Firebase UID resolves to its own opaque data and
Chroma owner. Authenticated users can therefore upload and cite only their private documents,
while administrator ingestion remains the shared source used by guests.

## 34. Release script incorrectly sourced dotenv configuration (2026-09-01)

🟢 **Cloud-verified:** the first executable release attempt failed because Bash sourced the
VM's dotenv file, executing unquoted values as commands, and then Compose fell back to local image
defaults. The release script now passes the runtime and immutable-release files directly to Compose,
with the release file last so Artifact Registry image tags take precedence.

## 35. Release health check assumed a published backend port (2026-09-01)

🟢 **Cloud-verified:** the backend container is healthy on its private Compose network, while
host port `8000` is intentionally unpublished. The release script now runs its final `/health`
check inside the backend container, allowing the successful release marker to be recorded.

## 36. CI script transfer collided with a root-owned temporary file (2026-09-01)

🟢 **CI-verified:** the first workflow attempt to refresh the VM release script failed because
`/tmp/gyaan-sarthi-release.sh` was already owned by root from manual recovery. CI now uses a
commit-specific temporary filename and removes it after installation.

## 37. Channel imports use yt-dlp's Videos tab and `playlist_items` (2026-09-11)

🟢 **Repo-verified:** yt-dlp 2026.08.19 lists `playlistend` as deprecated ("Use playlist_items"),
and `get_requested_items` turns start/end into `"start:end"`, so `playlist_items="1:50"` means the
first 50 entries. Live check: `@YouTube` normalized to `…/@YouTube/videos` and returned
`_type: playlist` with exactly 5 newest uploads for `1:5`. Channel imports are capped at the latest
50 regular uploads (no Shorts or Live).

## 38. Re-imports skipped embedding but not transcript fetching (2026-09-11)

🟢 **Code-verified:** `index_chunks` reuses vectors whose `content_hash` matches, but `_index_video`
fetched each transcript before reaching that check, so re-importing a channel re-requested every
video from YouTube. `_index_video` now calls `is_keyed_document_indexed` first; only complete
documents (every `chunk_total` row stored) count, so interrupted runs still resume. Trade-off:
creator-edited captions are not refreshed without removing the video first.

## 39. Transcript libraries reach YouTube from the server's own IP (2026-09-11)

🟢 **Repo-verified:** `youtube-transcript-api` calls `youtube.com/watch` and
`youtubei/v1/player` directly, its `RequestBlocked` error names cloud-provider IPs as a cause, and
this project configures no proxy. ⚪ **Hypothesis:** parallel or large imports from the GCP VM risk
IP blocks; the library's remedy is a rotating residential proxy (`WebshareProxyConfig`).

## 40. A "busy" `Retry-After` is lease expiry, not import completion (2026-09-11)

🟢 **Code-verified:** `_ACQUIRE_CONCURRENCY_SCRIPT` returns the earliest lease score minus now. The
900 s lease is renewed every 300 s by `_heartbeat` and released on completion, so `Retry-After` can
read ~600–900 s while the slot frees in seconds. Folder uploads send one request per file, so
another import could take the slot between files and fail the rest. 429s now carry
`X-RateLimit-Reason: busy|rate`; uploads poll `busy` (5 s, 10 s, then 15 s, ≤10 min per file) and
still fail fast on `rate`. A busy rejection spends no token because `admit()` acquires before it
charges. Known cost: each retry re-sends the whole file, since FastAPI parses the multipart body
before admission runs.

## 41. A push to `main` is the production deploy (2026-09-11)

🟢 **CI-verified:** `ci-cd.yml` tests, builds commit-tagged images, and runs `deploy/release.sh`
(health checks plus rollback) on every push to `main`. Run 34594287619 deployed `0f055f9`, and the
VM's `releases/current.env` names those image tags. The top-level source files in
`/opt/gyaan-sarthi` are stale leftovers from the manual transfer; the running code comes from the
images. IAP SSH lands as the OS Login user `b22cs026_gmail_com`, which has passwordless `sudo` but is
not in the `docker` group.

## 42. Releases filled the VM disk because old images were never removed (2026-09-11)

🟢 **Cloud-verified:** the `74f1727` deploy failed with `no space left on device` while pulling,
and rollback then failed to copy a 398-byte file, leaving an empty `rollback-*.env`. Production
kept serving `0f055f9` (public `/api/health` 200). The disk was 29 GB with 258 MB free: 25 images
totalled 23.8 GB with only 4 in use (each release adds a ~1.14 GB backend and ~1.25 GB frontend),
plus 6.6 GB of build cache from the first manual build; app data was only 1.4 GB. `release.sh` now
runs `docker image prune --all` and `docker builder prune --all` before each pull. Every release
image remains in Artifact Registry, which has no cleanup policy yet (⚪ growing storage cost).

## 43. The CI audit gate skips packages that run in production (2026-09-11)

🟢 **CI-verified:** CI's `npm audit --omit=dev --audit-level=high` reports 0 findings, while a full
`npm audit` reports 12 (11 high). `vinext`, which `npm start` runs, and `react-server-dom-webpack`,
pulled in by `vinext` and `@vitejs/plugin-rsc`, are declared devDependencies, so the gate never
audits them. The runtime stage also copies the whole build stage (`COPY --from=build /app ./`),
shipping every devDependency and making the frontend image 1.25 GB. ⚪ The flagged
`react-server-dom` Server Functions DoS is likely unreachable (no `'use server'` in
`frontend/app`), but runtime packages must be reclassified before `--omit=dev` means production.

## 44. Each deploy may leave a non-expiring OS Login key (2026-09-11)

🟢 **CI-verified:** every deploy logs "You do not have an SSH key for gcloud… SSH keygen will be
executed" because runners start clean, and the workflow's `gcloud compute ssh`/`scp` calls pass no
`--ssh-key-expire-after`. ⚪ **Hypothesis:** keys accumulate on `github-deployer`'s OS Login profile
until its size limit breaks deploys. Listing them failed: impersonating the account was denied
(`iam.serviceAccounts.getAccessToken`).

## 45. The browser cannot fetch YouTube transcripts, and YouTube failures are unlogged (2026-09-11)

🟢 **Measured:** with `Origin: https://gyaan-sarthi.duckdns.org`, the YouTube watch page returned 200
with no `Access-Control-Allow-Origin`, and the `youtubei/v1/player` preflight returned 403, so the
web page cannot fetch transcripts from the user's IP. From the production container,
`list()` + `fetch()` for one video succeeded (61 snippets), as it did from a home IP. Production logged
`/index/youtube` as 503, 200, 200, 503, 503 between 15:28 and 15:37 UTC. A 503 means no video was
indexed (`ingest_youtube` raises `RuntimeError` → 503; since `63fd550`, only when none was already in
the library either, and which build served these requests is not recorded here). The skip reasons
go only to the browser (`api.py` has no logger calls), so the logs cannot say whether YouTube blocked
them. ⚪ A temporary, volume-triggered block after the 15:31 import fits the pattern but is unconfirmed.

## 46. A client disconnect does not cancel a running import (2026-09-12)

🟢 **Measured locally:** the real `api:app` under Uvicorn 0.52.3 / Starlette 1.6.0 with a 4 s stub
import. `curl --max-time 1` gave up (exit 28), yet the server still logged the import finishing, the
code after `await` running, and the ingestion slot being released. No `CancelledError` was raised.
So refreshing the page mid-import neither stops a YouTube import nor leaks the slot, and the per-user
job registry needs no `asyncio.shield`. Probe script: session scratchpad, not in the repo.
⚪ **Not measured:** the same behavior through Caddy in production. Uvicorn, not the proxy, decides
whether the handler is cancelled, so it is expected to hold.

## 47. Import progress is process-local and upload jobs are driven by the browser (2026-09-12)

🟢 **Repo-verified:** `index_jobs.py` keeps one job per `user.uid` in a dict behind a
`threading.Lock`. That is valid only because the Dockerfile runs a single Uvicorn process; adding
`--workers` would give each worker its own registry, and "one import per user" would silently break
(Redis would fix it). The conflict check runs as a FastAPI dependency, which resolves before the
`_rate_limited` wrapper, so a second tab gets `409` without spending an `ingest` token. The atomic
`index_jobs.start()` still decides races, which matters for admins, who skip the global slot. Upload
jobs are marked abandoned after 5 idle minutes. A request carrying the job's `job_id` counts as
activity even when it is then rate limited, and the timer pauses while an `/upload` is in flight, so
busy retries and long OCR runs are not mistaken for a closed tab. **Tradeoff:** a tab closed
mid-upload blocks that user's next import for up to 5 minutes.

**Revised 2026-09-16 (🟢 code-verified):** production ingestion now uses Redis-backed RQ jobs and a
dedicated single `index-worker`; API routes return `202` after uploads are persisted, and the worker
owns the ingestion concurrency lease. The frontend submits folder files as independent jobs, so a
closed tab cannot strand a parent batch lock. The old process-local/parent-job behavior above is
retained only as historical context.

**Revised 2026-12-10 (🟢 repo-verified):** that worker was reverted (`44b24f8`); `index_jobs.py` is
gone on the `aws` branch, and `/upload` again indexes inside the request and returns `201`. See §60
for the progress store that replaced it, which carries the same single-process caveat.

## 48. Local Chroma state limits horizontal scaling (2026-09-16)

🟢 **Repo-verified:** `docker-compose.production.yml` mounts `./chroma_db`, uploaded `./data`, and
SQLite conversation state from one VM. Redis job state and rate limits are shareable across API
replicas, but Chroma/SQLite and the local files are not a shared multi-VM data plane. Keep one
ingestion worker until the vector store, conversation store, and document storage move to managed
shared services; scaling API containers alone is safe only within the same VM and shared filesystem.

## 49. Upload streaming must publish atomically (2026-09-16)

🟢 **Code-verified:** `/upload` streams multipart bytes to a unique hidden `.part` file, flushes and
fsyncs it, then creates the final path with a no-overwrite hard link before enqueueing extraction and
embedding. A failed or oversized transfer removes the partial file; a same-path race never overwrites
the first completed upload. This keeps large uploads out of API memory and prevents a crash from
turning an incomplete file into an indexable document.

## 50. Chroma queries must not overlap persistent writes (2026-09-21)

🟢 **Production-verified:** while the RQ worker was upserting 395 chunks into the host-mounted Chroma
collection, the API returned `chromadb.errors.InternalError: Error executing plan: Internal error: Error
finding id` from `collection.query()`. Metadata reads and a vector probe succeeded after the worker became
idle, so the failure was transient concurrent access rather than an empty collection. The API and worker
now serialize Chroma operations with a shared file lock, and this specific transient error is reported as
retryable `503` instead of `500`.

## 51. Local folder indexing is blocked by external OCR authorization (2026-09-21)

**Issue:** indexing `data/Swadhyay Sadan` failed first with a Chroma SIGSEGV and then stopped on
Google Vision `ServiceUnavailable` errors while processing an uncached 1,264-page PDF.

🟢 **Findings:** the folder contains 342 supported PDFs; 59 currently match indexed content
fingerprints. The Chroma crash was reproducible in `collection.count()` and traced to persisted HNSW
metadata with `dimensionality=None`, alongside a malformed SQLite FTS5 index. Moving the HNSW pickle
aside and rebuilding only the FTS5 index restored safe reads (`count=32,816`); no document or vector
rows were deleted. The OCR failure was DNS resolution for `vision.googleapis.com` inside the sandbox,
not a PDF parse failure.

**Remaining blocker:** finishing the remaining files requires explicit authorization to transmit
their contents to Google Vision and the embedding service, or a deliberate switch to local Tesseract
OCR. The interrupted run did not force or reset existing documents.

## 52. Chroma HNSW segment was truncated during local recovery (2026-09-21)

**Issue:** while resuming folder indexing after removing the corrupt HNSW metadata pickle, the
persisted vector segment changed from approximately 387 MB / 32,618 elements to 1.2 MB. The
indexing process was stopped before further writes.

🟢 **Findings:** SQLite remains intact (`PRAGMA integrity_check=ok`, 32,816 embedding rows and 199
queued operations), and metadata reads still work. A zero-vector probe now returns only vectors from
the active `473362c77333` document, so the previous HNSW vectors are not currently searchable. No
backup of the original binary segment exists in the local workspace; the SQLite backup cannot restore
those vector bytes. Recovery requires restoring the original HNSW directory or re-embedding the
stored document texts before any further indexing.

## 53. Chroma preflight now fails closed on unsafe persisted segments (2026-09-21)

🟢 **Code-verified:** `chroma_lock.validate_chroma_store()` now runs before
`PersistentClient` opens an existing collection. It checks SQLite `quick_check`, confirms that a
non-empty collection has HNSW metadata, validates a positive dimensionality, and compares it with
SQLite's collection dimension. Invalid stores raise an actionable `ChromaStoreError` instead of
entering the Rust loader. Five focused preflight tests and the full 197-test suite pass.

## 54. Citation labels must match the grounding prompt (2026-09-21)

🟢 **Code-verified:** the answer prompt used an exact source/location label that was not included in
the returned source metadata. The frontend therefore could not resolve some valid citations and showed
the raw `⟦...⟧` marker instead of a numbered citation. Source serialization now preserves that exact
`citation_label`.

## 55. The production e2-micro ran out of memory during API startup (2026-09-24)

🟢 **Production-verified:** the 953 MiB VM had no swap and repeatedly OOM-killed `uvicorn`, leaving
Caddy `/api/health` at 502. A 4 GiB swap file on the existing disk restored healthy containers and
HTTP 200; startup exceeded the release script's former 120-second wait. The ownership migration also
fetched all Chroma metadata at once, so its reads are now paged.

## 56. Docker does not copy local environment files into the image (2026-10-23)

🟢 **Repo-verified:** `.dockerignore` excludes `.env` and `.env.*` from the Docker build context,
while Compose supplies `.env.production` to the backend at runtime through `env_file`. A successful
API-key test from the host's `.env` therefore does not verify which key the running container uses.

## 57. Production Caddy is restarting with no public web listener (2026-10-24)

🟢 **VM-observed:** backend, frontend, and Redis report healthy, but the Caddy container is
restarting and the VM has no listener on ports 80 or 443. Direct access to the VM IP therefore
fails before reaching the application.

🟡 **Hypothesis:** `.env.production` sets `APP_DOMAIN` and `API_DOMAIN` to the same hostname, while
`Caddyfile` declares separate site blocks for both. Check Caddy logs to confirm whether the
duplicate site address is the startup error; the app-domain block already proxies `/api/*` to the
backend.

## 59. YouTube transcript errors hide HTTP status in library exceptions (2026-10-24)

🟢 **Dependency-verified:** the installed `youtube-transcript-api` maps HTTP 429 to `IpBlocked` and
wraps other HTTP errors in `YouTubeRequestFailed`, storing the status in its `reason` text. Retry
classification must handle both the named rate-limit exception and the wrapped 503 status.

## 60. Upload progress: the screen "froze" because of the dialog, not the server (2026-12-10)

🟢 **Repo-verified:** `/upload` already ran OCR and embedding via `run_in_threadpool`, so the API
stayed responsive. The freeze was the frontend: a full-screen `.modal-backdrop` stayed up with Cancel
disabled until every file finished. Fix: an `uploadJob` state outside the dialog drives a header pill
(end of the "Ask your books" row); the dialog can be hidden and reopened by clicking the pill.

🟢 **Repo-verified:** one HTTP request answers only once, so page counts need a second channel. The
browser sends a `job_id` with `/upload` and polls `GET /upload/progress/{job_id}` →
`{stage, done, total}` (`reading` = pages, `embedding` = passages). An `on_progress` callback is
threaded through `extract_document` → `extract_text_from_pdf` → `_ocr_pages` and `index_chunks`.
The poll endpoint must NOT share the `ingest` concurrency lease, or its own upload makes every poll
"busy". The store is an in-memory dict, so it assumes one Uvicorn process (as §47). Evidence:
`tests/test_upload_progress.py` 5/5 pass. **Not done yet:** the header pill does not poll this
endpoint, so it still counts files, not pages.

🟢 **Repo-verified:** the full suite has 26 failures (16 fail + 10 error, Firebase/guest-auth tests)
that predate this work: identical failure list on the parent commit (190 tests) and after (195).

## 61. Closing the dev terminal orphaned the frontend and "disconnected" the library (2026-12-10)

🟢 **Repo-verified:** `dev.py` starts each child with `start_new_session=True` and stops them in a
`finally`, but handled only SIGINT/SIGTERM. Closing a terminal sends SIGHUP, which ended `dev.py`
without the `finally`; the children, in their own sessions, never got the hang-up. Observed: nothing
on port 8000, no `dev.py` process, a 9-hour-old orphaned `vinext dev` still serving port 3000, so
the page loaded but every library request failed. Fix: `dev.py` now treats SIGHUP like Ctrl+C; the
new `ShutdownTests` fails without it (`KeyError: SIGHUP`) and passes with it. SIGKILL still cannot be
caught. Recovery: `lsof -nP -iTCP:3000 -sTCP:LISTEN`, stop the leftover, restart.

⚪ **Hypothesis:** the backend died later than `dev.py`, when `.py` edits made Uvicorn's reloader
print "Reloading…" to the closed terminal. Not reproduced.

🟢 **Repo-verified:** `dev.py` binds `::1`, so `curl http://127.0.0.1:8000/health` fails (HTTP 000)
while `http://[::1]:8000/health` returns 200. Probe the IPv6 loopback before declaring it down.

## 62. Saving `.env` restarts the backend, which would kill an in-flight import (2026-12-10)

🟢 **Observed locally:** the dev log showed `↻ .env changed` → `■ Stopping FastAPI backend...` at
least 5 times (`.env` mtime 20:48:09); the saves were the owner adding a Google Cloud Vision key.
`dev.py` restarts the backend on any `.env` change, which ends any in-flight `/upload`.

🟢 **Observed locally (corrected same day):** `making-india-awesome-chetan-bhagat.pdf` (124 pages:
122 direct, 2 OCR → 471 passages, 24 batches of 20) had already finished: `/health` lists it with
471 chunks. An earlier note here said it was missing; that check ran while the backend was mid-
restart and the page showed "Connecting…". Lesson: check `/health`, not the UI, after a restart.
Embedding pace was ~1 min/batch with no 429/quota lines in the retained log (cause not established).

🟢 **Repo-verified (recovery):** an interrupted import is cheap to rerun: the OCR cache skips OCR,
and `index_chunks` resumes chunks whose id and `content_hash` are already stored.

## 63. Indexed documents whose PDF left `data/` return 404 (2026-12-10)

🟢 **Observed locally:** `/documents/the_difficulty_of_being_good_gurucharan.pdf` → 404 "Document
not found." `/health` lists it (560 chunks), but the file exists only in `~/Downloads`.
`resolve_data_document` serves only from `data/` (and `INDEX_FOLDER_ROOTS` is `data/`), so the file
was in `data/` at indexing time and later left it. 5 of 27 file-backed library entries are in this
state (Gurucharan, `CIL.pdf` ×2, a résumé ×2), all present in `~/Downloads`. `data/` is
git-ignored, so `git stash -u` cannot have removed them. Fix: copy the file back into `data/`.
The index does not notice a missing source, so the UI still offers the broken link.

## 64. OCR.space is the default OCR backend; Engine 2 beats Engine 3 for Hindi (2026-12-10)

Context: a Google Cloud Vision port (API-key auth) was tried and fully reverted the same day; its
key returned `403 PERMISSION_DENIED`. OCR.space replaced it.

🟢 **Measured locally**, page 2 of `027. Bhagya Likhne Ki Kalam - Karm.pdf` (Hindi, 300 DPI):

| | Engine 2 | Engine 3 |
|---|---|---|
| Time | 2.6 s | 8.8 s |
| Errors seen | one stray `米` | `पुनर्रस्थापना` (doubled र) |
| Output | plain text | Markdown (`# **…**`), which would pollute chunks |
| Free quota | 25,000/month | 1,000/month |

Engine 2 is the default (`OCR_SPACE_ENGINE`). The grayscale PNG (141 KB) was smaller than JPEG
q85 (402 KB) for this clean scan, so PNG is sent when it fits and JPEG/downscaling is only the
fallback for the free plan's 1 MB limit.

🟢 **Repo-verified:** `_PermanentOCRError` makes `_with_retry` fail fast on a rejected key, quota, or
validation error (the Vision 403 had been retried 4×, ~16 s). Timeouts (`FileParseExitCode -20`),
429 and 5xx are retried. OCR.space returns `\r\n`; normalised to `\n`. Evidence:
`tests/test_ocr_space.py` 9/9; full suite 205 tests with the 26 pre-existing failures; one real
page through `_ocr_page` in 2.5 s.

⚪ **Quota risk (from the docs, not hit yet):** the free plan allows 500 requests/day per IP, and
`_verify_text_layer` spends 3 OCR calls on every PDF, so a large scanned book can exhaust a day.

## 65. Memory on the 2 GB AWS VM (t4g.small), first measurement (2026-12-15)

🟢 **Measured on the VM** (`ec2-user@52.62.221.119`, read-only `free -m` + `docker stats`),
stack up for 2 minutes, no user traffic:

- Amazon Linux 2023, **aarch64** (Graviton), 2 vCPU. Usable RAM is **1,840 MB**, not 2,048.
- A 2 GB swap file already exists (unused). `free`: 1,000 MB used, **699 MB available**.

| Container | RAM |
|---|---|
| backend (uvicorn) | **765 MiB** |
| frontend (node + `npm run start` wrapper) | 135 MiB |
| caddy | 19 MiB |
| redis | 11 MiB |

The backend is ~275 MiB above the estimate (~200 MB imports + ~290 MB HNSW index for 23,623 ×
3,072-dim vectors).

🟢 **Measured on the VM, one `/ask` from inside the backend container** (status 200, 24.8 s;
`memory.peak` read from the container's cgroup):

| Backend | now | peak since start |
|---|---|---|
| Before any query (up 4 min) | 765 MiB | **1,074 MiB** |
| After one query | **1,113 MiB** | **1,261 MiB** |

VM after the query: 1,298 MB used, **401 MB available**, swap 36 MB in use.

- The first query added ~350 MiB that stays. That matches the ~290 MB index, which suggests
  Chroma loads the index lazily on first use (inferred from the size match, not proven).
- ⚪ Unexplained: the backend already peaked at 1,074 MiB during startup, before any query.

Doc mismatch: `deploy/README.md` assumes an Ubuntu VM and user `ubuntu`; this VM needs `ec2-user`.

🟢 **VM state ~20 min later, idle** (still the October images): backend **1.27 GiB**, swap
**727 MB** used (was 36 MB), 418 MB available. Public site HTTP 200 in 1.3 s, but
`GET /api/health` took **24.7 s**: it runs `get_stats` over all **24,528 chunks** on every call.
The health response also lists every document name to anyone who can reach the URL.
- The index holds duplicate copies of some books under two names (e.g. `CIL.pdf` and
  `data/CIL.pdf`, `SRIMAD-BHAGAVAD-GITA.pdf` 857 chunks and `data/SRIMAD-BHAGAVAD-GITA.pdf` 240),
  so part of the index memory is spent on duplicates.

🟢 **VM resized to `t4g.medium` (4 GB)** (instance metadata; booted 2026-12-15 01:02). After
restarting the October images with `up -d --no-build`: all 4 containers healthy, site HTTP 200
in 1.2 s, **1,973 MB available**, swap 0. An image rebuild of `b054558` was started and
cancelled, so the running app is still the October code.

## 66. YouTube metadata: one cheap listing call, but playlist videos lose their upload date (2026-12-15)

🟢 **Repo-verified (code read):** `ingest_youtube` makes **one** `yt-dlp` `extract_info` call per
URL with `extract_flat="in_playlist"`, so a playlist or channel is listed without opening each
video's page. Already-indexed videos are skipped before any network call; captions come from the
free `youtube-transcript-api` first (2 requests: list, then fetch), paid fallbacks only after.

🟢 **Measured in the Mac index** (chunks by `video_id`):

| Source | Chunks | With `upload_date` |
|---|---|---|
| Single video URL (full extraction) | 739 | 739 (100%) |
| Video from a playlist (flat listing) | 505 | **89 (18%)** |

Flat listing is the cost: its entries usually carry id, title and duration but not the upload
date. 🟢 **Tested from the AWS VM (2026-12-15), inside the backend container:** YouTube blocks both
free paths. `yt-dlp` → `Sign in to confirm you're not a bot`; `youtube-transcript-api` → IP ban
(its error suggests proxies). So on the VM, playlists/channels cannot be listed, and captions
depend entirely on the paid fallbacks (`YOUTUBE_TRANSCRIPT_AI_API_KEY`, `SERPAPI_YOUTUBE_KEY`).
🟢 **Why the fallbacks don't help on the VM:** the running October image has **0** lines of
`_fetch_with_transcript_ai` / `_fetch_with_serpapi`; the code arrived later (`b054558` is on disk,
not built). The keys do reach the container. Called directly from the container, both services
work: youtube-transcript.ai HTTP 200 (9 requests left today), SerpApi HTTP 200 with 467 segments.
Fix: rebuild the backend image. Neither fallback can list playlists or channels.
**Done 2026-12-15:** backend image rebuilt from `b054558` and only the backend recreated
(`up -d --no-deps`); healthy, fallback code present (4 matches), site HTTP 200. Frontend is still
the October image. ⚪ Not yet tested: a real YouTube ingest through the app.

## 67. Chat "Request failed (500)" on the VM is Gemini overload, not the VM (2026-12-15)

🟢 **From the VM backend logs:** every 500 on `POST /ask` ends in
`google.genai.errors.ServerError: 503 UNAVAILABLE ... This model is currently experiencing high
demand` (`gemini-3.5-flash-lite`), raised at three call sites: `generate_queries`
(`retrieval_pipeline.py:135`), `rerank_candidates` (`:267`) and the final answer
(`rag_engine.py:446`). A request between them returned 200, so the failures are intermittent.
`llm_client.get_client()` sets no retry, so one 503 fails the whole question, and the API turns
it into a generic 500.

🟢 **Fix (repo-verified):** `get_client(retry=True)` retries 500/502/503/504 inside the SDK
(4 attempts, ~1/2/4 s), used only by `rag_engine` and `retrieval_pipeline`; the indexer and OCR
keep their own loops. Query planning and reranking now catch `APIError` (was `ClientError`, 4xx
only), so a 503 falls back to the original query / RRF order. A 5xx on the final answer becomes
HTTP 503 "The AI model is busy right now. Please try again in a minute." (the frontend shows the
API's `detail`). `tests/test_gemini_overload.py` 7/7; full suite 212 tests, the same 26 failures
as without the change.

## 68. Free-tier embedding quota counts each batched text as one request (2026-12-16)

🟢 **From the 429 payload** (chunk-size sweep, `experiments/chunk_size/sweep.py`): the limit hit
was `generativelanguage.googleapis.com/embed_content_free_tier_requests`, **limit 100 per minute**,
Gemini Developer API free tier. The run sent 30 questions in one call, then 50-chunk batches, and was
throttled within the first minute: two or three calls cannot reach 100 unless **every text in a
batch counts as one request**. So batching saves round trips but not quota here.
This is a different backend from §10 (Vertex, ~100K tokens/min); §10's numbers no longer describe
the app, which now uses only `GEMINI_API_KEY`.

🟢 **Daily cap confirmed by a second 429 the same day:** same metric name, `limit: 1000`,
description "Embed content requests per day limit exceeded on Free Tier", retry hint 18h6m (the
reset is midnight Pacific). So any job embedding more than ~1,000 texts per day cannot finish, and
the quota is per Google project, so a long local job can starve the deployed app's query embeddings.

🟢 **Bug: `indexer._is_daily_quota` misses this cap.** It looks for `per_day`/`daily` in the
*metric name*, but the free tier uses one name, `embed_content_free_tier_requests`, for both the
per-minute and the per-day limit; only the *description* says "per day". So the fail-fast never
fires, and `_embed_batch` obeys the server hint instead: it slept 65,179 s (18 h) in place. An
upload that hits the daily cap in the app would hang the same way rather than fail.

🟢 **Fixed (2026-12-17).** `_quota_info` now also collects the payload's wording (`str(exc)`, the
error message, each violation's `quotaId` and `description`) into `info["text"]`, and
`_is_daily_quota(info)` checks it for "per day" as well as the metric name. Two safety nets cover
wording Google may change later. A retry hint over 300 s also counts as a long window and fails fast
(per-minute hints were 16 s). No single retry sleep can exceed 120 s (`_MAX_RETRY_SLEEP_S`).
`tests/test_embed_quota.py` builds fake 429s from the real per-minute and per-day wording. With the
old code, the daily test did fail: it slept 65,179 s on every attempt and ended with the misleading
"per-minute quota has recovered" message. The full suite shows 5 other failures in
`test_conversation_memory` and `test_source_navigation`. The old code fails the same 5, so they are
unrelated and were already there.

🟢 **Work-loss bug in the sweep:** `embed()` saved its cache only after a whole chunk size finished,
so a throttled or capped run discarded every batch it had already paid for (same pattern as §10).

## 69. Firebase sign-in restored on `aws`; guests read the shared library with citations (2026-12-17)

🟢 **Repo-verified:** `main` still had the complete Firebase setup; `aws` is `main` plus 45
commits, and one of them (`9faf53e`) removed Firebase **and** switched Gemini to the Developer API
in the same commit. So `git revert` would also have brought back the old Vertex code. Auth was
restored file by file instead, leaving the Gemini changes untouched.

🟢 **Access rules now enforced by the API** (`_readable_owner_ids` / `_corpus_owner_id` in `api.py`,
filters in `owner_scope.py`):

| Who | Reads | Writes to | History |
|---|---|---|---|
| Guest | shared library, **with citations** | — | not saved |
| User | shared + own uploads (Chroma `owner_id $in [...]`) | own corpus | own only |
| Admin (`admin` claim) | shared | shared | own only |

A real in-memory Chroma test confirms the `$in` filter returns shared + own rows and not another
user's. In the browser (dev server, no Firebase keys), a guest saw all 69 shared documents, opened
a shared PDF (200), got a cited answer (`panchatantra.pdf` pp. 40–42), and was refused
`/conversations`, `/upload`, and web search (401). The signed-in path is covered by unit tests
only, until Firebase keys are configured.

🟢 **Data-loss trap removed:** single-user `conversation_store._ensure_schema` ran
`UPDATE conversations SET owner_id='single-user' WHERE owner_id != 'single-user'` on **every
connection**. With real users it would merge everyone's chats into one account. Any Firebase-era
owners on the VM were already rewritten by it. Now only pre-auth owners (`single-user`,
`local-user`, empty) move, and only to `LEGACY_ADMIN_UID` when set.

🟢 **Guests behind Caddy shared one rate-limit bucket:** uvicorn trusts `X-Forwarded-For` only from
`127.0.0.1` by default, so every guest appeared as Caddy's container IP (10 asks/min shared by all
guests). The backend now runs with `--forwarded-allow-ips '*'`, which is safe only because its port
is unpublished and Caddy overwrites the header.

🟢 **Firebase Admin on AWS needs a service-account key** (Firebase docs: session cookies "can only be
generated using authorized service accounts"; verification needs only the project ID). It is a
Compose secret at `secrets/firebase-admin.json`; `secrets/` was not in `.gitignore` or
`.dockerignore` and now is in both.

🟢 **Test baseline:** before this change 26 tests failed (the tenancy tests were written for
Firebase); after it, 219/220 pass. Still failing, unrelated: `test_citations_use_one_exact_retrieved_label_each`
expects prompt wording replaced on 2026-10-24 (`c9abb5e`). Also pre-existing: `npm run lint` crashes
inside `eslint-plugin-react` under ESLint 10 (`getFilename is not a function`) on any file.

🟢 **Local data gap:** `CIL.pdf` (and possibly others) is indexed but absent from local `data/`, so
its source link returns 404 — the case S3-as-source-of-truth is meant to remove.

🟢 **Cross-user file leak caught in review, fixed in the follow-up commit:** opening `/documents` to
guests exposed an old fallback. A shared-library lookup that misses retries against all of `data/`,
so `GET /documents/users/<sha256(uid)>/notes.txt` (with or without a `data/` prefix) returned another
user's private upload to guests and other users (test: all four requests 200). It was harmless on
`main` only because `/documents` required sign-in. Fix: a file under `data/users/` is returned only
when it lies inside the folder of the owner being looked up. The first attempt checked whether the
*lookup root* was under `users/`, which failed because the shared library's own folder is also
`data/users/<sha256("__shared_corpus__")>` when Firebase is on.

## 70. Real Google sign-in verified locally; sign-out left the last chat on screen; dev.py orphans its servers (2026-12-17)

🟢 **Real sign-in works end to end** (dev server, project `gyaan-sarthi`, a real Google account
signed in through the browser pane):
- `/auth/me` returned 200 with a 28-character Firebase UID; `is_admin` was `false` before the grant.
- `document.cookie` did not contain `sarthi_session`, so the session cookie is `HttpOnly` and page
  JavaScript (an XSS payload) cannot read it.
- A signed-in user saw "Your library" (shared + own) and an empty history; the 3 old chats were
  still owned by `single-user`, i.e. isolation held.
- `grant_admin.py <uid>` (read-only) showed `admin claim: False`; `--grant` set it to `True`. Claims are
  copied into the session cookie when it is minted, so the role takes effect only after signing in
  again (or when the 5-day cookie expires): stateless verification trades instant role changes for
  no per-request Firebase lookup.
- Setting `LEGACY_ADMIN_UID` and restarting moved all 3 `single-user` chats to that UID (SQLite
  count per owner before: `single-user|3`; after: `<uid>|3`) and they appeared in the history list.
- A fake ID token sent to `/auth/session` returned 401, and the server log showed
  `InvalidIdTokenError: Wrong number of segments`: a cheap check that Firebase Admin is configured
  (a missing project ID returns 503 instead), separate from the Google popup step.
- An early `/auth/me` 401 during the test was a race (it ran while the popup was still open); the log
  order showed the real `POST /auth/session` → 200 came after it.

🟢 **Setup pitfalls seen:** the console's JavaScript snippet (`apiKey: "…",`) had been pasted into
`.env`, which the env loader cannot read; it became `FIREBASE_PROJECT_ID` in `.env` and four
`NEXT_PUBLIC_FIREBASE_*` lines in `frontend/.env.local`. The downloaded service-account key was
`-rw-r--r--` (readable by every account on the Mac) and was changed to `600`.

🟢 **Sign-out left the last chat visible (cause and fix verified):**
after sign-out the page kept showing the open conversation, its citations, and any open passage
until a reload or "New chat". Server access had ended: the question asked right after `POST
/auth/logout` returned 200 as a guest and was **not** saved (the newest saved exchange is from
2026-10-24), so the browser no longer sent the cookie. Cause: the sign-out branch of the identity
effect in `chat-workspace.tsx` cleared the history list and modes but never `conversations`,
`activeSources`, or `passageViewer`, which can hold passages from private uploads. The fix clears
them on the signed-in → signed-out transition only, so a guest's in-tab chat is never wiped.
🟢 *Verified in the browser:* the server log shows `POST /auth/session` 200, then
`GET /conversations/<id>` 200 (a saved chat opened), then `POST /auth/logout` 204; afterwards
the page showed 0 messages, the empty welcome view, "Guest session", and `/auth/me` 401.

🟢 **"Port 8000 is already occupied" after stopping the dev server: `dev.py` orphans its children.**
`dev.py` starts uvicorn (reloader + worker, both holding the `:8000` socket) and `npm run dev`
(vinext on `:3000`) with `start_new_session=True`, so each runs in its own process group and no
signal aimed at `dev.py` reaches them; only its `finally:` cleanup stops them. Measured with a
0.1 s port/PID monitor:

| How `dev.py` stopped | Children | Ports |
|---|---|---|
| Graceful (app stop → `SIGTERM`) | all exited; logs show "■ Stopping …" for both | free 0.3 s later, when `dev.py` exited |
| `kill -9` on `dev.py` only | all 5 survived (reloader, worker, helper, npm, vinext) | `:8000` and `:3000` still held 9 s later, with no owner left to stop them |

This matches the earlier "stopped by the app 1 h 34 min ago" message followed by `preview_start`
"reused" a still-running server. Separately, the orphaned uvicorn worker took about 8 s to exit
after `SIGTERM` (state `U`), during which the reloader kept `:8000`, so a quick restart also fails.
⚪ *Planned fix:* a pipe-based watchdog that stops both process groups when `dev.py` dies for any
reason (`PR_SET_PDEATHSIG` is Linux-only, so it cannot be used on macOS).

## 71. Question-first eval batch: 58 → 72 questions; Chanakya Niti is indexed as unreadable text (2026-12-17)

Corpus at time of writing: **23,623 chunks, 69 documents** (local `chroma_db`, `hindi_textbook`).
The 58-question set covered 9 of them; nine large documents had **no** questions (Upanishads 2,345
chunks, Dharma Sastra 1,500, maha08 1,421, Manusmriti 1,030, Chanakya Niti 997, maha09 930,
Difficulty of Being Good 560, Making India Awesome 471, Upayogi-Chikitsa 395), about 40% of the index.

🟢 **Method: question first, evidence second.** §10 and §12 showed that questions written from a
passage leak that passage's words. This batch reverses the order: 18 questions were drafted from
what each book is known to cover, before any search; evidence was then looked up in the indexed
chunk text. A question with no evidence was **dropped, not reshaped** to fit a passage.
Result: **14 of 18 kept** (11 answerable, all `hard`; 3 unanswerable, all `adjacent`).
`verify_questions.py`: **72 / 72 ok**. `check_leakage.py`: **0 of the 11 new questions leak**.

| dropped draft | why |
|---|---|
| chan-01-hi, chan-02-en | Chanakya Niti text is unreadable (below) |
| dhs-01-en (who is barred from a shraddha) | no passage answers it; 5 phrasings searched |
| yt-04-en (HIIT results) | the "15 Minutes of Daily HIIT" video is about pranayama; the title is clickbait |

One kept question, `yt-03-hi`, was **reworded after** seeing the evidence (the video gives no 7-day
method; it says which diseases respond in 7 days). Its `note` says so; read its score with that in mind.

🔴 **Chanakya Niti is indexed as unreadable text: 995 of 997 chunks.** `extraction_method` is
`direct`: PyMuPDF read the PDF's text layer, which uses a legacy (non-Unicode) Hindi font, so
`ȱवÖणु`-style characters were stored instead of Devanagari. OCR never ran, because text *looked*
present. A scan for Latin-1/Latin-Extended characters (≥5 per chunk) found it; Dharma Sastra's 322
hits there were a false positive (accented transliteration such as `S'ráddha`, which reads fine).
Retrieval over this book cannot work, and no eval question can measure it until it is re-extracted
with OCR. ⚪ *Planned:* a garble check in the indexer that falls back to OCR.

🔴 **Manusmriti is partly mis-mapped by the same mechanism, but more subtly**: `तििाह` for `विवाह`,
`िणों` for `वर्णों`. The scan above misses it (all characters are Devanagari). Two questions
(`manu-01-hi`, `manu-02-en`) keep the damaged text as evidence, so they measure retrieval over
degraded text on purpose. Unmeasured: how many other `direct` PDFs have this quieter form.

🔴 **`check_leakage.py` already failed before this batch:** 4 hard questions added after §12 leak
(`gita-04-hi-hard` names गीता, `hist-05-hi-hard` names अर्थशास्त्र, `arth-05-hi-hard` names कौटिल्य
and 3 keywords, `psych-01-en-hard` repeats 4 keywords). They were flagged by stems and tokens
that predate this change. Not fixed here.

⚪ The checkers were extended for the new books: `ABSENCE_TERMS` for `unans-15..17`, and source
stems (Upanishad, Manusmriti, Karna/Shalya Parva, Chanakya, Chetan Bhagat, …) in `check_leakage.py`.
⚪ **Not yet run:** `evaluate.py` on the new questions. Each question costs one embedding request
against the free-tier daily cap (§68); a 14-question subset run is the cheap first measurement.

## 72. Docker images: frontend 1.64 GB ships its dev toolchain; backend carries chromadb's Kubernetes client (2026-12-17)

Measured on the local `gyaan-sarthi-*:latest` images (built ~2 months earlier) with
`docker history` (size per layer), then `du` and `pip show` inside each image.

🟢 **Frontend 1.64 GB, of which the built site is ~4 MB.** `frontend/Dockerfile`'s runtime stage
runs `COPY --from=build /app ./`, so the 1.11 GB layer carries the whole build stage:
`node_modules` 1,051 MB vs `dist/` 4 MB. Largest: `@cloudflare` 249 MB (Wrangler/workerd, a local
dev tool), `next` + `@next` 410 MB, plus `typescript`, `vite`, `esbuild`, `rolldown`. There is no
`frontend/.dockerignore`, so `COPY . .` also sends local files into the build context.
⚪ *Expected:* copying only `dist/` into a static-server runtime stage gives ~20–60 MB.
⚪ *Unverified:* whether `next` is needed at runtime at all; the build output is Vite's `dist/`.

🟢 **Backend 1.33 GB:** `pip install` layer 732 MB, Tesseract + hin/san/eng packs 120 MB,
`python:3.12-slim` base ~160 MB. Largest packages: `kubernetes` 119 MB, `pymupdf` 114 MB,
`onnxruntime` 59 MB, `chromadb_rust_bindings` 52 MB, `numpy` + libs 68 MB, `yt_dlp` 25 MB.

🟢 **`kubernetes` is a transitive dependency we never use.** It is not in `requirements.txt`;
`pip show` reports `Required-by: chromadb`. The one `chromadb` package serves both embedded mode
(our `PersistentClient`) and the clustered server deployed on Kubernetes, so pip installs the
cluster client too. ⚪ *Hypothesis:* `pip uninstall -y kubernetes` after install saves ~119 MB
without breaking embedded Chroma; needs a rebuild plus a real query to confirm.

🟢 **`onnxruntime` must stay.** An initial guess said it was unused (Chroma's default local
embedder, while we embed with Gemini), but `pip show` reports `Required-by: chromadb, pymupdf`:
PyMuPDF depends on it too. Lesson: "our code never imports it" is not "safe to remove";
check `Required-by` first.

⚪ Sizes are uncompressed on-disk sizes; the registry/pull size is typically about a third.
The two images hold ~3 GB on a disk that was at 100% when measured.

## 72. Legacy-font Hindi passed the page router because Python calls its glyphs "letters" (2026-12-17)

🟢 **Root cause of §71's unreadable Chanakya Niti.** `text_quality.page_metrics` counts a character as
`junk` only if it is *not* `isalnum()`. The glyphs a non-Unicode Hindi font leaks (`ȱ`, `Ē`, `µ`, `³`)
are letters or digits to Python, and not ASCII, so they were counted as neither `junk` nor `latin`.
Page 88 measured `deva 80.6, latin 0.0, junk 1.2`: a "clean Hindi page". `choose_method` sent
**369 of 379** pages to `direct`. The whole-document OCR spot check (`_verify_text_layer`, §6) is
not a backstop here: it only re-checks pages the router already trusts, against a 0.4 threshold.

🟢 **Fix: a new `alien` metric**, the share of letters/digits that are neither ASCII nor Devanagari,
required `< 3%` on the Hindi branch only. Calibrated on every PDF's Hindi `direct` pages before
choosing the number: Manusmriti (the only other born-digital Hindi PDF) is **0.0%** on all 505 pages;
Chanakya Niti is **12.5% minimum, 20.5% median**. Every other PDF is scanned and never reaches this
branch. English pages are not judged by it, because accented transliteration (`S'ráddha`,
`Bráhmaṇás`, Dharma Sastra) is legitimate. After the fix: Chanakya Niti **379 / 379 → `ocr`**.
`tests/test_text_quality.py` pins all three cases with real corpus text.

🔴 **Not yet re-indexed.** The 995 bad chunks are still in Chroma; the fix only affects the next
extraction. Re-indexing costs about 379 OCR.space pages plus about 1,000 embeddings, which is the
whole free-tier daily embedding cap (§68), shared with any YouTube import running the same day.

🔴 **Manusmriti is still undetected, by design of this check.** Its mis-mapping stays inside the
Devanagari block (`तििाह` for `विवाह`), so `alien` is 0.0 and 505 pages stay `direct`. The OCR spot
check scored it 0.857 in August (§6) against a 0.4 threshold, so partial corruption passes that too.
⚪ No automatic detector is proposed: the gap between "clean" and "partly mis-mapped" Hindi is too
narrow to tune from one book. A per-document "force OCR" override is the honest fix.

⚪ **Duplicate documents still take up retrieval slots** (same content under two names): Gita
(`SRIMAD-BHAGAVAD-GITA.pdf` 857 chunks vs `data/…` 240: *different* counts, so not a clean
duplicate; unexplained), Bhagya Likhne Ki Kalam 81+79, CIL 64+64, bhagya-bada-ya-karm 30+30, and two
YouTube videos indexed under two titles (`nHW0G6y1Wyg` 16+16, `JSUsGatxlWg` 41+41). Removing a copy
costs no quota, but the eval's `expected_sources` lists both names, so it must be edited in step.

## 73. Duplicate documents: only 4 of 7 pairs are true duplicates; the Gita's full text has no file (2026-12-17)

Method: every chunk carries a `content_hash`, so two copies are identical exactly when their hash
sets are equal. Compared each `X` / `data/X` pair and each YouTube video id indexed twice
(read-only SQLite). All copies are owned by `__shared_corpus__`, so no user's private upload is involved.

| pair | chunks | shared hashes | pages (distinct, range) | file on disk |
|---|---|---|---|---|
| CIL.pdf | 64 / 64 | **64** (identical) | — | **neither copy** |
| Jateen_Resume.pdf | 6 / 6 | **6** (identical) | — | **neither copy** |
| YouTube `JSUsGatxlWg` (EN / HI title) | 41 / 41 | **41** (identical) | — | — |
| YouTube `nHW0G6y1Wyg` (EN / HI title) | 16 / 16 | **16** (identical) | — | — |
| Bhagya Likhne Ki Kalam | 79 / 81 | 2 | 33, p2–34 / 33, p2–34 | `data/` only |
| bhagya-bada-ya-karm | 30 / 30 | **0** | 12, p1–12 / 12, p1–12 | `data/` only |
| SRIMAD-BHAGAVAD-GITA (root / `data/`) | 857 / 240 | 227 | **424**, p1–428 / **116**, p1–119 | `data/` only (428 pages) |

🟢 **The two Bhagya pairs are the same pages OCR'd twice.** Both copies are 100% `ocr` over identical
page ranges, yet share 0–2 hashes: OCR output differs run to run, and one changed character changes
the hash. So they are duplicates in content but not in bytes, and a hash-only dedupe would have
missed them. Keeping the `data/` copy (the one with a file) loses nothing substantive.

🔴 **The Gita cannot simply be deduped.** The complete extraction (424 pages) is filed under
`SRIMAD-BHAGAVAD-GITA.pdf`, which no longer exists, so its citations hit the §63 404. The copy
backed by the real file, `data/SRIMAD-BHAGAVAD-GITA.pdf` (428 pages), was indexed for only 116
pages, probably an interrupted run. Deleting the root copy drops 72% of the book from retrieval;
deleting the `data/` copy leaves only chunks whose citations cannot open. Options: re-index
`data/` in full (~860 embeddings, about a day's cap, §68), or move the root copy's metadata
(`source_name`, `document_id`) to the `data/` name, which costs no embeddings but has not been
tried and touches document identity (§20, stored citations).

🔴 **CIL.pdf and Jateen_Resume.pdf have no file on disk under either name**, so their citations
404 whichever copy is kept. Separate from deduplication.

⚪ **Nothing deleted yet.** Each duplicate takes top-k slots from other evidence (§22). That matters
most for multi-passage questions, which need several distinct chunks in the top 5.

## 74. Deleting a document must happen inside the API process; one file can back two names (2026-12-17)

🟢 **Why an endpoint, not a script.** A script deleting from `chroma_db` would wait on the shared
file lock (`chroma_lock.LockedCollection`), but the running API keeps its *own in-memory* vector
index; it would keep serving deleted chunks, and its next write (an import) could persist that
stale state, the multi-process pattern behind §52. `DELETE /documents/{source}` runs the delete in
the API's own client.

🟢 **Scope: exactly one owner, never `None`.** The route uses `_corpus_owner_id(user)`: an admin
deletes from the shared library, anyone else only from their own uploads. Asking for a shared book
as an ordinary user is a plain 404, so the route does not even confirm the book exists. Guests: 401.
`/health` now marks each document `deletable` for the caller and strips the internal `owner_ids`.

🔴→🟢 **`remove_document` deleted by `document_id` alone.** It *found* the id within the owner's
scope, then deleted every chunk with that id regardless of owner. Unscoped legacy ids make a
cross-corpus match possible. The delete now filters on `document_id` **and** `owner_id`; the
unscoped CLI call (`app.py`) is unchanged.

🟢 **Files: never for the shared library.** `resolve_data_document` strips a leading `data/`, so
`027. Bhagya….pdf` and `data/027. Bhagya….pdf` resolve to the *same* file. Deleting the file
with the first (duplicate) entry would have broken citations for the copy being kept (§73). A
private upload's file is removed only when no remaining document of that user resolves to it, and
never when there are no per-user folders (Firebase unset → `data/` itself is shared).

🟢 **Verified:** 12 new tests (`tests/test_document_delete.py`); full suite 244 run, only the 5
failures already recorded in §68. On the live dev server as a guest: 69 documents, 0 `deletable`,
no `owner_ids` in `/health`, `DELETE` → 401, and the library shows 69 rows and 0 delete buttons.
⚪ *Not yet seen:* the admin view (needs a real sign-in) and an actual deletion.

🔴 **Editing backend files restarts the dev server's worker** (uvicorn `--reload`, the §62
mechanism for `.env`). Three edits in this change restarted it, which stops any import running in
it. The YouTube import begun earlier had written nothing yet (23,623 chunks before and after).
⚪ `npx eslint` crashes inside `eslint-plugin-react` (`getFilename is not a function`) on untouched
files too: a plugin/ESLint version mismatch that predates this change. `tsc --noEmit` passes.

🟢 **First real use (admin, via the app):** the four PDF duplicates are gone and the kept copies are
the `data/` ones (`data/CIL.pdf` 64, `data/Jateen_Resume.pdf` 6, `data/027. Bhagya…` 81,
`data/bhagya-bada-ya-karm.pdf` 30). Index: 23,623 → **23,444** chunks, 69 → **65** documents.
`verify_questions.py`: 72 / 72 ok afterwards.
🔴 **Both English-titled YouTube copies are still indexed** (41 + 16 = the 57-chunk gap from the
expected 23,387). Not a shared-id hazard: each title has its own `document_id`, so deleting one
cannot remove the other. Not URL encoding either: the exact stored names, encoded as the app does,
reach `remove_document` unchanged through the real route (TestClient, delete mocked). Cause
unknown; the server log of that session was not reachable.

## 75. Eval set reaches 102 questions over 34 documents (2026-12-17)

Batch 4, same method as §71 (question first, evidence second), drafted from document and video
titles plus `CIL.pdf` page 1 to learn its subject. Index at the time: 23,444 chunks, 65 documents.

🟢 **30 added → 102 total**: 56 hi / 46 en; 70 factual, 11 interpretive, 21 unanswerable;
20 easy, 61 hard. Documents covered: **16 → 34**; YouTube videos with a question: 2 → 14.
`verify_questions.py` **102 / 102** on the first run; `check_leakage.py` flags **0 of the 25 new
hard questions** (its 4 hard-tier leaks are the pre-existing ones from §71).

🟢 **Survival: 26 of 31 answerable drafts (84%)**; 2 more were excluded because their videos are
still indexed twice (§73). Dropped for lack of an answering passage, not reshaped:
| draft | why |
|---|---|
| yt-05 (easiest milk) | "हल्का… जल्दी पचेगा" refers to "this milk" without naming the animal |
| yt-09 (living in the present) | only the closing line matches; no method is given |
| yt-12 (epigastric pain) | auto-captions too garbled to name a treatment (`तू रब्बा हुआ मेरे को`) |
| yt-14 (Jwala ji) | the vlog never says what is worshipped there |
| dhs-02 (penance for liquor) | the liquor passages are about rebirth; the penance section is only in the contents |
Dharma Sastra has now failed question-first on 2 of 3 drafts: its 19th-century translation
vocabulary rarely matches a modern question's words.

🟢 **Three traps caught on the way.** (1) The first probe found evidence in `CIL.pdf` and
`027. Bhagya…` copies that had since been **deleted** (§74); evidence was re-found in the kept
`data/` copies, whose OCR text differs. (2) "calorie"/"कैलोरी" appear in 8 chunks, one of them a
food-labelling passage naming skim milk, so a bare-word absence check would have failed
`unans-20`; its terms are milk-specific. (3) `cil-02-en` names its own source ("Coal India"), so it
is tiered **easy**, and "coal india" is now a leakage stem.

⚪ **Tagged but not yet scored as multi-passage:** `yt-16-hi` (8 practices), `yt-19-hi` (list of
signs), `maha17-01-en` (who fell, and why: two passages), and the multi-document `bhagya-01-hi`
(two books). `evaluate.py` still counts one retrieved chunk as a full hit (§ batch-4 discussion);
an evidence-recall metric is proposed, not built.
⚪ **Not yet run:** `evaluate.py` on any of the 44 questions added today (about 44 embedding requests).

## 76. First full eval of the 109-question set: question-first questions score ~16 points lower (2026-12-20)

🟢 **Run:** `evaluate.py --pace 0.7` (retrieval only, `direct`, top-k 5), index 23,530 chunks / 70
documents, output `evaluation/results_20261220_k5.json` (not committed, like the August files).
No 429s at 0.7 s pacing. Overall: hit **0.907**, MRR **0.830**, source precision **0.795**
(86 scored, 23 unanswerable; latency 0.51 s/question).

| batch | n | hit | MRR |
|---|---|---|---|
| original 58 (passage-first, §10) | 44 | **0.977** | 0.907 |
| batch 3 (question-first, §71) | 11 | **0.818** | 0.677 |
| batch 4 (question-first, §75) | 26 | **0.808** | 0.731 |
| new videos (`e142e10`) | 5 | 1.000 | 1.000 |

🟢 **The question-first questions are ~16 points harder** on hit rate, and the original set barely
moved from August (0.974 hard, 1.0 easy). This is the §12 leakage effect measured directly:
removing the answer words from the question costs retrieval about one hit in six. Language split:
hi 0.957 vs **en 0.846**; most new English questions are cross-lingual (Hindi sources).

**8 misses, two kinds** (source precision in brackets):
- *Right book, wrong page* (5): `arth-03-en-hard` (1.00), `aip-01-en` (1.00), `dhs-03-en` (0.80),
  `gita-07-en` (0.40), `manu-02-en` (0.40). Retrieval found the document; page-level scoring
  is strict, and an answer can sit on a neighbouring page.
- *Wrong book* (3): `manu-01-hi` (0.00): the evidence is mis-mapped Manusmriti text (`तििाह`,
  §71), as predicted. `upan-03-hi` (0.00): the Isha verse. `cil-01-en` (0.00): "the maximum age
  limit for applicants" names no exam or organization, so the question itself is underspecified,
  a dataset defect rather than a retrieval one.

⚪ **Not measured:** refusals on the 23 unanswerables (needs `--generate`); `best_distance` alone
does not separate them: unanswerable 0.247–0.497, hits 0.127–0.339, and 41 of 78 hits sit above the lowest unanswerable distance. Multi-passage questions are
still scored as single hits.

## 77. Four of the five wrong-page misses were narrow ground truth; per-book pages added (2026-12-20)

🟢 **Method:** re-retrieved the five §76 wrong-page misses (5 embedding requests) and read the top 5
chunks of each. **Rule for widening ground truth**, fixed before any edit: *a page or source is
added only if its text answers the question on its own, judged by reading it, whatever rank
retrieval gave it.* Each change is stored in the question's `revisions` field with the quoted
sentence that justifies it, so the rule can be audited.

| question | finding | change |
|---|---|---|
| `arth-03-en-hard` | **real miss**: top 5 are horse and army-pay pages, none gives the 40-day elephant month | none |
| `aip-01-en` | p239 "Mind… becomes the cause of perception", p229 "Perceptual cognition involves… the senses and the mind" | +229, +239 |
| `dhs-03-en` | p264–265 are the list of a student's duties to his preceptor | +264, +265 |
| `gita-07-en` | verse 2.47 runs across p64–65; retrieval returned the p65 half | +65 |
| `manu-02-en` | Dharma Sastra p66 states it outright: "A father should protect… a husband… a son" | + that book, p66 only |

**Rejected under the same rule:** `dhs-03` p266 (says to treat the teacher's family "as he does
towards his preceptor" without stating the duties); `aip-01` p137 and p112 (mention manas, not its
role in perception); the Essence of Hinduism and Ancient Indian Psychology chunks for `gita-07`
(the question was written about the Gita).

🔴→🟢 **Scoring bug found while doing this:** `expected_pages` applied to *every* expected source, so
adding page 66 for Dharma Sastra would also have counted **Manusmriti's** p66, and p362 of Dharma
Sastra. New optional `expected_pages_by_source` gives a different book its own pages; questions
without it score exactly as before. Same rule in `verify_questions.py` (inline, so the verifier
stays offline). Test: `test_per_source_pages_do_not_leak_across_books`.

🟢 **Re-scored with real retrieval** (4 requests): `aip-01-en` rank 4, `dhs-03-en` 1, `gita-07-en` 2,
`manu-02-en` 1. Hit rate **0.907 → 0.953** (82 / 86). `verify_questions.py` 109 / 109.
⚪ **Page-level scoring is coarse:** `manu-02-en`'s rank-1 chunk is p66 verse (82) on household
duties; the answering verse (84) is rank 4. Same page, so it counts. A chunk-level check (evidence
text inside the chunk, as `inspect_misses` did with ★) would be stricter: the evidence-recall
metric planned next is that check.
⚪ **Not re-checked:** whether any of the 78 *hits* are the same kind of page-level false positive.

## 78. `cil-01-en` reworded to be answerable; still a real miss: "age" pulls in age-of-marriage content (2026-12-20)

🟢 Old: *"What is the maximum age limit for applicants?"*, with no exam or organization named, and
the notice's 30-year limit applies only to UR/EWS candidates. New: *"What is the upper age limit for
general-category candidates in the 2026 Management Trainee recruitment?"* It names the post (from
the notice heading "RECRUITMENT OF MANAGEMENT TRAINEES") and the category but **not** the
organization, so `check_leakage.py` still flags nothing new. Marked `reworded_after_eval` in its
`revisions`, like `yt-03-hi`.

🔴 **Re-scored (1 request): still a miss, now an honest one.** No `data/CIL.pdf` chunk in the top 5:
Ancient Indian Psychology p298 ×2, the *Right age for Marriage* video ×2, and an unreadable Chanakya
Niti chunk (p243, §72). The word *age* dominates the query embedding; "Management Trainee" and
"general-category" do not pull the recruitment notice up. **Not reworded again**: rephrasing until
it hits would fit the question to the retriever (§77's rule, applied to wording).
Hit rate unchanged at **0.953** (82 / 86). Candidates to try later on the *retriever* side: hybrid
keyword + vector search (BM25 would match "Management Trainee" exactly), or query rewriting.

## 79. Evidence recall: a chunk-level metric for multi-passage answers (2026-12-20)

🟢 **What it measures.** `retrieval_hit` asks "did a right *page* come back?" and stops at the first
one. `evidence_recall` asks "how much of the *answer* came back?": the share of a question's
evidence sentences found inside the text of a retrieved chunk. A question may list several in an
optional `evidence_set` (a list of practices, two halves of a story, two books); otherwise its single
`evidence` is used, so every answerable question gets the metric. Summary adds
`mean_evidence_recall`, `all_evidence_hit_rate`, and the same two for the multi-passage subset.
No existing metric changes.

🟢 **Validity precondition, checked before writing it:** chunk-by-chunk matching is only fair if each
evidence sentence sits inside one chunk; a sentence split across a chunk boundary would always
score 0. `verify_questions.py` could not see this, because it joins all of a page's chunks first.
Checked all 86 answerable questions: **86 / 86 inside a single chunk.** The verifier now checks
every `evidence_set` sentence and requires it inside one chunk (still 109 / 109).

🟢 **Stricter than page match, on purpose:** it does not credit §77's `manu-02-en` rank-1 chunk
(right page, verse 82, not the answering verse 84). Tests: 5 new in `tests/test_evaluate.py`,
including that case; 17 / 17 pass.

⚪ **Not yet used:** no question has an `evidence_set` yet, so `multi_passage_questions` is 0.
Candidates tagged in §75: `yt-16-hi`, `yt-19-hi`, `maha17-01-en`, `bhagya-01-hi`; plus
`upan-01-hi` (three boons, pp. 56/58/60) and `dhs-03-en` (pp. 264–265). Not yet run on real retrieval.

## 80. BM25 ported in memory; `cil-01-en` was an HNSW miss, not an embedding miss (2026-12-20)

🟢 **Ported** `bm25_index.py` from the unmerged `hybrid-search` branch (2026-09-07) as an in-memory
index rebuilt from Chroma (commits `ce95dac`, `b957e31`). Measured on 23,530 chunks: build 5.6 s,
search 60 ms, ~300 MB peak added (batched load; one unbatched `get()` added ~580 MB). The
September pickle file was synced from three indexer paths, but `dedupe_report.py` also deletes
chunks, so it could drift; rebuilding from Chroma cannot.
🔴→🟢 **Tokenizer bug in the September code:** its Devanagari range U+0900–U+097F includes the
danda । (U+0964), double danda ॥ (U+0965) and ॰ (U+0970), all category `Po`. `धर्म॥` and `धर्म`
were different tokens in **13,947 / 23,530 chunks**, so the September BM25 numbers (§39 on that
branch: hit 1.000 at weight 1.0) were measured with it. Fixed and tested.
⚪ The first `get_index` builds while holding `chroma_db_lock` (~5 s), blocking uploads meanwhile.

🔴→🟢 **§78's explanation was wrong.** It blamed the query embedding ("*age* dominates"). Brute-force
cosine over all 23,530 stored embeddings ranks `data/CIL.pdf` p7 **first at 0.260**, and the true
top 5 are all CIL.pdf (0.260–0.330). Chroma's HNSW (`ef_search` 100, `max_neighbors` 16,
`ef_construction` 100) returned a best of 0.418 and no CIL chunk even in its top 30. BM25 ranks p7
first, but the embedding had found it too; the approximate index lost it.

🟢 **The index is not out of sync:** querying HNSW with each chunk's own stored embedding returns it
in the top 10 for **23,527 / 23,530** chunks (all five CIL p7 chunks found). The loss happens only
for real queries, which lie away from stored points.

🟢 **HNSW vs exact on all 109 questions** (query vectors embedded once and cached, so both searches
use identical vectors; top 5):

| | n | mean recall@5 vs exact | all 5 found | none found |
|---|---|---|---|---|
| answerable | 86 | **0.974** | 82 | 1 |
| unanswerable | 23 | **0.835** | 18 | 2 |

Hit@5 on the 86 answerable: HNSW **82**, exact **83**. The only difference is `cil-01-en`; no
question hits under HNSW and misses under exact. So index loss explains **1 of the 4** remaining
misses; `arth-03-en-hard`, `manu-01-hi` and `upan-03-hi` miss under exact search too.
Far-away queries suffer most: `unans-11-hi` best distance HNSW 0.475 vs exact 0.372, which
matters to any distance threshold (the adaptive router's `ADAPTIVE_MAX_DISTANCE` is 0.45).
⚪ Duplicate chunks (same text under two names, §73) can tie: `yt-28-en`'s recall 0.2 with equal best
distances (0.292) may be HNSW picking other copies, not a real loss. Not checked.

## 81. Hybrid vs vector eval: decision rule, fixed before the run (2026-12-20)

**Setup.** `evaluate.py --top-k 5 --pace 0.7`, all 109 questions, run twice the same day on the same
index and dataset (`8beee87` questions): `--retrieval-mode direct` (HNSW vector) and
`--retrieval-mode hybrid` (vector top 30 + BM25 top 30, RRF weight 1.0, cut to 5). Each run embeds
the questions itself, so the two runs may differ slightly in query vectors.

**Hybrid becomes the default only if all of these hold:**
1. On the **question-first** questions (batches 3, 4 and the new videos: 42 scored), hybrid gets at
   least **2 more hits** than direct. One more is not enough: §80 showed exact search already gets
   one more (`cil-01-en`), so +1 could be just the index repair.
2. On the **original 44** scored passage-first questions, hybrid loses **at most 1 hit**.
3. Overall MRR does not fall by more than **0.02**.

Also reported, not part of the rule: source precision, evidence recall, per-language hit rate,
latency, and which side found each hit. **Caveats, stated now:** 42 questions is a small sample (one
question is 2.4 points); and the app answers through the adaptive/pipeline route, not `direct`, so a
pass here justifies wiring hybrid into that route and measuring it there, not flipping a switch.

🔴 **Result: hybrid fails all three conditions.** Direct reproduced the baseline (hit **0.9535**,
82 / 86). Files: `evaluation/results_20261220_k5_direct_v2.json`, `..._hybrid.json` (not committed).

| group | n | hits direct → hybrid | MRR direct → hybrid |
|---|---|---|---|
| original (passage-first) | 44 | 43 → **41** | 0.907 → 0.775 |
| question-first | 42 | 39 → **37** | 0.814 → 0.667 |
| all scored | 86 | 82 → 78 (0.907) | 0.862 → **0.723** |

Source precision 0.800 → 0.651; English hit rate 0.949 → 0.872; latency 0.51 → 0.60 s. Rule 1 needed
+2 on question-first and got −2; rule 2 allowed −1 and got −2; rule 3 allowed −0.02 MRR and got −0.14.
Ranks got worse on 26 questions and better on 4. **Hybrid is not made the default.**

🟢 **Gained 1:** `cil-01-en` (BM25 rank 1, §80). **Lost 5,** two kinds:
- *Right book, right page pushed out* (3): `ess-02-en`, `gita-05-hi-hard`, `aip-01-en`. Hybrid still
  returns only the expected book, but BM25's same-book chunks from other pages displaced the answer page.
- *Right book pushed out* (2): `upan-02-en` ("neti neti" matched English books; the Upanishad source is
  Hindi) and `gita-07-en` ("attachment", "results" matched Ancient Indian Psychology and Gurcharan Das).

🟢 **Why, mechanically:** with two lists at weight 1.0, RRF gives vector rank r and BM25 rank r the
same score, so the top 5 alternates between the lists. BM25 alone is weak here (the corpus is mostly
Hindi and most new English questions are cross-lingual), so its half of the slots displaces vector
hits that sat at ranks 2–5. Of hybrid's 78 hits, 51 were found by both sides, 26 by vector only,
**1** by BM25 only.
⚪ **Not tried:** a lower BM25 weight (e.g. 0.25–0.5) or BM25 only for English-script queries. Tuning
the weight on these same 86 questions would fit it to the eval set; a held-out split would be needed.

## 82. The query planner rewrites English questions only in English, even for Hindi sources (2026-12-20)

🟢 **Observed** (`generate_queries` with the real 70-document catalog; 3 Gemini text calls, no
embeddings): `upan-02-en` got 3 rewrites, `gita-07-en` 4, `arth-03-en-hard` 2. **All 9 are English**,
though the expected pages are Devanagari: Upanishad p275 100%, Gita p64 74%, Arthasastra p262 100%.
Useful additions do appear: source names ("Bhagavad Gita", "Kautilya Arthasastra") and Sanskrit
terms ("nishkama karma"). But `arth-03-en-hard`'s rewrites never infer *elephant*, the word the
hard question deliberately hides. `QUERY_PLANNER_PROMPT` asks to *preserve* Hindi/Sanskrit terms but
never asks for a rewrite in the sources' language, so the expanded route cannot bridge the
cross-lingual gap that §76 found behind most English misses.
⚪ Three questions only; rewrites are sampled from an LLM and may vary between runs. The pipeline's
retrieval on the 109 set is still unmeasured (§24 is the old 52-question set).

🟢 **The adaptive router almost never stays direct.** Applying `direct_confidence` to the 109 questions'
top-5 probes (cached query vectors, no API calls): **100 of 109 would be expanded** (78 answerable,
22 unanswerable). So the app's "adaptive" route is in practice the full rewrite + rerank pipeline,
with §24's ~4.5× latency on ~92% of questions. Which of the three conditions (distance ≤ 0.45,
margin ≥ 0.05, source concentration ≥ 0.60) rejects most questions was not checked.

## 83. Rewrite pipeline vs direct eval: decision rule, fixed before the run (2026-12-20)

**Question:** is the rewrite + rerank pipeline, which the app runs on ~92% of questions (§82), worth its
cost on the 109 set? **Setup:** `evaluate.py --retrieval-mode pipeline --top-k 5`, split into three
parts so a quota failure loses one part; stderr kept so silent fallbacks ("Query rewriting failed",
"Gemini reranking failed") are counted, and any question that fell back is re-run. Baseline: §81's
direct run (`results_20261220_k5_direct_v2.json`, 82 / 86, MRR 0.862).

**Main metric is hit@5 (first correct chunk at rank ≤ 5)**, because the pipeline returns 5–15 chunks
and direct returns 5. Hit over the full selection is reported, not judged.

**The pipeline is worth keeping as the app's main route only if all hold:**
1. Question-first (42 scored): hit@5 at least **+2** over direct (direct 39).
2. Original (44 scored): hit@5 loses at most **1** (direct 43).
3. MRR does not fall by more than **0.02** (direct 0.862).
Otherwise the recommendation is to expand less often (tighten the router), not to tune the planner on
these questions. Reported alongside: full-selection hit, mean chunks, latency, fallback count, and
the adaptive composite (direct rows for the 9 confident questions, pipeline rows for the other 100).

🔴 **Result: the pipeline fails rule 1.** Ran 13:43–14:02, **0 fallbacks** in all three parts (checked
that `retrieval_pipeline`'s warnings do reach stderr: no handler is configured, so `lastResort`
prints them). Files `evaluation/results_20261220_pipeline_part{1,2,3}.json` (not committed).

| group | n | hit@5 direct / pipeline / adaptive | MRR direct / pipeline / adaptive |
|---|---|---|---|
| original | 44 | 43 / 43 / 43 | 0.907 / 0.900 / 0.911 |
| question-first | 42 | 39 / **37** / 37 | 0.814 / 0.804 / 0.804 |
| all scored | 86 | 82 / 80 / 80 | 0.862 / 0.853 / 0.859 |

Rule 1 needed +2 on question-first and got **−2**; rule 2 (0 lost) and rule 3 (MRR −0.009) pass.
**No question gained**; lost `yt-10-hi` and `aip-01-en`; ranks better on 8, worse on 11. Latency
**0.51 s → 6.83 s (13×)**. Source precision unchanged (0.800 both). Full-selection hit 81 vs 82,
although the pipeline returned 6.01 chunks on average against 5.
⚪ Evidence recall 0.779 → 0.826, but over 6.01 vs 5 chunks, so it is confounded by selection size.
⚪ Two questions is within LLM sampling noise (rewrites and reranks vary run to run); the robust
reading is "no gain at 13× latency", not "the pipeline is worse". Answer quality and refusals on the
23 unanswerables, where reranking might matter, were not measured (needs `--generate`).
**Recommendation:** expand far less often (the router expands 100 / 109, §82). Not changed yet.

## 84. Per-step latency: LLM calls dominate; the follow-up rewrite was hidden in `retrieval_s` (2026-12-21)

🟢 **Repo-verified:** `rag_engine.ask_with_sources` started its clock before
`_contextualize_question`, so on follow-ups the rewrite LLM call was silently counted as retrieval.
It now has its own `contextualize_s`. `vector_retrieval_s` is also split into `embedding_s`
(Gemini) and `vector_search_s` (Chroma), and the API adds `history_s`, `image_generation_s`,
`save_s` and `request_total_s`. Admins see the breakdown under each live answer.

🟢 **Observed** (2 live questions in the dev app, both on the expanded route):

| Step | Q1 (first question) | Q2 (follow-up) |
|---|---|---|
| Follow-up check / rewrite | 1 ms (no LLM call) | **1.14 s** |
| Direct probe | 640 ms | 765 ms |
| Query planning (LLM) | 3.78 s | 4.94 s |
| Embed queries (Gemini) | 543 ms | 587 ms |
| Vector search (Chroma) | 126 ms | 133 ms |
| Fuse + rerank (LLM) | 1.13 s | 3.74 s |
| Generate answer (LLM) | 3.95 s | 10.15 s |
| Untimed remainder | 3 ms | 4 ms |
| **Request total** | **10.18 s** | **21.48 s** |

The three LLM calls (planning, rerank, generation) take 87% of Q1 and 88% of Q2
(93% counting Q2's rewrite call). The network embedding is ~4× the local Chroma search (Claude
had guessed 10× before measuring).
⚪ Two questions only; Gemini latency varies a lot between calls (generation 3.95 s vs 10.15 s).
⚪ Had Q1 taken the direct route (§82: rare in practice), skipping planning, the expanded
embed + search and the rerank would remove ~5.6 s of its 10.2 s, assuming generation time does
not change with the smaller direct-route context.

## 85. Hit rate 0.953 vs evidence recall 0.779: most of the gap is source-level scoring (2026-12-22)

🟢 **Computed from saved files, no new run** (`results_20261220_k5_direct_v2.json`, 86 answerable,
top 5). Every question has one evidence sentence, so evidence recall here is simply "was that
sentence in the top 5?".

| group | n | hit rate | evidence recall |
|---|---|---|---|
| all | 86 | 0.953 (82) | **0.779** (67) |
| easy | 22 | 1.000 (22) | 0.909 (20) |
| hard | 64 | 0.938 (60) | **0.734** (47) |
| 19 easy twins / 19 hard twins | 19 / 19 | 1.000 / 0.947 | 1.000 / 0.947 |
| `match: page` | 56 | 0.929 (52) | 0.857 (48) |
| `match: source` | 30 | **1.000** (30) | **0.633** (19) |

🟢 **15 questions hit without their evidence sentence.** 11 are `match: source` (any chunk of the right
video or book counts as a hit), so their 30 / 30 says "right source", not "right passage". The other 4
(`manu-02-en`, `aip-01-en`, `dhs-03-en`, `gita-07-en`) had pages added in §77 while `evidence`
kept the original sentence, so another valid passage scores 0.
⚪ **0.779 is therefore a lower bound on answerable context, not a 22% failure rate.** The 11
source-level questions have not been read to see whether a retrieved chunk answers them anyway.

## 86. Gemini now cites passage numbers; the server turns them into source labels (2026-12-22)

🟢 **Change:** passages are numbered in the prompt (`⟦1⟧ [book.pdf · … Page 82]:`) and rule 4 asks for
`⟦n⟧`. `resolve_numbered_citations` rewrites each number to `⟦source, locator⟧` before
`align_answer_sources` filters the list, so stored answers, history and the frontend keep one format.
Out-of-range numbers stay visible. Passages use `⟦n⟧`, not `[n]`, because books contain their own `[1]`.

🟢 **Two problems found by measuring the index first (23,530 chunks):**
- **5,179 of 8,702 book pages (60%) hold 2+ chunks**, so the rewritten label alone cannot say which chunk
  was cited. The helper also returns the sources with cited passages first, and alignment takes the first
  match. Remaining limit: if two chunks of one page are both cited, only the first is kept
  (🔴 not small: 25% of cited chunks, fixed in §87).
- **52 of 1,330 YouTube chunks** have an `H:MM:SS` timestamp that neither citation regex accepted, so
  they could never become a marker. Fixed in both.

🟢 **Live check, 6 questions** (`gemini-3.5-flash-lite`, direct top 5): 14 / 14 numbered citations were
in range, one number per pair, and resolved to a source. The unanswerable question was declined. A
"explain your previous answer in Hindi" turn, given unrelated passages on purpose, copied the earlier
named citation instead of numbering a wrong passage. 283 tests pass, including the prompt contract test
that had failed since `c9abb5e`.
⚪ **Not measured:** the old prompt on the same questions, so no improvement in rate is claimed; the
app's rewrite + rerank route; and whether each cited passage *supports* its claim (faithfulness).

## 87. Numbered citations on the first 52 questions: 108 / 108 valid, after fixing dropped same-page chunks (2026-12-22)

🟢 **Run:** first 52 of `questions_v2.json` (19 easy, 19 hard, 14 unanswerable), direct top 5,
`gemini-3.5-flash-lite`, one answer each. What to count was fixed before the run. Files
`evaluation/results_live_citations.json`, `..._live_old_prompt.json` (not committed). The key's limit is
per minute: 4 parallel calls hit 429 after 15 new answers; one start every 4.6 s had no errors.

| check | result |
|---|---|
| citations in range, one number per pair | 108 / 108 |
| answered (not declined) with no citation | 0 |
| cites an expected source / page | easy 19 / 19, hard 18 / 19 |
| wrong refusals | 1 (`arth-03-en-hard`: the page was not retrieved, so declining is right) |
| unanswerable flagged insufficient | 12 / 14 |

🔴→🟢 **18 of 73 distinct cited chunks (25%) were missing from the returned sources**, in 13 of 52
answers: two chunks of one page get the same label and `align_answer_sources` kept only the first.
§86 called this a small remaining limit; it was not. The helper now returns exactly the cited passages,
alignment keeps every current match, and neighbouring identical labels merge. Replayed on the saved raw
answers: 0 lost, 0 uncited added. Remaining limit: when both chunks of a page are cited in *different*
sentences, each marker shows both.

🟢 **Old prompt vs new, same 19 English questions and passages:** the server could not match **9 of 26** old
named citations to any passage (all used the label's " · " separator, which only the frontend accepts), and
15 of 26 fitted 2+ chunks. New: 0 of 36 unmatched, and each number names one chunk.

🔴 **Rule 3 is not reliable: English questions sometimes get Hindi answers.** New prompt 4 / 19
(`hist-03-en`, `hist-03-en-hard`, `unans-10-en`, `unans-12-en`), old prompt 2 / 19 (`hist-03-en-hard`,
`arth-03-en`). So it predates this change; one sample each is too few to say whether it got worse.
Hindi questions: 33 / 33 answered in Hindi. Not fixed.

🟢 **Both "answered" unanswerables are answered by the old prompt too.** `unans-10-en` (infant vaccines) is
a dataset defect: `Upayogi-Chikitsa.pdf` p25 does recommend smallpox vaccination in the first year (historical
advice, unsafe to present as current). `unans-14-en` says there is no forecast, then lists traditional rain
omens with citations, without setting the flag.
⚪ **Not measured:** faithfulness. A valid citation shows the passage exists, not that it supports the claim.

## 88. `evaluate_answers.py`: answer evaluation split into resumable `generate` and offline `score` (2026-12-22)

🟢 **Why split:** §87's 25% bug was fixed and rechecked for free because Gemini's raw text and passages
had been saved. `generate` stores exactly those after every answer; `score` re-resolves citations with the
current code. `evaluate.py --generate` does neither: it saves only at the end, and its `citation_accuracy`
can never pass the 30 of 86 answerable questions without an expected page and ignores the book name.
🟢 **Verified:** 10 offline tests (quota failure keeps saved answers, rerun resumes, settings never mix);
live `--limit 54` skipped the 52 §87 answers and generated 2. Scores on the 52 match §87.
⚪ `score` reports **91** citations where §87 counted **108**: neighbouring numbers that become the same page
label are now merged into one marker. Compare runs only when both used the same counter.

## 89. First faithfulness check: about 97% of claims supported, but the judge is weaker than its score (2026-12-22)

🟢 **Method:** `evaluate_answers.py judge` has a second call split each saved answer into claims and name the
passages supporting each. Code then checks that a *cited* passage is among them and that the judge's quote
is really in the passage. 13 declined answers have no claims and are skipped.

🟢 **Result** (41 of 54 saved answers, direct top 5, judge `gemini-3.5-flash-lite` with high thinking):
**111 / 114 claims supported (0.974)**, all 111 by a passage they cite; 38 / 41 answers fully supported;
114 / 114 judge quotes found.

🟢 **Judge tested on 18 claims with known verdicts** (`evaluation/judge_controls.json`): 10 clear, then 8 subtle.
| judge | right | missed |
|---|---|---|
| flash-lite, default | 16 / 18 | wrong speaker; present practice vs ideal |
| flash-lite, high thinking | **17 / 18** | present practice vs ideal |
| `gemini-3.8-flash` | 4 / 4 | then 503s and its free limit of 20 requests a day |
The default judge had scored 10 / 10 on the clear claims, which hid the weakness.

🔴 **Checked by hand: 26 answers, 74 claims.** Two were really not fully supported, and the judge found one:
- **Missed:** `panc-01-hi` says the friend who found the gold predicted gems; his *companion* did. The judge
  caught this error as a control but accepted it inside the real two-claim answer.
- **Caught:** `arth-01-hi-hard` adds "according to his need"; the passage says only "his strength".
- **2 false alarms:** `unans-10-en` (शीतला and चेचक both mean smallpox) and `panc-01-hi`'s first claim.
By hand 72 / 74 (0.973): the same figure as the judge's, but **not the same claims**. Neither error was an invented
fact or outside knowledge; both were small distortions of a passage that is correctly cited.

⚪ **Limits:** same model family writes and judges; 26 answers read by one reader (Claude), not by a Hindi expert;
mostly passage-first questions with the evidence retrieved, so this says little about failed retrieval, where
answering from memory is likelier. Next useful run: the 55 mostly question-first questions not yet generated.

## 90. All 109 questions answered and judged: faithfulness holds at 98%, the weak spots are elsewhere (2026-12-22)

🟢 **Run:** the remaining 55 questions, same settings as §87-89 (direct top 5, `gemini-3.5-flash-lite`).
Prediction written first: scores would fall, since retrieval is weaker on question-first questions (§76).
**Wrong for faithfulness:** 342 / 348 claims supported (**0.983**), against 0.974 on the first 41 answers.
Citations 100% valid. Current totals: `python evaluate_answers.py score`.

🟢 **Read by hand: 18 of the 46 new answers, 97 claims** (every unsupported flag, the three answers citing
unexpected places, two flagged unanswerables, 10 random):
- `yt-07-en` (caught): "cut long hair to reduce strain on the hair shafts". The chunk **ends mid-sentence** just as
  the speaker starts the reason, and the model completed it. A chunk boundary turned into an invented reason.
- `mia-01-en` (**missed**): "paying *fines* to avoid penalties"; the passage says paying *money to avoid a fine*, a bribe.
- `maha17-01-en` (caught, borderline): "Draupadi was the first to fall". The passages show her falling before
  Sahadeva but never say "first". Inference, not clearly memory.
- `yt-13-en` (false alarm): "passed through the tunnel" against "heading to it, and after crossing it...".

🟢 **Judge over both readings (44 answers, 171 claims): caught 3 of 5 real problems, 3 false alarms.** The reading
was weighted towards flagged answers, so this is not an unbiased error rate. No clearly invented outside fact
was found.

🟢 **Faithful is not the same as correct:** `upan-03-hi` (how to enjoy worldly things) repeats a passage on keeping
a middle distance from dangerous things. Every claim passes, but it answers a different question: retrieval
missed the Isha verse. Of the other two "unexpected places", `manu-01-hi` and `upan-02-en` are good answers from
another book, so the expected-source list is too narrow there.

🔴 **Weak spots worth fixing, by evidence:**
1. **Language:** 5 of 51 English questions answered in Hindi; 0 of 58 the other way.
2. **`insufficient_information` flag:** 3 of the 4 "answered" unanswerables (`unans-14-en`, `unans-21-hi`, `unans-22-hi`) do
   say the information is missing, then add related facts and leave the flag false. The fourth is §87's vaccine question.
3. **Empty answer:** Gemini once returned an empty `answer` (`unans-20-en`), which the app shows as an error. It
   worked on retry; the app does not retry this.

## 91. Answer language is now chosen in code, and the prompt change had two side effects to fix (2026-12-22)

🟢 **Change:** `question_language.py` counts small grammar words ("what/is", "kya/hai", "क्या/है"), with no model call,
and the prompt ends with one `ANSWER LANGUAGE:` line: English, Hindi or Hinglish. Rule 3 now only points to it.
Hinglish questions get Hinglish answers; the old rule 3 asked for Hindi.

🟢 **Result, same 109 questions, direct top 5, `gemini-3.5-flash-lite`, one run each:**

| | old (§90) | new |
|---|---|---|
| answered in the question's language | 104 | **109** |
| answered, but with no citation | 0 | 1 |
| citations matching a passage | 337 / 337 | 265 / 265 |
| easy / hard cite an expected place | 21/22, 59/64 | 20/22, 57/64 |
| unanswerable flagged | 19 / 23 | 20 / 23 |
| sentences without a citation (84 answered both times) | 18 / 242 | 11 / 201 |

Also 10 / 10 new Hinglish questions, tried on the first version. The dataset itself has no Hinglish.

🟢 **Side effect 1, lost citations.** Four answers in the first full run had none, with the same facts and passages. 20 repeats per
version, on those four questions (picked because they failed, so this overstates the everyday rate):

| old prompt | new | new + reminder line in the prompt | new + citations named in the answer field |
|---|---|---|---|
| 20 | 13 | 13 | 19, then 17 with the final wording |

The guess that a reminder near the end would help was **wrong**. Changing the schema's description of `answer` did help.

🟢 **Side effect 2, blank refusals.** `{"answer": "", "insufficient_information": true}`: the right decision with no sentence,
which the app showed as an error. On four unanswerable questions: old prompt 3 / 12, new 8 / 12, final wording 0 / 12. The code now also
writes a short message itself in that case. The old prompt had this fault too (§90, `unans-20-en`).

🟢 **"Answer in Hindi" was ignored 4 times in 4** when the prompt only allowed it as an exception to the language line. Code now
recognises such requests; 5 / 5 live after that.

🟢 **Detector traps:** "is", "do", "the", "par" are spelled the same in both languages (इस, दो, थे, पर) and do not count as
evidence against Hinglish; "karna" is करना and also Karna of the Mahabharata.

🟢 **A 15-question trial showed neither side effect.** Faults that come and go need repeats, or a full run.

🔴 **Open:**
- Answers are about 14% shorter (84 answered both times). Followed up in §92.
- `maha17-02-hi` and `cil-02-en` are now declined. Both were weak answers before.
- Web search: only the automated test. The live call returned 429 while ordinary answers worked.
- `results_answers.json` still holds the old answers; the new ones are in `results_answers_language_v3.json`.

## 92. The language change did not hurt faithfulness, but long lists lose items (2026-12-22)

🟢 **Judge on the new answers** (same judge and settings as §90, 84 answers that make claims):

| | old (§90) | new |
|---|---|---|
| claims supported | 342 / 348 (0.983) | 321 / 323 (0.994) |
| cited claims supported by a cited passage | 340 / 346 | 319 / 322 |
| answers with every claim supported | 81 / 87 | 82 / 84 |

Read this as **"no worse"**, not "better": one run each, a handful of claims apart, and shorter answers make fewer claims.

🟢 **Read by hand: 16 answers, 66 claims** (two of the three flagged answers, six more picked by hand, most with problems in
earlier runs, and 8 random). No problem found that the judge had missed. Its three flags:
- `maha17-01-en` (right): Nakula "superior in his **beauty**". The passage says only "in that respect"; the word it refers to is in
  another chunk. A chunk boundary filled in by the model again, as with `yt-07-en` in §90.
- `upay-01-hi` (right): a remedy from passage 1 cited as passage 2. True claim, wrong citation.
- `yt-13-en` (false alarm): the tunnel again, as in §90.

🟢 Errors read in §90 that are absent this time: the invented hair-shaft reason (`yt-07-en`) and "paying fines" (`mia-01-en`).
One run, so they may come back.

🟢 **What the shorter answers left out:** 8 answers account for 65% of the cut. Six read side by side: four say mostly the same in
fewer words, two lose content. `upay-01-hi` gives 6 cough remedies instead of 10, and `yt-04-hi` drops the red and black cows.

🔴 `maha17-01-en` now opens with "the passages do not specify who fell first", then lists the falls in order. More careful than
the old answer, less useful. The missing sentence is a retrieval problem, not a prompt one.

## 93. New server (Amazon Linux 2023): Docker comes from Amazon, Compose does not (2026-12-22)

The new server is x86_64 with 2 CPUs, 3.9 GB RAM and a 30 GB disk. Images built for the old ARM server will not run on it.

🟢 **Amazon's packages give Docker 25.0.18, Git 2.50.1 and an old Buildx (0.12.2), but no Compose.** `docker compose` did not exist,
and both `docker-compose.production.yml` and `deploy/release.sh` need it. Installed from Docker's GitHub releases, after matching
each sha256 with the published one: Compose v5.8.1 and Buildx v0.39.1, in `/usr/local/lib/docker/cli-plugins`.

🟢 **Docker 25 works with both.** Two throwaway containers copied the app's pattern (`depends_on` with `service_healthy`):

| time | event |
|---|---|
| 04:44:48.7 | backend started |
| 04:44:53.7 | backend ready |
| 04:44:54.5 | frontend started |

The frontend waited about 6 seconds for "healthy", not just "started". Test containers, images and folders were removed.

🟢 The app's own images build on this server: backend 91 s (871 MB), frontend 124 s (247 MB, placeholder settings), built side by
side without running out of memory. The backend image loaded the copied index (23,524 chunks, 69 sources) and opened a document
from S3 through the server's role.

⚪ Not tested: the whole app running together, or whether the old Buildx would have been enough.

🔴 `deploy/README.md` still describes Ubuntu, the `ubuntu` user and a `.pem` key. None of these apply here.

🔴 Two of my connections hung after their commands. The test's own timestamps show it took seconds, but the connection stayed open
for minutes. Cause unknown. A fresh connection worked (3 s), so check the server from a new one before running anything again.

## 94. Documents can live in a private S3 bucket (2026-12-22)

🟢 With `DOCUMENTS_BUCKET` set, upload, open and delete use S3. Checked with the real API and bucket, and stand-ins for sign-in,
embeddings and the index: another user and a guest got 404 for a private file, and a failed upload left nothing in S3.

🟢 **A citation's `#page=4` survives the redirect to S3.** Checked in the built-in (Chromium) browser with a Hindi-named PDF.

🟢 S3 needs `s3:ListBucket` to answer 404 for a missing file; without it the answer is 403, per AWS's documentation. The helper
treats only 404 as missing, so a wrong permission shows up as an error, not as "document not found".

🔴 Uploading a changed file under a name that is already stored reuses the **stored** file, not the new one. Local disk has
always worked this way; S3 keeps the behaviour.

🟢 Copied the 19 indexed files (618 MB); every MD5 matches the Mac copy. All 20 indexed names that have a file open from S3 as a
guest, through 15-minute links. Three indexed names have no file anywhere, so their links give 404: `CIL.pdf`,
`Jateen_Resume.pdf` and `the_difficulty_of_being_good_gurucharan.pdf`.

🟢 Expiry applies to every request, not just the first: a later part of the 359 MB book was refused (403) once its link expired.
⚪ So a book left open past 15 minutes may stop loading new pages in the browser. Not seen yet; reopening gives a new link.

🟢 From the server, with no AWS keys saved on it, the role could save, read and delete under `shared/`, got 404 for a missing file,
and was refused five other things (another folder in the bucket, listing buckets, the bucket policy, EC2, IAM). A container on
the server can use the role too.

🟢 Docker started by itself after a stop and start. The public IP changed, so anything pointing at the old one breaks. SSH then
refused to connect until I confirmed the new address offered the same host keys as the old one.

## 95. Deleting a document left its text inside the database file (2026-12-22)

🟢 Removed `data/Jateen_Resume.pdf` (6 chunks) from the shared library. Chroma could no longer find it, but all 6 text passages I
searched for were still readable in the raw `chroma.sqlite3` bytes. No live row held them: SQLite marks deleted space as free and
does not erase it.

🟢 `chroma vacuum --path ./chroma_db` removed them (the file shrank by 15.6 MiB). The other 23,524 chunks were identical before and
after, and 11 of 11 sample vector searches gave the same top 5. Run it after removing private text and before copying the index.

⚪ The app's own delete button has the same gap: a user's deleted text stays in the file until it is overwritten or vacuumed.

## 96. The app runs on the AWS server, reachable only through a tunnel (2026-12-23)

🟢 All four containers are healthy, and ports 80 and 443 are closed to the internet. As a guest through an SSH tunnel: the page and
library load, English and Hindi questions get cited answers, and a cited PDF opens from S3. The backend used 1.4 GB of 3.8 GB.

🟢 Four questions took 10 to 31 s. In the two with a breakdown, 14 to 18 s of the 16 to 20 s was Gemini (query planning, reranking,
generation); searching the 23,524 chunks took 0.7 s including the query's embedding. A bigger server would not fix this.

🟢 **Google sign-in works on this server (2026-12-25),** through the tunnel at `https://localhost:8443`: Firebase recorded the
sign-in at 10:16:12 UTC, `POST /auth/session` returned 200 at 10:16:14, then `GET /conversations` returned 200. The account has
the `admin` claim. The browser warns about the certificate because Caddy issues its own for `localhost`.

⚪ Not tested: private uploads on this server. That needs a second, non-admin account, because an admin's uploads go to the
shared library. The server also has no saved chats yet; the older ones are only on the Mac.

## 97. The server runs OCR on every English PDF because its image has no word list (2026-12-25)

🟢 `choose_method` trusts an English page only if more than 35% of its words are in `/usr/share/dict/words`. macOS ships that file;
the backend image (`python:3.12-slim`) has an empty `/usr/share/dict`, so every page scores 0% and is sent to OCR. Nothing warns.

🟢 Seen with `SystemDesignInterview.pdf` (269 pages, 264 with real text). On the Mac the text layer matches OCR with a median
similarity of 1.00, so OCR would be skipped. On the server all 269 pages went to Tesseract at about 6.7 s each (40 s sample), about
30 minutes. The 69 books already there are not affected: their index was copied from the Mac.

🟢 **Fixed in the code, not yet on the server:** the image installs `wamerican` and the build stops if the list is missing; the app
also logs a warning. ⚪ The image has not been built with it yet, and the 35% threshold was tuned on the Mac's list, not this one.

## 98. OCR.space first, Tesseract as backup (2026-12-25)

🟢 OCR.space has been the code's default since §64, but the Mac's `.env`, the server, and the settings template all said
`tesseract`, and settings beat defaults. The server also has no OCR.space key.

🟢 Switching alone would have lost pages: once one page had succeeded, a used-up daily limit (500 requests) stored every later page
as empty text, with only a log line. Now any page OCR.space cannot read goes to Tesseract. A rejected key or used-up limit pauses
OCR.space for an hour, and an outage pauses it for 5 minutes.

🟢 Real page (page 2 of `027. Bhagya Likhne Ki Kalam - Karm.pdf`, on the Mac): OCR.space 2.1 s; with the key removed, Tesseract took
over by itself, 1.4 s. All 362 backend tests pass.

⚪ Scanned pages of private uploads now leave the server. The upload screen does not say so yet.

## 99. The first "private" upload test went to the shared library: the second account is an admin too (2026-12-25)

🟢 `SystemDesignInterview.pdf` was uploaded on the AWS server from a second Google account (signed in at 10:26 UTC). Firebase shows the
`admin` claim on that account as well, so all 577 passages and the S3 file went to the shared library, as designed, and a guest sees the
book. The site is not public: port 443 listens only on `127.0.0.1`. ⚪ Private uploads are therefore still untested on this server.

🟢 The upload took 39 minutes (10:26 to 11:05 UTC): about 33 of OCR (§97), then about 5 of embedding, held back by Gemini's per-minute
limit. It kept running after the browser's tunnel closed at about 10:53.

## 100. The answer test now lets the app choose the search route (2026-12-25)

🟢 `evaluate_answers.py generate` forced `direct` with 5 passages. The app chooses the route itself, and by its rules only 9 of the 109
questions stay direct (§82). So the answer scores of §89–92 describe a route most users do not get.

🟢 The default is now `adaptive` with the app's own passage count (10 direct, 5–15 expanded). Each answer saves its route and `score`
prints the totals. The router's rules are part of the saved settings, so answers made before and after a rule change cannot mix.
Starts are 15 s apart instead of 5: an expanded question makes three text calls against one 15-a-minute limit.

🟢 **Rule 2 (margin ≥ 0.05) alone blocks 78 of 109 questions.** 87 pass rules 1 and 3 in the saved top-5 results, and 9 pass all three
(§82). ⚪ The live router looks at 10 results, so its counts may differ. The rule is unchanged.

🔴 Two tests in `tests/test_evaluate.py` reached the real Gemini embedding API when another test file was loaded first (at least 4 small
calls). They now patch the module directly, and `tests/__init__.py` sets a fake Gemini key for every test. All 367 tests pass.

⚪ No answers have been generated on the app's own route yet, so its faithfulness is still unmeasured.

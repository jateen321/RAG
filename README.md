# 📚 Gyaan Sarthi

**Ask your books. Trace every answer.**

![Gyaan Sarthi — Ask your books. Trace every answer.](frontend/public/og.png)

Gyaan Sarthi is a bilingual study assistant for PDFs, text files, Markdown, and
YouTube transcripts. It retrieves evidence before answering, links citations
back to their exact page or timestamp, and can turn the same retrieved evidence
into a generated study visual.

Uses **Google Gemini** for query planning, embeddings, reranking, and answers.
PDF pages with clean text layers are read directly; scanned or garbled pages use
the hosted **OCR.space** API, with local **Tesseract** as the backup and optional
**Gemini multimodal OCR**. No
LangChain — the pipeline is hand-rolled.

ChromaDB runs locally. Scanned pages, including those of private uploads, are sent
to OCR.space unless `OCR_BACKEND=tesseract`. Gemini model calls use the Gemini Developer
API key and are subject to its current quotas and billing settings.

## README index

- [Quick Start](#quick-start)
- [Index a PDF](#5-index-a-pdf)
- [Index a YouTube source](#5b-index-a-youtube-video-playlist-or-channel)
- [CLI commands](#-cli-commands)
- [Web API and Swagger](#-web-api-and-swagger)
- [React web interface](#-react-web-interface)
- [How it works](#-how-it-works)
- [Evaluation](#-evaluation)
- [Verification before a demo](#-verification-before-a-demo)
- [Project structure](#-project-structure)
- [Configuration](#-configuration)
- [Tips](#-tips)
- [Troubleshooting](#-troubleshooting)

## ✨ What You Can Demonstrate

- **Evidence-grounded chat** in English, Hindi, or mixed language, with source
  citations that open the original page, passage, or YouTube timestamp. Code detects
  the question's language (English, Hindi, or Hinglish) and asks Gemini to answer in it.
- **Adaptive ingestion** for PDF, TXT, Markdown, individual YouTube videos, and
  playlists, with OCR only where a PDF's text layer is missing or unreliable.
- **Multimodal questions** that combine a written prompt with PNG, JPEG, or WebP
  input (up to 10 MB).
- **Grounded study visuals**: Image mode returns the normal answer and sends the
  original question plus the same retrieved passages—not the model-written
  answer—to the image model.
- **Deliberate web fallback**: document retrieval remains the default; eligible
  answers can be replaced with a Google Search-grounded response on request.
- **Persistent, editable conversations** with regeneration from the edited turn
  and automatic truncation of the obsolete conversation branch.

### Three-minute demo

1. Upload a PDF or index a YouTube URL from the library panel.
2. Ask a factual question and open a citation to verify the supporting passage.
3. Ask a follow-up to demonstrate conversation memory.
4. Enable **Image** and ask for a diagram; compare the text answer and generated
   visual to the retrieved citations.
5. Edit an earlier prompt or use the offered web-search action to show controlled
   branching rather than hidden tool use.

## 🚀 Quick Start

### 1. Choose an OCR backend

The default is OCR.space: set `OCR_SPACE_API_KEY`. The free plan allows 500
requests a day. Pages it cannot read (limit reached, outage, bad image) go to
Tesseract, a local binary, so install that too, with Hindi/Sanskrit language data:

```bash
brew install tesseract tesseract-lang
```

> 🐧 On Debian/Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-san wamerican`
> (`wamerican` is the word list used to recognise clean English pages)
>
> Gemini OCR uses the same Gemini Developer API key as answer generation; it
> needs no separate OCR binary or hosted OCR credentials.

### 2. Create a Virtual Environment

Keep this project's packages isolated from your system Python:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

> 🪟 On Windows: `.venv\Scripts\activate`

Built and tested with **Python 3.12**. Your shell prompt shows `(.venv)` once it's
active — the remaining steps assume it is. Run `deactivate` to leave.

> 💡 `.venv/` is gitignored. It's disposable: delete it and rebuild from
> `requirements.txt` any time something gets tangled.

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Your API Key

This project uses the **Gemini Developer API** for both embedding calls and
answer generation:

| API | Key used | Key looks like |
|---|---|---|
| Gemini Developer API | `GEMINI_API_KEY` | `AIza…` |

For Developer API experimentation, get a key from
[Google AI Studio](https://aistudio.google.com/apikey), then:

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
GEMINI_API_KEY=your_actual_key_here
```

> 💡 Generation, embeddings, and optional Gemini OCR all use this same key.

### 5. Index a PDF

Drop your Hindi textbook PDF into the `data/` folder. Run the interactive picker:

```bash
python app.py index
```

Or provide a specific PDF:

```bash
python app.py index data/your_textbook.pdf
```

This will:
- Decide **per page** whether to read the embedded text layer or run OCR
- Split into boundary-aware, searchable chunks
- Create embeddings and store them in ChromaDB

### 5b. Index a YouTube video or playlist

No YouTube API key is required, and the application does not download media:

```bash
python app.py index-youtube "https://www.youtube.com/watch?v=VIDEO_ID"
python app.py index-youtube "https://www.youtube.com/playlist?list=PLAYLIST_ID"
```

For playlists, accessible videos are indexed independently. Videos that are
private, unavailable, or have no transcript are skipped and reported without
discarding successful videos. Transcript selection prefers manually created
captions over auto-generated captions, with Hindi then English preferred within
each category.

YouTube metadata, caption-list, and transcript-fetch requests retry rate limits
(HTTP 429) and temporary service errors (HTTP 503) up to five attempts, waiting
30, 60, 120, then 240 seconds between attempts. Other errors are not retried.

Each transcript chunk stores its start/end timestamps, video ID and title,
channel, source URL, transcript language/type, and playlist identity/position
when applicable.

### 6. Ask Questions!

**One-shot question** — ask in English or Hindi, about whatever you indexed:

```bash
# English
python app.py ask "Where is Coal India Limited's corporate headquarters?"

# Hindi
python app.py ask "भारत के कुल कोयला उत्पादन में CIL का लगभग कितना योगदान है?"
```

The application attempts to ground each answer in retrieved chunks. The console
prints their source files and pages so you can verify the answer against the
original PDF.

**Interactive chat:**
```bash
python app.py chat
```

## 📋 CLI Commands

| Command | Description |
|---|---|
| `python app.py index` | Pick a PDF from `data/` and index it |
| `python app.py index <pdf>` | Index a PDF for searching |
| `python app.py index-folder <folder>` | Recursively index PDF, TXT, and Markdown files |
| `python app.py index-youtube <url>` | Index a YouTube video or playlist transcript |
| `python app.py ask "question"` | Ask a one-shot question |
| `python app.py chat` | Start interactive chat |
| `python app.py status` | Show indexed documents, pages, and chunk counts |
| `python app.py remove "<source>"` | Delete all chunks belonging to one indexed PDF |
| `python app.py reset` | Clear all indexed data |

Folder ingestion, direct uploads, `/index`, and the PDF CLI share content-based
duplicate detection. Identical files reuse the indexed document regardless of
path or filename; different files with the same filename in different folders
are not skipped just because their names match. The first indexed source path
is retained for citations. Interrupted indexing can resume through either route.
Legacy documents are compared by their complete indexed passage sequences after
extraction; their citation IDs are preserved. This does not automatically remove
duplicate documents already present in an older index or reorganize source files.

Use the exact source name shown by `status` when removing one document:

```bash
python app.py status
python app.py remove "CIL.pdf"
```

`remove` preserves other documents. `reset` deletes the complete local
`chroma_db/` directory. Neither command deletes the original documents, but
deleted vectors must be regenerated by indexing the source files again.

## 🌐 Web API and Swagger

The React interface uses this FastAPI API for chat, indexing, source navigation,
library status, and conversation history. When you run the unified development
launcher, the API starts automatically on port 8000:

```bash
.venv/bin/python dev.py
```

For backend-only development, start FastAPI without the frontend:

```bash
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger documentation and
request testing. FastAPI generates that page from the live route definitions, so
it is the authoritative interface when this summary and the code ever disagree.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service info |
| `GET` | `/health` | Liveness and the single shared corpus statistics |
| `GET` | `/documents/{source_path}` | Open a shared source, or one of the signed-in user's own sources |
| `DELETE` | `/documents/{source_name}` | Remove one source from the caller's own library (administrators: the shared one) |
| `GET` | `/passages/{chunk_id}` | Fetch a passage from the single shared corpus |
| `GET` | `/passages/resolve-legacy` | Resolve an older citation in the single shared corpus |
| `POST` | `/ask` | Ask questions against the single shared corpus; saves conversation history |
| `POST` | `/ask/image` | Ask with a PNG, JPEG, or WebP attachment (maximum 10 MB) |
| `GET` | `/conversations` | List saved conversations |
| `GET` | `/conversations/{conversation_id}` | Load one conversation and its exchanges |
| `PUT` | `/conversations/{conversation_id}/exchanges/{exchange_id}` | Edit a prompt, regenerate its answer, and truncate later turns |
| `POST` | `/conversations/{conversation_id}/exchanges/{exchange_id}/search-web` | Replace the latest eligible answer with a web-grounded answer |
| `POST` | `/conversations/{conversation_id}/exchanges/{exchange_id}/generate-image` | Generate a visual for an eligible saved exchange |
| `DELETE` | `/conversations/{conversation_id}` | Delete one saved conversation (`204 No Content`) |
| `GET` | `/generated-images/{image_id}` | Return a generated image referenced by a conversation |
| `POST` | `/index` | Index or deduplicate a local document |
| `POST` | `/index/folder` | Recursively index an allowlisted local folder |
| `POST` | `/upload` | Upload a document into the single library (`201 Created`) |
| `GET` | `/upload/progress/{job_id}` | Progress of a running upload |
| `POST` | `/index/youtube` | Index a YouTube video or playlist into the single library |
| `POST` | `/auth/session` | Exchange a Firebase ID token for a session cookie |
| `GET` | `/auth/me` | The current user |
| `POST` | `/auth/logout` | End the session |

```bash
curl -X POST http://127.0.0.1:8000/index/youtube \
  -H "Content-Type: application/json" \
  -d '{"url":"https://www.youtube.com/watch?v=VIDEO_ID"}'
```

Folder indexing accepts server-local paths and is recursive by default:

```bash
curl -X POST http://127.0.0.1:8000/index/folder \
  -H "Content-Type: application/json" \
  -d '{"folder_path":"/path/to/project/data","recursive":true}'
```

For security, the API rejects folders outside `INDEX_FOLDER_ROOTS`. Configure
one or more roots in `.env`, separated by `:` on macOS/Linux or `;` on Windows.
The CLI command uses the invoking user's filesystem permissions and does not
need this allowlist:

```bash
python app.py index-folder "/path/to/local/documents"
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is Coal India Limited headquartered?"}'
```

Responses carry the answer plus the chunks used as grounding context (page,
source, distance, and preview).

### How Image mode stays grounded

For document questions, retrieval runs once. The selected, source-labelled
passages feed two outputs: the normal text answer and an internal image prompt.
The image prompt has this shape:

```text
Create one clear educational visual that answers the student's request.
Use only the retrieved evidence below as the factual grounding.
...
Student request: <original question>

Retrieved evidence:
<source-labelled passages selected by the retriever and reranker>
```

The internal prompt is stored only when needed for later image generation and is
not exposed in the `/ask` response. When Web mode and Image mode are combined,
the generated visual is grounded in the web-grounded answer because document
retrieval is not used in that path.

## 🖥️ React Web Interface

The `frontend/` application provides a student-friendly interface for chat,
source citations, document uploads, YouTube indexing, and library status.

### Why does the application use two ports?

During development, the frontend and backend run as separate servers:

- **Port 3000** runs the React frontend, which renders the user interface and
  provides development features such as fast refresh.
- **Port 8000** runs the Python FastAPI backend (not Flask), which handles the
  RAG pipeline, Gemini requests, ChromaDB, uploads, and API endpoints.

Keeping the servers separate makes it possible to develop and restart either
part independently. The browser opens the frontend on `http://localhost:3000`,
and the frontend sends API requests to `http://localhost:8000`.

A production deployment can expose both parts through one public port or
domain. Common approaches are to serve the built frontend from FastAPI or use
a reverse proxy that routes `/` to the frontend and `/api/*` to FastAPI.
For the current local-state architecture, the AWS EC2 VM deployment is
documented in [`deploy/README.md`](deploy/README.md).

### Sign-in and data isolation

Sign-in uses Firebase Authentication with Google. The browser exchanges a fresh
Firebase ID token for an `HttpOnly` session cookie (`POST /auth/session`); the
API verifies that cookie on every request and takes the user's identity only
from it, never from the client.

| Who | Library they read | Uploads go to | Saved history |
|---|---|---|---|
| Guest (not signed in) | Shared library, with citations | — (cannot upload) | None; answers are not saved |
| Signed-in user | Shared library **plus** their own uploads | Their private corpus | Their own conversations only |
| Administrator | Shared library | The shared library | Their own conversations only |

Every Chroma chunk and conversation row carries an `owner_id`. Reads filter on
the owners a request may see (`owner_scope.py`), so one user's documents,
citations, and chats never reach another user or a guest. Guests cannot search
the web, generate images, or continue a conversation.

Administrators carry the Firebase `admin` custom claim, which only the server
can set: `python grant_admin.py you@example.com --grant`. Set `LEGACY_ADMIN_UID`
to your own UID to inherit conversations saved before sign-in existed.

Outside Google Cloud the backend needs a Firebase service-account key to mint
session cookies. Keep it in `secrets/firebase-admin.json` (ignored by git and
Docker) and point `GOOGLE_APPLICATION_CREDENTIALS` at it.

### AWS production deployment and CI

The AWS deployment guide uses one persistent EC2 VM. Caddy terminates HTTPS,
serves the frontend, and routes same-origin API requests to FastAPI.

Docker Compose runs the FastAPI backend, frontend, Redis, and Caddy. ChromaDB,
SQLite conversations, and generated images stay on the VM's persistent disk.
Original documents stay there too, or in a private S3 bucket when
`DOCUMENTS_BUCKET` is set. This design suits a single VM; the remaining stateful
services must move to managed storage before scaling across instances.

Every pull request, and every push to `main` or `aws`, runs backend tests plus
frontend lint, build, and production dependency audit. Deployment to AWS is a manual
Docker Compose step; no cloud credentials or instance identifiers are stored in
GitHub Actions. Keep `GEMINI_API_KEY` and other runtime secrets only in the VM's
ignored `.env.production` file.

Two helper scripts reach the VM through EC2 Instance Connect, so no `.pem` file is
needed: `deploy/vm.sh '<command>'` runs one command there, and
`deploy/push-secrets.sh` copies the secret files and checks they arrived intact.

For EC2 setup, firewall, DNS, backup, and recovery instructions, see
[`deploy/README.md`](deploy/README.md). The CI workflow is in
[`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml), and the release
health/rollback script is [`deploy/release.sh`](deploy/release.sh).

### Recommended: run both development servers together

Stop any backend or frontend processes that you previously started by pressing
`Ctrl+C` in their terminals. Then run this single command from the repository root:

```bash
.venv/bin/python dev.py
```

The launcher owns both child processes and keeps them aligned:

| Change | Development behavior |
|---|---|
| Python source | Uvicorn reloads the backend |
| React/CSS source | Vinext/Vite updates the frontend through HMR |
| Git branch switch | Both servers restart so mixed branch versions cannot remain live |
| Root `.env` | Backend restarts |
| Frontend environment file | Frontend restarts |
| `frontend/package.json` or `package-lock.json` | Frontend restarts; run `npm install` separately when dependencies changed |

Press `Ctrl+C` once to stop both servers. The launcher never kills an unrelated
process: if port 3000 or 8000 is occupied when it starts, it reports the conflict
and exits.

### Manual two-terminal alternative

Start the API in one terminal:

```bash
source .venv/bin/activate
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

`--reload` is intended for local development: it restarts the backend when Python
files change. Without it, Uvicorn keeps the already-imported code in memory until
the process is restarted.

Start the React interface in another terminal:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open **http://localhost:3000**. The frontend connects to
`http://localhost:8000` by default. Copy `frontend/.env.example` to
`frontend/.env.local` to configure a different API or site URL.

### Restarting after code or branch changes

The manual commands above each start a long-running process. Do not launch a second
copy on the same port. If startup reports `Address already in use`, or `dev.py`
reports an occupied port, check which process is already listening:

```bash
lsof -nP -iTCP:3000 -sTCP:LISTEN
lsof -nP -iTCP:8000 -sTCP:LISTEN
```

Return to the terminal running that server and press `Ctrl+C`. Start `dev.py` after
the ports are free. When using the manual commands, restart both servers after
switching branches, applying a stash, or making dependency and configuration changes.
File watchers can miss large atomic working-tree changes, and a backend started without
`--reload` never reloads Python modules automatically.

If the servers are current but an existing browser tab still displays the previous
interface, use a hard refresh (`Cmd+Shift+R` on macOS or `Ctrl+Shift+R` on
Windows/Linux), or close and reopen **http://localhost:3000**.

Remember that the two servers have different responsibilities: restarting Uvicorn on
port 8000 updates the API only; it does not rebuild or restart the frontend on port 3000.

PDF, UTF-8 TXT, and UTF-8 Markdown uploads are limited to 500 MB and saved in
the uploader's own data directory (`data/users/<hash of UID>/`), or in the
shared library for administrators.
A document already indexed in ChromaDB is rejected; when the file already exists
in the selected root but is not indexed, that local copy is indexed without being
overwritten. Set
`RAG_ALLOWED_ORIGINS` in `.env` if
the frontend runs on a different origin.

With `DOCUMENTS_BUCKET` set, uploads are kept in a private S3 bucket instead, under
`users/<hash of UID>/` or `shared/`. The API checks access, then redirects to a link that
expires (`DOCUMENT_URL_TTL_S`, 15 minutes by default).

**Status codes:** `400` for a bad request, `503` when nothing is indexed yet or the Gemini
quota is exhausted — a rate limit upstream becomes a "try again later" downstream, never a 500.

## 🏗️ How It Works

```
                    ┌─ clean text layer ──→ use it directly (fast, no OCR)
PDF page ──routing ─┤
                    └─ scanned / garbled ─→ rasterize → configured OCR backend
                                                     ↓
                        Boundary-aware chunks → Gemini Embeddings* → ChromaDB
                                                                        ↓
Your Question → quick vector search → strong result? ── yes: fast route ──┐
                                            │ no: slow route              │
                                            ↓                             │
       Gemini query rewrites → batched vector search → RRF fusion         │
                                            ↓                             │
                                     Gemini reranking                     │
                                            ↓                             ↓
                                      selected evidence → grounded answer
                                                        └→ study visual (optional)
```

YouTube follows a parallel ingestion path: `yt-dlp` reads video/playlist
metadata, `youtube-transcript-api` retrieves timestamped captions, and the
resulting chunks enter the same Gemini embedding and ChromaDB pipeline. Answers
cite transcript timestamps instead of PDF page numbers.

`*` Query planning, embeddings, reranking, and answer generation use the Gemini
Developer API.

**Two defenses worth knowing about:**
- **Per-page routing** — pages with a usable text layer skip OCR entirely, so indexing is much faster on mixed PDFs.
- **Corrupt-layer detection** — some PDFs render fine but return scrambled characters from a broken font map. The indexer OCRs a few sample pages and compares them to the text layer; if they disagree, it distrusts the layer and OCRs the whole document.

### Retrieval behavior and current limitations

- Every question starts with one quick vector search, with no text-model call. If the
  result looks strong, its 10 passages go straight to the answer (the **fast**, or
  `direct`, route).
- "Strong" means all three: the best distance is at most 0.45, the best result beats the
  second by at least 0.05, and at least 60% of results share one source. Otherwise the
  **slow** (`expanded`) route described next runs, with two extra text-model calls.
- In practice the fast route is rare: 9 of the 109 test questions. The second rule alone
  blocks 78 of them (FINDINGS §100), without a measured gain (see [Evaluation](#-evaluation)).
- Gemini keeps the original question and can generate up to nine distinct rewrites.
- All query embeddings are sent in one batch. ChromaDB retrieves 10 candidates
  per query from the shared `hindi_textbook` collection.
- Stable chunk IDs deduplicate candidates; reciprocal rank fusion (RRF) combines
  their rankings, and a text-overlap filter removes near-copy passages.
- Gemini 3.5 Flash-Lite receives up to 15 distinct candidates and selects only the
  answer-worthy passages. For normal app questions, it chooses a variable 5–15
  passages; explicit evaluation cutoffs remain fixed for comparable measurements.
  Every selected passage is passed to answer generation; omitted candidates are not
  silently added back.
  If planning or reranking fails, the pipeline falls back to the original query
  or the RRF order respectively.
- The selected complete chunk texts are inserted into the answer prompt; the
  terminal displays only short previews.
- Gemini cites passages by number, and the server turns each number into the real source
  label, so a citation cannot name a page that was not retrieved.
- There is no minimum relevance threshold or source/PDF filter. A weak or general
  question can therefore still retrieve unrelated chunks.
- All documents share one collection, separated by `owner_id`. Use `remove` to delete one source or
  `reset` to rebuild the complete index.

## 🧪 Evaluation

Retrieval quality is measured separately from answer quality — an end-to-end score
cannot tell you whether a bad answer came from bad retrieval or bad generation.

```bash
python evaluate.py                      # retrieval only; --top-k defaults to 5
python evaluate.py --top-k 10           # sweep k to see where recall saturates
python evaluate.py --output evaluation/results_myrun.json
python evaluate.py --retrieval-mode pipeline --output evaluation/results_pipeline.json
python evaluate.py --retrieval-mode adaptive --output evaluation/results_adaptive.json
python evaluate.py --retrieval-mode hybrid --output evaluation/results_hybrid.json
python evaluate.py --generate           # ALSO generate answers; prefer evaluate_answers.py below
```

Every run embeds each question with Gemini. `pipeline`, and `adaptive` on the slow route, also
make two text-model calls per question. Use `--pace` to stay under a per-minute limit.

Answers have their own command, split so that scoring never costs an API call:

```bash
python evaluate_answers.py generate --limit 52   # call Gemini, saving after every answer
python evaluate_answers.py score --limit 52      # score the saved file, no API calls
python evaluate_answers.py judge --limit 52      # faithfulness: one judge call per answer, resumable
python evaluate_answers.py judge --controls      # test the judge itself on known verdicts
```

`generate` skips saved answers, so after a quota error run the same command again (wait a
minute for a per-minute limit, or change the key for a daily one). Leave out `--limit` for
the whole dataset. The app chooses the search route for each question, as it does for real
users, and `score` prints how many took each route; `--retrieval-mode direct` forces one for a
comparison. An expanded question makes three text calls, so starts are 15 seconds apart.
Answers made with another model, prompt or retrieval setting need their own `--answers`
file. `score` re-resolves citations from Gemini's original text, so it also tests changes to the
citation code. Prefer it to `evaluate.py --generate`, which saves only
at the end and whose `citation_accuracy` cannot pass questions without an expected page.

> ⚠️ `evaluate.py` does **not** read `TOP_K` from `config.py` — its `--top-k` default
> is hardcoded to 5. Changing `config.TOP_K` alters the app's behaviour but not the
> harness's direct mode, so pass `--top-k` explicitly when comparing direct runs.
> Pipeline mode uses the app's adaptive 5–15 selection and ignores `--top-k`. Adaptive mode
> does use it, so it keeps 5 passages where the app would take 10 (fast) or 5–15 (slow).

| Metric | Meaning |
|---|---|
| `retrieval_hit_rate` | Fraction of questions where **some** retrieved chunk was the expected source *and* page. Text and YouTube questions (30 of 86) have no usable page, so there only the source must match |
| `mean_reciprocal_rank` | Average of `1 / rank_of_first_correct_chunk` — rewards putting the answer at rank 1, not just somewhere in the top k |
| `mean_source_precision` | Fraction of the top-k drawn from the **expected document** — catches wrong-book contamination that hit rate and MRR structurally cannot see, because both stop counting at the first correct chunk |
| `mean_evidence_recall` | Fraction of the exact evidence sentences found in the retrieved text. The strictest search metric |
| `hit_rate_easy` / `hit_rate_hard` | Same metric split by question tier — see the dataset note below |
| `mrr_*`, `source_precision_*` | Per-tier and per-language variants of the two metrics above |
| `citation_accuracy`, `average_keyword_recall` | Generation metrics, only with `--generate` |
| `refusal_rate_on_unanswerable`, `false_refusal_rate` | Generation metrics. Read them as a **pair**: a prompt that refuses everything scores well on the first alone |

**Dataset:** `evaluation/questions_v2.json` — 109 questions across the whole corpus
(58 Hindi, 51 English).

| tier | n | what it is for |
|---|---|---|
| easy | 22 | Authored from a distinctive passage. Names its own document and often repeats its answer keywords — an **upper bound**, not a grade |
| hard | 64 | Worded without those giveaways, as far as possible |
| unanswerable | 23 | No answer exists in the corpus. Tests refusal, and the retriever's distance signal |

Of the 86 answerable questions, 42 were written question-first: the question came before
looking for a passage, as with a real user.

Every answerable question carries an `evidence` snippet that must be present in a chunk
at the stated source and page, so ground truth is auditable rather than written from
memory of the book. Two scripts enforce this:

```bash
python evaluation/verify_questions.py    # evidence really is at that source/page;
                                         # unanswerable questions really have no support
python evaluation/check_leakage.py       # does a question give away its own answer?
```

`check_leakage.py` scores two leak channels — a token shared with the question's own
`answer_keywords`, and naming the source document. It currently flags 17 of 22 easy
questions and 4 of 64 hard ones. Run it after adding any question; a new question that leaks
will inflate the hit rate without improving the system.

### Search results

109 questions, 86 of them answerable, one run per route on 2026-12-20 (FINDINGS §81, §83):

| metric | fast (`direct`, top 5) | slow (`pipeline`) | hybrid (BM25 + vector) |
|---|---:|---:|---:|
| right place in the top 5 | **82 / 86** | 80 / 86 | 78 / 86 |
| `mean_reciprocal_rank` | **0.862** | 0.853 | 0.723 |
| `mean_source_precision` | 0.800 | 0.800 | 0.651 |
| `mean_evidence_recall` | 0.779 | 0.826 | 0.651 |
| average search time | **0.5 s** | 6.8 s | 0.6 s |

- **The app's own route scores 80 / 86** (MRR 0.859). This combines the two saved runs by the
  router's rules; it was not run separately.
- The slow route gained no question and took about 13 times as long. Its higher evidence recall
  comes with more passages (6.0 against 5.0), so that is not a clean win. A two-question gap can
  be chance.
- Hybrid search is available for experiments, but the app does not use it.

### Answer results

The same 109 questions on 2026-12-22, answered by `gemini-3.5-flash-lite` (FINDINGS §91, §92):

| check | result |
|---|---:|
| citations that match a retrieved passage | 265 / 265 |
| easy / hard answers citing an expected place | 20 / 22, 57 / 64 |
| unanswerable questions flagged as such | 20 / 23 |
| answered in the question's language | 109 / 109 |
| claims supported by the passages (LLM judge) | 321 / 323 |
| cited claims supported by a passage they cite (LLM judge) | 319 / 322 |

> ⚠️ **These answers were made on the fast route with 5 passages**, forced by the test at the time.
> The live app takes the slow route for most questions, and its answers have not been measured yet.

> ⚠️ **Read the flagged claims, not just the faithfulness score.** `judge` asks a second model
> whether the retrieved passages support each claim, and the code verifies the passage quote it
> gives. The judge is the same small model that writes the answers (larger ones allow 20 free
> requests a day). It gets 17 of 18 known verdicts right, but across 44 answers read by hand it
> caught 3 of 5 real problems and raised 3 false alarms (FINDINGS §90). It runs only in tests,
> never on live answers.

Measured results, and which of them are reproducible from this repository versus
carried over from a separate session, are tracked in **[FINDINGS.md](FINDINGS.md)**.
Text-extraction investigations live in **[OCR_NOTES.md](OCR_NOTES.md)**.

> 💡 `results_*.json` files are written into `evaluation/` locally and are **not**
> committed, so a fresh clone reproduces numbers by re-running the harness — which
> requires an indexed corpus and a working API key.

## ✅ Verification Before a Demo

The unit tests mock external model calls, so they validate application behavior
without spending Gemini or OCR quota. They run with a fake Gemini key, so a missing mock
fails instead of calling the API:

```bash
.venv/bin/python -m unittest discover
cd frontend
npm run lint
npm run build
```

Run the live application separately before presenting because unit tests cannot
verify your current credentials, cloud quota, indexed corpus, or network access.

## 📁 Project Structure

```
RAG/
├── app.py              # CLI interface (main entry point)
├── dev.py              # Unified backend/frontend development supervisor
├── api.py              # FastAPI web interface (/ask, /index, /health)
├── backend/api/        # Request/response models and file helpers for api.py
├── auth.py             # Firebase sessions and authorization
├── owner_scope.py      # Which libraries a request may read
├── rate_limit.py       # Redis-backed admission control
├── grant_admin.py      # Grant or revoke the administrator claim
├── config.py           # Configuration & constants
├── llm_client.py       # Gemini Developer API client factory
├── ocr_engine.py       # PDF → text, per-page routing + selectable OCR
├── text_quality.py     # Scores the text layer to pick direct vs OCR
├── indexer.py          # Text → chunks → embeddings → ChromaDB
├── document_ingester.py # Shared PDF/TXT/Markdown ingestion and duplicate detection
├── document_storage.py # Original documents in a private S3 bucket (optional)
├── youtube_ingester.py # YouTube metadata + transcript → timestamped chunks
├── retriever.py        # Semantic search in ChromaDB
├── retrieval_pipeline.py # Fast/slow router, query rewrites → fusion → reranking
├── bm25_index.py       # In-memory keyword search for hybrid experiments
├── question_language.py # Picks the answer language in code, before Gemini is called
├── rag_engine.py       # Grounded text, web, and image generation
├── citation_sources.py # Turns cited passage numbers into real source labels
├── conversation_memory.py # Bounded chat context and follow-up detection
├── conversation_store.py # Persistent conversation and generated-image metadata
├── evaluate.py         # Retrieval evaluation harness (hit rate, MRR, source precision)
├── evaluate_answers.py # Resumable answer generation, offline scoring, faithfulness judging
├── faithfulness.py     # Judge prompt and the checks applied to its verdicts
├── requirements.txt    # Python dependencies (direct only)
├── .env                # Your API key (private, not in git)
├── .env.example        # Template for .env
├── FINDINGS.md         # Measured results + provenance tags (verified / cloud / hypothesis)
├── OCR_NOTES.md        # Text-extraction issues log: routing, legacy fonts, corrupt layers
├── AGENTS.md           # Working conventions for AI-assisted sessions on this repo
├── frontend/           # Vinext/React interface and contributor README
├── tests/              # Backend unit tests (external services mocked)
├── deploy/             # AWS guide, release script, and VM helper scripts
├── evaluation/
│   ├── questions_v2.json      # Eval dataset (easy / hard / unanswerable tiers)
│   ├── verify_questions.py    # Audits ground truth against what is actually indexed
│   ├── check_leakage.py       # Flags questions that give away their own answer
│   └── judge_controls.json    # Claims with known verdicts, to test the judge itself
│                              # results_*.json are written locally, not committed
├── data/               # Drop your PDFs here
└── chroma_db/          # Vector database (auto-created)
```

## ⚙️ Configuration

Tune these settings in `config.py`; environment-backed options can be overridden
in `.env` as shown in `.env.example`:

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 800 | Target characters per chunk (soft cap — respects boundaries) |
| `CHUNK_OVERLAP` | 100 | **Minimum** overlap between chunks (floor) |
| `MAX_CHUNK_OVERLAP` | 250 | **Maximum** overlap between chunks (ceiling). Takes precedence over the floor — prevents one long sentence being copied whole into the next chunk |
| `MIN_CHUNK_LENGTH` | 50 | Skip chunks shorter than this |
| `TOP_K` | 10 | Passages from the quick search, and so the fast route's passage count |
| `ADAPTIVE_ROUTER_ENABLED` | `1` | Probe direct retrieval first, then expand uncertain document questions |
| `ADAPTIVE_MAX_DISTANCE` | `0.45` | Maximum direct top-result distance for the confident route |
| `ADAPTIVE_MIN_MARGIN` | `0.05` | Minimum distance gap between the first and second direct results |
| `ADAPTIVE_MIN_SOURCE_CONCENTRATION` | `0.60` | Minimum top-k share from the dominant source for the confident route |
| `QUERY_REWRITE_MAX_QUERIES` | 10 | Maximum total queries, including the original |
| `QUERY_RETRIEVAL_TOP_K` | 10 | Candidates retrieved per query before fusion |
| `RERANK_CANDIDATE_LIMIT` | 15 | Maximum RRF candidates sent to Gemini reranking |
| `RERANK_MODEL` | `gemini-3.5-flash-lite` | Lightweight structured-output model used only for reranking |
| `IMAGE_MODEL` | `gemini-3.1-flash-image` | Model used for optional generated study visuals |
| `MIN_CONTEXT_CHUNKS` | 5 | Minimum passages selected for a normal app question |
| `MAX_CONTEXT_CHUNKS` | 15 | Maximum passages selected for a normal app question |
| `NEAR_DUPLICATE_OVERLAP` | 0.85 | Three-word-shingle containment threshold for near-copy removal |
| `OCR_BACKEND` | `ocr_space` | `ocr_space` (Tesseract as backup), local `tesseract` only, or `gemini` |
| `OCR_SPACE_API_KEY` | unset | OCR.space key; without it, every scanned page goes to Tesseract |
| `OCR_MAX_WORKERS` | backend-specific | Concurrent OCR calls/processes; defaults to two for OCR.space, one for Gemini, or up to four for Tesseract |
| `PDF_DPI` | 300 | Resolution used when rasterizing pages for any OCR backend |
| `TESSERACT_LANG` | `eng+hin+san` | OCR languages (English + Hindi + Sanskrit) |
| `LAYER_CHECK_SAMPLE` | 3 | Pages OCR'd per document to spot-check the text layer |
| `LAYER_CHECK_MIN_SIMILARITY` | 0.4 | Median OCR-vs-layer similarity below this → distrust the layer and OCR the whole document |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Generation and query-planning model |
| `DOCUMENTS_BUCKET` | unset | Private S3 bucket for original documents; unset keeps them in `data/` |
| `AWS_REGION` | `ap-south-1` | Region of that bucket |
| `DOCUMENT_URL_TTL_S` | `900` | Lifetime of a document link in seconds, from 60 to 3600 |
| `RAG_RATE_LIMIT_ENABLED` | `0` | Enable Redis-backed admission control; set to `1` for public deployment |
| `REDIS_URL` | unset | Managed Redis connection URL, required when admission control is enabled |
| `FIREBASE_PROJECT_ID` | unset | Firebase project whose sign-ins the API accepts |
| `GOOGLE_APPLICATION_CREDENTIALS` | unset | Path to the Firebase service-account key (needed outside Google Cloud) |
| `LEGACY_ADMIN_UID` | unset | Firebase UID that inherits conversations saved before sign-in |
| `SESSION_COOKIE_MAX_AGE_S` | `432000` (5 days) | Session length; Firebase allows 5 minutes to 2 weeks |
| `SESSION_COOKIE_SECURE` / `SAMESITE` | `1` / `lax` | Cookie flags; `dev.py` turns `Secure` off for local HTTP |
| `SHARED_CORPUS_OWNER_ID` | `__shared_corpus__` | Internal owner used for the shared library |
| `RAG_RATE_LIMIT_ASK_PER_MINUTE` / `ASK_BURST` | `10` / `3` | Sustained and burst allowance per user or guest |
| `RAG_RATE_LIMIT_WEB_PER_MINUTE` / `WEB_BURST` | `5` / `2` | Web-search allowance per user |
| `RAG_RATE_LIMIT_IMAGE_PER_MINUTE` / `IMAGE_BURST` | `2` / `1` | Image-generation allowance per user |
| `RAG_RATE_LIMIT_INGEST_PER_HOUR` / `INGEST_BURST` | `5` / `5` | Ingestion starts allowed per user |
| `RAG_CONCURRENCY_INTERACTIVE` | `4` | Shared active document-answer limit across all replicas |
| `RAG_CONCURRENCY_WEB` | `2` | Shared active web-search limit across all replicas |
| `RAG_CONCURRENCY_IMAGE` | `1` | Shared active image-generation limit across all replicas |
| `RAG_CONCURRENCY_INGEST` | `1` | Shared active ingestion limit across all replicas |

### Public API admission control

Rate limits are keyed by the verified Firebase UID, or for guests by a hash of
the client address; either is hashed before it becomes part of a Redis key.
Administrators are exempt. Token-bucket updates and multi-bucket charges are atomic Lua
operations, so Web + Image requests cannot bypass a more expensive bucket.
Concurrency slots are global renewable Redis leases: they coordinate multiple
Uvicorn workers and deployment replicas and expire after a crashed worker.

When enabled, admission **fails closed** if Redis cannot be reached: costly work
returns HTTP 503 instead of reaching paid providers without protection. An
exhausted bucket or busy concurrency pool returns HTTP 429 with an integer
`Retry-After` header. Work that was admitted before a temporary Redis outage is
allowed to finish; its lease eventually expires even if renewal and cleanup
cannot reach Redis. Use a TLS `rediss://` URL, keep Redis credentials in the
deployment secret manager, and run a Redis connectivity smoke test before
serving public traffic.

> **Embedding model lifecycle:** This application currently uses
> `gemini-embedding-001`, which remains available for text-only workloads.
> Google's live deprecation schedule lists May 14, 2028 as its earliest shutdown
> date and recommends `gemini-embedding-2` as the replacement. Changing embedding
> models requires rebuilding the ChromaDB index because vectors produced by
> different models are not interchangeable. See Google's
> [deprecation schedule](https://ai.google.dev/gemini-api/docs/deprecations?hl=en)
> and [embeddings guide](https://ai.google.dev/gemini-api/docs/embeddings?hl=en).

## 💡 Tips

- **OCR resolution trade-off**: `PDF_DPI` defaults to 300. Pixel count scales with the
  *square* of DPI, so 300 costs ~2.25× the OCR time of 200. Drop to 200 if your
  scans are clean and indexing is too slow; validate quality before changing it.
- **Changing OCR settings requires a re-index**: current position-based chunk IDs
  and `upsert` replace existing positions safely, and stale trailing positions are
  removed only after the new document is stored successfully.
- **Index multiple books**: Run `index` on multiple PDFs — they all go into the same database.
- **Ask in any language**: Questions can be in Hindi, English, or mixed.
- **Rate limits vary**: Gemini Developer API limits depend on the model and API
  key's tier. Check the quota assigned to your key rather than assuming a fixed rate.
- **Embedding quota handling**: indexing batches embeddings, spaces calls with an
  adaptive shared delay, honors server retry hints, and retries transient quota
  failures with exponential backoff. Daily quota exhaustion fails fast because
  waiting seconds cannot clear a daily window. Query rewrites are embedded in one
  batch to avoid multiplying request pressure.
- **Model migration**: Do not query existing vectors with a different embedding
  model, even when both models output the same number of dimensions. Create a
  new collection or reset and reindex every PDF.

## 🔧 Troubleshooting

| Issue | Solution |
|---|---|
| `GEMINI_API_KEY is not set` | Add your Gemini Developer API key to `.env` |
| `tesseract is not installed` / empty OCR output | When `OCR_BACKEND=tesseract`, run `brew install tesseract tesseract-lang` (see step 1) |
| Garbled Hindi from a PDF that looks fine | Expected — corrupt-layer detection should force OCR automatically |
| OCR gives poor results | Confirm the configured `OCR_BACKEND`, its language settings, and whether the page was routed to `direct` or `ocr`; compare backends with `benchmark_ocr.py` before changing DPI |
| `429` / rate limit errors | Check the quota for the selected backend/model/region, reduce request frequency, and retry with backoff |
| `Address already in use` on port 3000 or 8000 | A frontend or backend process is already listening. Find it with `lsof` and stop it with `Ctrl+C` in its original terminal before restarting |
| Browser still shows old UI after code/branch changes | Restart the frontend dev server, then hard-refresh the browser; restarting Uvicorn affects only the backend |
| Backend still uses old Python code | Start Uvicorn with `--reload` during development, or manually restart the existing backend process |
| `429` during evaluation or repeated questions | Wait for the relevant quota window, reduce request frequency, and inspect the reported quota metric; multi-query embeddings are batched, but query planning, reranking, and answer generation still make model calls |
| `No indexed documents` (HTTP 503) | Run `python app.py index <pdf>` first |

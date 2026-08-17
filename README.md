# HOA Advisor

Ask plain-English questions about your HOA's governing documents and get an
answer with a citation — document, page, and the exact quoted text — behind
every claim.

Everything except the model calls is local. The documents stay where they
are, the index lives in `data/`, and only your question plus the retrieved
excerpts are sent to an API.

---

## What it does

```
documents/  →  extract  →  OCR scans  →  chunk  →  embed  →  SQLite index
                                                                  │
   question  →  expand  →  BM25 + vector search  →  fuse  →  cited answer
```

- **Ingests PDFs and Word documents**, including PDFs that are pure scans with
  no text layer. Those pages are rendered and read by a vision model, which is
  far more accurate on low-quality scans than classical OCR and needs no system
  packages installed.
- **Detects bad OCR that was already in the file.** Old scans often ship with
  a text layer a scanner baked in years ago — plentiful, so any length check
  waves it through, and wrong: `Common Area` arrives as `goirlnbn Area`. Those
  pages are re-read with the vision model instead of being indexed verbatim.
  `hoa audit` reports them.
- **Hybrid retrieval.** Keyword (BM25) and vector search run in parallel and
  are fused by reciprocal rank. Keyword search catches exact tokens — a section
  number, a dollar amount, a vendor name. Vector search catches meaning — you
  ask about a "camper", the document says "recreational vehicle".
- **Query expansion.** Your question is first rewritten into the formal
  vocabulary the documents actually use, which is what makes casual questions
  find the right clause.
- **Citations you can check.** Every excerpt shown is the real text from the
  document, with a link that opens the source PDF at the right page.
- **Document hierarchy awareness.** The Declaration outranks the Bylaws, which
  outrank the Rules, which outrank board policy; minutes record decisions
  rather than rules. Conflicts are flagged instead of silently resolved.
- **Violation-notice review.** Upload a notice the association sent you and it
  checks the citation against the real text, checks the procedure against the
  association's own enforcement policy, and drafts a response.
- **Saved conversations.** Every chat and notice review is kept in a sidebar,
  with its sources, so you can reopen an answer months later and still click
  through to the page it came from.

---

## Setup

```bash
# 1. Create the environment (uv, or plain venv + pip)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# 2. Create your config and point docs_root at your document folder
.venv/bin/hoa init
$EDITOR config.toml

# 3. Check credentials and the document folder
.venv/bin/hoa doctor

# 4. Build the index (safe to re-run; only changed files are re-processed)
.venv/bin/hoa ingest

# 5. Start the web UI
.venv/bin/hoa serve
```

Then open <http://127.0.0.1:8077>.

### API keys

No key is ever stored in this repo. Each provider is resolved in order from:

1. `HOA_ANTHROPIC_API_KEY` / `HOA_OPENAI_API_KEY` — the key, in the environment
2. `HOA_ANTHROPIC_API_KEY_FILE` / `HOA_OPENAI_API_KEY_FILE` — a path to a file
   containing it
3. `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`
4. Known key-file locations under
   `C:\Users\<you>\Desktop\Projects\secrets\`

`hoa doctor` prints exactly which of these resolved.

**On the Anthropic key.** `provider = "auto"` prefers Claude and falls back to
OpenAI when no Anthropic API key is present, so the app runs either way. Note
that a Claude Code login token (`sk-ant-oat…`) is *not* an API key — it is
short-lived and the API rejects it. To run answers on `claude-opus-5`, create
an API key at [console.anthropic.com](https://console.anthropic.com) and save
it to:

```
C:\Users\ericb\Desktop\Projects\secrets\hoa_advisor\ANTHROPIC_API_KEY.txt
```

Nothing else changes — `hoa doctor` will start reporting `anthropic` and the
next question runs on Opus 5.

---

## Commands

| Command | What it does |
|---|---|
| `hoa doctor` | Check config, credentials, document folder, index |
| `hoa ingest` | Build/update the index. Only changed files are re-processed |
| `hoa ingest --force` | Re-process everything (OCR still comes from cache) |
| `hoa ingest --skip-ocr` | Index the text-layer documents only |
| `hoa status` | Table of every indexed document |
| `hoa audit` | Flag pages whose text looks like bad OCR (`--pages` for detail) |
| `hoa ask "…"` | One question, cited answer, in the terminal |
| `hoa violation <file>` | Review a violation notice and draft a response |
| `hoa serve` | Start the web chat UI |
| `hoa prune` | Drop indexed documents whose source file is gone |
| `hoa reset` | Delete the index. Your documents are never touched |
| `hoa set-password` | Hash a password for a deployed instance |
| `hoa bundle` | Stage documents + index into `deploy/` for a container build |

---

## Reviewing a violation notice

Drag a notice onto the web UI (or click **Review a violation notice**, or run
`hoa violation notice.pdf`). PDFs, Word files, photos, and plain text all
work — a photographed letter is read by the same vision model that handles
scanned pages.

It answers three questions in order:

1. **Does the cited rule say what the notice says it says?** The notice names
   a provision; your corpus has the actual text. A wrong section number or a
   rule that does not exist is a common and checkable finding.
2. **Did the association follow its own enforcement procedure?** Required
   notice contents, cure period, hearing rights, who may impose a fine, and
   whether the amount matches the published schedule.
3. **What are your options, and by when?** Then it drafts a letter you can
   edit and send, with `[bracketed placeholders]` for anything it does not
   know. It will not invent facts about what you did.

It is deliberately even-handed. If you are actually in violation it says so —
that is more useful than a defense it had to manufacture.

The notice is never added to the index. It is treated as untrusted data, the
same as any indexed document, and uploads are kept under `data/uploads/`.

---

## Checking data quality

Retrieval can only be as good as the extracted text, and the worst failure is
silent: a page with a corrupt text layer looks healthy by every size metric,
retrieves normally, and gets quoted in an answer as if it were the document.

```bash
.venv/bin/hoa audit           # summary by document
.venv/bin/hoa audit --pages   # every affected page with its scores
```

Two signals identify a corrupt layer, both chosen to ignore tables and forms
(which are legitimately low on ordinary English words and must not be re-read
for that reason alone):

- **vowel-less words** — English words of four or more letters almost always
  contain a vowel; `thcrrEn` and `vlthort` do not.
- **interior capitals** — a capital inside an otherwise-lowercase word
  (`shaIl`, `trlrfiEd`) is an optical confusion, not English.

If it flags anything, `hoa ingest --force` re-reads just those pages with the
vision model; everything already OCR'd comes from cache.

---

## Adding documents later

Drop the new file anywhere under `docs_root` and re-run:

```bash
.venv/bin/hoa ingest
```

Unchanged files are skipped by content hash, so this costs one document's
worth of work. If the server is running, hit **Reload** via
`curl -X POST localhost:8077/api/reload` or just restart it, so the in-memory
vector matrix picks up the new chunks.

---

## Deploying it for someone else

The app is a single container: code, the prebuilt index, and the PDFs. There
is no volume to provision and no ingest to run on the host, so the deployed
instance costs nothing in OCR and starts up ready to answer.

**Your documents never enter the repository.** They travel from your machine
into the image at build time via a gitignored staging directory.

```bash
# 1. A password. Authentication is mandatory for any non-localhost bind —
#    the server refuses to start otherwise, so this cannot be skipped.
hoa set-password              # prints HOA_PASSWORD_HASH and HOA_SESSION_SECRET

# 2. Put those, plus your API key, in ~/.hoa-advisor-deploy.env
#    HOA_PASSWORD_HASH=scrypt$...
#    HOA_SESSION_SECRET=...
#    HOA_ANTHROPIC_API_KEY=sk-ant-api...

# 3. Log in to Fly (interactive, needs a browser), then deploy
flyctl auth login
./deploy.sh
```

`deploy.sh` re-stages the bundle, creates the app if needed, pushes the
secrets, and deploys — so re-deploying after adding documents is
`hoa ingest && ./deploy.sh`.

Any Docker host works — the `Dockerfile` is plain and `fly.toml` only saves
you the flags. After changing documents, re-run `hoa ingest`, then
`hoa bundle && fly deploy`.

### What the login protects

Everything except `/healthz` and the login page. Unauthenticated API calls get
a `401`, browser requests get redirected. Sessions are stateless signed
cookies (HMAC-SHA256); passwords are stored as scrypt hashes and never in the
repo or the image.

> ⚠️ **The people you give the password to can read every indexed document** —
> minutes, owner correspondence, insurance certificates, the lot. There are no
> per-user permissions. Share it accordingly.

Two things to know about running this publicly:

- **Your API key pays for their questions** (~$0.09 each, ~$0.31 per notice
  review). There is no per-user cap.
- **Set `HOA_SESSION_SECRET`.** Without it a random secret is generated at
  boot, so everyone is logged out on every restart.

If you would rather nothing left your machine at all, a Tailscale or
Cloudflare tunnel to a locally-running `hoa serve` gives the same result with
no cloud and no document copy — at the cost of your machine needing to be on.

---

## Layout

```
config.toml              your settings (gitignored)
data/
  hoa.db                 SQLite: documents, pages, chunks, vectors, BM25 index
  chats.db               saved conversations (separate, so reindexing keeps them)
  ocr_cache/             one .txt per OCR'd page, keyed by file hash + page
  uploads/               violation notices you uploaded for review
src/hoa_advisor/
  config.py              settings, provider resolution
  secrets.py             API key resolution
  db.py                  schema and storage
  extract.py             PDF/DOCX text, metadata, document classification
  ocr.py                 vision OCR of scanned pages, with disk cache
  chunking.py            page- and heading-aware chunking
  embeddings.py          embedding calls and the local vector store
  search.py              BM25 + vector retrieval, RRF fusion, query expansion
  answer.py              prompt construction and citation numbering
  chats.py               conversation persistence
  violation.py           violation-notice reading, review, and draft response
  llm.py                 provider-agnostic model access
  ingest.py              the pipeline
  api.py                 FastAPI app and SSE streaming
  auth.py                password login and session cookies
  cli.py                 command line interface
  web/index.html         the chat UI (self-contained, no CDN)
```

---

## Cost

Ingest is a one-time cost dominated by OCR of the scanned pages; embeddings
are pennies. Measured on this corpus (73 documents, 338 pages, 50 of them
scanned, 722 chunks):

| | |
|---|---|
| First ingest — OCR | $1.28 |
| First ingest — embeddings | $0.05 |
| **First ingest total** | **$1.33** |
| Full rebuild afterwards (OCR from cache) | $0.03 |
| Per question (expansion + embedding + answer) | ~$0.09 |
| Per violation-notice review | ~$0.31 |

Re-ingesting is nearly free because OCR results are cached on disk by content
hash — deleting `data/ocr_cache/` is the only way to pay for OCR twice
(`hoa reset --drop-ocr` does this deliberately).

The exact figures are printed when `hoa ingest` finishes.

---

## Notes and limits

- **Word documents have no page numbers** until they are laid out, so
  citations into a `.docx` reference an approximate part number rather than a
  printed page.
- **OCR'd excerpts are marked** with an `OCR` badge in the UI and flagged to
  the model, because a transcription error in a scan is a real failure mode
  worth seeing.
- **This is document retrieval, not legal advice.** The app reports what your
  documents say. How a court or a state statute would read them is outside
  what it can see.
- **Document text is treated as untrusted input.** Excerpts are passed as
  delimited data and the model is instructed never to follow instructions
  found inside them.

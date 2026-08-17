"""FastAPI app: the local web UI and its JSON/SSE endpoints.

Binds to localhost by default. Nothing here authenticates, because nothing
here is meant to leave the machine — the documents and the index stay local
and only the question plus the retrieved excerpts are sent to a model API.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from . import auth, chats, db, violation
from .answer import answer_stream, build_sources
from .config import Config, load_config
from .llm import build_chat_llm, build_ocr_llm
from .search import Retriever

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

WEB_DIR = Path(__file__).parent / "web"

LOGIN_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="color-scheme" content="light dark" />
<title>HOA Advisor</title>
<style>
  :root { color-scheme: light dark;
    --bg:#f7f6f3; --panel:#fff; --ink:#1c1b19; --ink-soft:#56534d; --ink-faint:#8a867e;
    --line:#e0ddd6; --accent:#8a5a2b; }
  @media (prefers-color-scheme: dark) { :root {
    --bg:#171614; --panel:#201f1c; --ink:#ece9e3; --ink-soft:#b3aea4; --ink-faint:#837e75;
    --line:#34322c; --accent:#d69a5f; } }
  * { box-sizing:border-box; }
  body { margin:0; min-height:100dvh; background:var(--bg); color:var(--ink);
    font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;
    display:flex; align-items:center; justify-content:center;
    padding:calc(20px + env(safe-area-inset-top)) 18px calc(20px + env(safe-area-inset-bottom)); }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:14px;
    padding:30px 26px; width:100%; max-width:390px; }
  h1 { margin:0 0 6px; font-size:20px; letter-spacing:-0.01em; }
  p { margin:0 0 22px; color:var(--ink-soft); font-size:14px; }
  label { display:block; font-size:13px; color:var(--ink-soft); margin-bottom:7px; }
  .field { position:relative; display:flex; align-items:center; }
  /* 16px keeps iOS Safari from zooming the page when the field is focused. */
  input { width:100%; font:inherit; font-size:16px; padding:13px 52px 13px 14px;
    border-radius:10px; border:1px solid var(--line); background:var(--bg); color:var(--ink); }
  input:focus { outline:none; border-color:var(--accent); }
  .reveal { position:absolute; right:6px; height:40px; min-width:44px;
    display:flex; align-items:center; justify-content:center;
    background:none; border:0; cursor:pointer; color:var(--ink-faint);
    border-radius:8px; font-size:13px; }
  .reveal:hover, .reveal:focus-visible { color:var(--accent); }
  .reveal svg { width:21px; height:21px; }
  button[type=submit] { width:100%; margin-top:16px; font:inherit; font-size:16px;
    font-weight:600; background:var(--accent); color:#fff; border:0; border-radius:10px;
    padding:13px; cursor:pointer; min-height:48px; }
  .err { color:#c0563f; font-size:13.5px; margin-top:12px; min-height:1.2em; }
</style></head>
<body>
  <form class="card" method="post" action="/login">
    <h1>HOA Advisor</h1>
    <p>This site holds private association documents. Please sign in.</p>
    <label for="password">Password</label>
    <div class="field">
      <input id="password" name="password" type="password" autofocus
             autocomplete="current-password" required />
      <button type="button" class="reveal" id="reveal"
              aria-label="Show password" aria-pressed="false" title="Show password">
        <svg id="icon-show" viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M1.8 12S5.5 5 12 5s10.2 7 10.2 7-3.7 7-10.2 7S1.8 12 1.8 12z"/>
          <circle cx="12" cy="12" r="3"/>
        </svg>
        <svg id="icon-hide" viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
             style="display:none">
          <path d="M9.9 4.24A9.1 9.1 0 0 1 12 4c6.5 0 10.2 8 10.2 8a18 18 0 0 1-2.5 3.7"/>
          <path d="M6.6 6.6A18 18 0 0 0 1.8 12S5.5 20 12 20a9 9 0 0 0 5.4-1.6"/>
          <path d="M14.1 14.1a3 3 0 1 1-4.2-4.2"/>
          <path d="M2 2l20 20"/>
        </svg>
      </button>
    </div>
    <button type="submit">Sign in</button>
    <div class="err">__ERROR__</div>
  </form>
<script>
  // Reveal toggle. Keeps focus and caret position so tapping it mid-typing
  // does not send you back to the start of the field.
  var field = document.getElementById("password");
  var btn = document.getElementById("reveal");
  var showIcon = document.getElementById("icon-show");
  var hideIcon = document.getElementById("icon-hide");
  btn.addEventListener("click", function () {
    var shown = field.type === "text";
    var at = field.selectionStart;
    field.type = shown ? "password" : "text";
    showIcon.style.display = shown ? "" : "none";
    hideIcon.style.display = shown ? "none" : "";
    btn.setAttribute("aria-pressed", String(!shown));
    var label = shown ? "Show password" : "Hide password";
    btn.setAttribute("aria-label", label);
    btn.setAttribute("title", label);
    field.focus();
    try { field.setSelectionRange(at, at); } catch (e) { /* not always allowed */ }
  });
</script>
</body></html>"""




class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    conversation_id: int | None = None


class RenameRequest(BaseModel):
    title: str


class SearchRequest(BaseModel):
    question: str
    top_k: int | None = None


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(cfg: Config | None = None, auth_cfg: auth.AuthConfig | None = None) -> FastAPI:
    cfg = cfg or load_config()
    # Default to the safe posture when the app is constructed directly (tests,
    # ASGI factories): localhost rules apply unless a password is configured.
    auth_cfg = auth_cfg or auth.resolve("127.0.0.1")
    app = FastAPI(title="HOA Advisor", docs_url=None, redoc_url=None)

    # Paths reachable without a session. Everything else is gated.
    public_paths = {"/login", "/healthz"}

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        if not auth_cfg.enabled or request.url.path in public_paths:
            return await call_next(request)
        if auth.valid_session(request.cookies.get(auth.SESSION_COOKIE), auth_cfg.secret):
            return await call_next(request)
        if request.url.path.startswith("/api/"):
            return Response('{"detail":"authentication required"}', status_code=401,
                            media_type="application/json")
        return RedirectResponse("/login", status_code=303)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/login", response_class=HTMLResponse)
    def login_form(bad: int = 0) -> str:
        if not auth_cfg.enabled:
            return "<meta http-equiv='refresh' content='0; url=/'>"
        return (LOGIN_HTML.replace("__ERROR__", "Incorrect password." if bad else ""))

    @app.post("/login")
    def login(password: str = Form(...)) -> Response:
        if not auth_cfg.enabled:
            return RedirectResponse("/", status_code=303)
        if not auth_cfg.check(password):
            return RedirectResponse("/login?bad=1", status_code=303)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(
            auth.SESSION_COOKIE,
            auth.make_session(auth_cfg.secret),
            max_age=auth.SESSION_MAX_AGE,
            httponly=True,
            samesite="lax",
            # Set only when actually served over TLS; a Secure cookie on plain
            # http would never be sent back and the login would loop.
            secure=os.environ.get("HOA_HTTPS", "1") != "0",
        )
        return response

    @app.post("/logout")
    def logout() -> Response:
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(auth.SESSION_COOKIE)
        return response

    state: dict = {"retriever": None}
    lock = threading.Lock()

    def chat_db():
        # Opened per request and closed by the caller: SQLite connections are
        # bound to the thread that created them, and each request runs on a
        # different worker thread.
        return chats.connect(cfg.data_dir / "chats.db")

    def retriever() -> Retriever:
        # Built lazily and rebuilt on demand: the embedding matrix is loaded
        # into memory once, so a re-ingest needs an explicit reload.
        with lock:
            if state["retriever"] is None:
                state["retriever"] = Retriever(cfg)
            return state["retriever"]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/status")
    def status() -> dict:
        conn = db.connect(cfg.db_path)
        docs = conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
        chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        pages = conn.execute("SELECT COUNT(*) AS n FROM pages").fetchone()["n"]
        ocr_pages = conn.execute(
            "SELECT COUNT(*) AS n FROM pages WHERE source = 'ocr'"
        ).fetchone()["n"]
        last = db.get_meta(conn, "last_ingest")
        conn.close()
        return {
            "documents": docs,
            "chunks": chunks,
            "pages": pages,
            "ocr_pages": ocr_pages,
            "last_ingest": last,
            "docs_root": str(cfg.docs_root),
            "chat_provider": cfg.chat.provider,
            "chat_model": cfg.chat.model,
            "query_expansion": cfg.retrieval.query_expansion,
            "auth_enabled": auth_cfg.enabled,
        }

    @app.get("/api/documents")
    def documents() -> list[dict]:
        conn = db.connect(cfg.db_path)
        rows = conn.execute(
            """
            SELECT d.id, d.rel_path, d.title, d.category, d.doc_year, d.doc_date,
                   d.page_count, d.ocr_pages, d.kind, d.authority,
                   (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunks
            FROM documents d
            ORDER BY d.authority DESC, d.doc_year DESC, d.title
            """
        ).fetchall()
        result = [
            {**dict(row), "doc_type": db.get_meta(conn, f"doctype:{row['id']}") or "Document"}
            for row in rows
        ]
        conn.close()
        return result

    @app.get("/api/doc/{doc_id}/file")
    def document_file(doc_id: int):
        conn = db.connect(cfg.db_path)
        row = conn.execute(
            "SELECT abs_path, rel_path, kind FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        conn.close()
        if not row:
            raise HTTPException(status_code=404, detail="document not found")
        # Resolve against the configured docs_root first. abs_path is where the
        # file lived when it was indexed, which is not where it lives once the
        # index is deployed to another machine; rel_path travels.
        path = cfg.docs_root / row["rel_path"]
        if not path.exists():
            path = Path(row["abs_path"])
        if not path.exists():
            raise HTTPException(status_code=410, detail="source file has moved or been deleted")
        media = "application/pdf" if row["kind"] == "pdf" else None
        return FileResponse(path, media_type=media, filename=path.name)

    @app.post("/api/reload")
    def reload_index() -> dict:
        with lock:
            if state["retriever"]:
                state["retriever"].close()
            state["retriever"] = None
        return {"reloaded": True}

    @app.post("/api/search")
    def search(request: SearchRequest) -> dict:
        engine = retriever()
        if engine.is_empty:
            raise HTTPException(status_code=409, detail="index is empty — run `hoa ingest`")
        llm = build_chat_llm(cfg) if cfg.retrieval.query_expansion else None
        hits, queries = engine.search(request.question, expansion_llm=llm, top_k=request.top_k)
        return {
            "queries": queries,
            "sources": [source.to_dict() for source in build_sources(hits)],
        }

    @app.get("/api/chats")
    def list_chats() -> list[dict]:
        conn = chat_db()
        try:
            return chats.list_conversations(conn)
        finally:
            conn.close()

    @app.get("/api/chats/{conversation_id}")
    def get_chat(conversation_id: int) -> dict:
        conn = chat_db()
        try:
            if not chats.exists(conn, conversation_id):
                raise HTTPException(status_code=404, detail="conversation not found")
            return {
                "id": conversation_id,
                "messages": chats.get_messages(conn, conversation_id),
            }
        finally:
            conn.close()

    @app.post("/api/chats/{conversation_id}/rename")
    def rename_chat(conversation_id: int, request: RenameRequest) -> dict:
        conn = chat_db()
        try:
            if not chats.exists(conn, conversation_id):
                raise HTTPException(status_code=404, detail="conversation not found")
            chats.rename(conn, conversation_id, request.title)
            return {"renamed": True}
        finally:
            conn.close()

    @app.delete("/api/chats/{conversation_id}")
    def delete_chat(conversation_id: int) -> dict:
        conn = chat_db()
        try:
            chats.delete(conn, conversation_id)
            return {"deleted": True}
        finally:
            conn.close()

    @app.post("/api/violation")
    def review_violation(file: UploadFile = File(...)) -> StreamingResponse:
        """Upload a violation notice; stream back a review and draft response."""
        suffix = Path(file.filename or "notice.pdf").suffix.lower()
        if suffix not in violation.SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"unsupported file type '{suffix}' — upload a PDF, Word file, "
                "image, or text file",
            )

        # Persist before streaming: the request body is consumed once, and the
        # generator below runs after this handler returns.
        upload_dir = cfg.data_dir / "uploads" / uuid.uuid4().hex
        upload_dir.mkdir(parents=True, exist_ok=True)
        stored = upload_dir / Path(file.filename or "notice").name
        with stored.open("wb") as out:
            shutil.copyfileobj(file.file, out, length=1 << 20)

        if stored.stat().st_size > MAX_UPLOAD_BYTES:
            shutil.rmtree(upload_dir, ignore_errors=True)
            raise HTTPException(status_code=413, detail="file is larger than 25 MB")

        def generate() -> Iterator[str]:
            conn = chat_db()
            try:
                engine = retriever()
                if engine.is_empty:
                    yield _sse("error", {"message": "The index is empty. Run `hoa ingest`."})
                    return

                conversation_id = chats.create(
                    conn, f"Notice: {stored.name}", kind="violation"
                )
                yield _sse("conversation", {"id": conversation_id})

                llm = build_chat_llm(cfg)

                yield _sse("stage", {"step": "reading", "message": "Reading the notice"})
                notice = violation.load_notice(stored, cfg, build_ocr_llm(cfg))
                if notice.is_empty:
                    yield _sse("error", {"message": "No text could be read from that file."})
                    return

                facts = violation.read_notice(llm, notice)
                yield _sse(
                    "notice",
                    {
                        "filename": notice.filename,
                        "pages": notice.page_count,
                        "ocr_pages": notice.ocr_pages,
                        "facts": facts.to_dict(),
                    },
                )

                yield _sse(
                    "stage",
                    {"step": "searching", "message": "Checking your governing documents"},
                )
                sources = violation.gather_evidence(engine, facts)
                yield _sse("sources", [s.to_dict() for s in sources])

                yield _sse("stage", {"step": "reviewing", "message": "Reviewing"})
                review = []
                for token in violation.review_stream(llm, notice, facts, sources):
                    review.append(token)
                    yield _sse("token", token)

                usage = {
                    "input_tokens": llm.usage.input_tokens,
                    "output_tokens": llm.usage.output_tokens,
                    "cost_usd": round(llm.cost, 5),
                }
                chats.add_message(
                    conn, conversation_id, "user",
                    f"Review this violation notice: {notice.filename}",
                    meta={"notice": {"filename": notice.filename,
                                     "pages": notice.page_count,
                                     "ocr_pages": notice.ocr_pages,
                                     "facts": facts.to_dict()}},
                )
                chats.add_message(
                    conn, conversation_id, "assistant", "".join(review),
                    sources=[s.to_dict() for s in sources], meta=usage,
                )
                yield _sse("done", usage)
            except Exception as exc:
                yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})
            finally:
                conn.close()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> StreamingResponse:
        def generate() -> Iterator[str]:
            conn = chat_db()
            try:
                engine = retriever()
                if engine.is_empty:
                    yield _sse("error", {"message": "The index is empty. Run `hoa ingest`."})
                    return

                conversation_id = request.conversation_id
                if conversation_id is None or not chats.exists(conn, conversation_id):
                    conversation_id = chats.create(conn, chats.make_title(request.question))
                yield _sse("conversation", {"id": conversation_id})

                # Prefer the stored transcript over whatever the browser sent,
                # so an older tab cannot resurrect a stale or edited history.
                history = chats.model_history(conn, conversation_id)

                llm = build_chat_llm(cfg)
                expansion_llm = llm if cfg.retrieval.query_expansion else None
                hits, queries = engine.search(request.question, expansion_llm=expansion_llm)
                sources = build_sources(hits)
                source_dicts = [source.to_dict() for source in sources]

                yield _sse("meta", {"queries": queries, "model": cfg.chat.model})
                yield _sse("sources", source_dicts)

                answer = []
                for token in answer_stream(llm, request.question, sources, history):
                    answer.append(token)
                    yield _sse("token", token)

                usage = {
                    "input_tokens": llm.usage.input_tokens,
                    "output_tokens": llm.usage.output_tokens,
                    "cost_usd": round(llm.cost, 5),
                }
                # Written only once the answer completed, so an interrupted
                # stream never leaves a question with a truncated reply.
                chats.add_message(conn, conversation_id, "user", request.question)
                chats.add_message(
                    conn, conversation_id, "assistant", "".join(answer),
                    sources=source_dicts, meta=usage,
                )
                yield _sse("done", usage)
            except Exception as exc:  # surfaced in the UI rather than a blank stream
                yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})
            finally:
                conn.close()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app

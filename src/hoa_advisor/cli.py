"""Command line interface: ingest, ask, serve, status, doctor."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import auth, db, extract, secrets, violation
from .answer import answer_stream, build_sources
from .config import PROJECT_ROOT, load_config
from .ingest import ingest as run_ingest
from .ingest import prune as run_prune
from .llm import build_chat_llm, build_ocr_llm
from .search import Retriever

app = typer.Typer(add_completion=False, help="Ask questions about your HOA documents.")
console = Console()


def _cfg():
    return load_config()


@app.command()
def doctor() -> None:
    """Check configuration, credentials, and the document folder."""
    cfg = _cfg()
    console.print(f"[bold]config[/bold]      {PROJECT_ROOT / 'config.toml'}")
    console.print(f"[bold]docs_root[/bold]   {cfg.docs_root}")
    console.print(f"[bold]data_dir[/bold]    {cfg.data_dir}")

    if cfg.docs_root.exists():
        files = extract.discover(cfg.docs_root)
        console.print(f"[green]OK[/green]          {len(files)} document(s) found")
    else:
        console.print("[red]MISSING[/red]     docs_root does not exist")

    for provider in ("anthropic", "openai"):
        ok, message = secrets.key_status(provider)
        console.print(f"[{'green' if ok else 'yellow'}]{'OK' if ok else '--'}[/]          {message}")

    console.print(f"[bold]chat[/bold]        {cfg.chat.provider} / {cfg.chat.model}")
    console.print(f"[bold]ocr[/bold]         {cfg.ocr.provider} / {cfg.ocr.model}")
    console.print(f"[bold]embeddings[/bold]  {cfg.embeddings.model} ({cfg.embeddings.dim}d)")

    if cfg.db_path.exists():
        conn = db.connect(cfg.db_path)
        docs = conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
        chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        conn.close()
        console.print(f"[bold]index[/bold]       {docs} document(s), {chunks} chunk(s)")
    else:
        console.print("[yellow]index[/yellow]       not built yet — run `hoa ingest`")


@app.command()
def ingest(
    force: bool = typer.Option(False, "--force", help="Re-process documents even if unchanged."),
    skip_ocr: bool = typer.Option(False, "--skip-ocr", help="Skip vision OCR of scanned pages."),
    limit: int = typer.Option(0, "--limit", help="Only process the first N documents."),
) -> None:
    """Index the document folder. Safe to re-run; only changed files are re-processed."""
    cfg = _cfg()

    def on_event(kind: str, message: str) -> None:
        colors = {
            "start": "cyan",
            "ocr": "magenta",
            "ocr-page": "magenta",
            "done": "green",
            "skip": "dim",
            "error": "red",
            "embed": "yellow",
            "embed-progress": "yellow",
            "empty": "yellow",
        }
        prefix = {"skip": "skip", "error": "FAIL"}.get(kind, kind)
        console.print(f"[{colors.get(kind, 'white')}]{prefix:>13}[/] {message}")

    report = run_ingest(
        cfg, force=force, skip_ocr=skip_ocr, limit=limit or None, on_event=on_event
    )

    console.print()
    table = Table(title="Ingest complete", show_header=False, box=None)
    table.add_row("scanned", str(report.scanned))
    table.add_row("added", str(report.added))
    table.add_row("updated", str(report.updated))
    table.add_row("skipped (unchanged)", str(report.skipped))
    table.add_row("pages", str(report.pages))
    table.add_row("pages OCR'd", str(report.ocr_pages))
    table.add_row("chunks embedded", str(report.chunks))
    table.add_row("OCR cost", f"${report.ocr_cost:.3f}")
    table.add_row("embedding cost", f"${report.embed_cost:.3f}")
    table.add_row("total", f"${report.total_cost:.3f}")
    console.print(table)

    if report.empty:
        console.print("\n[yellow]Indexed but not searchable (no text extracted):[/yellow]")
        for rel_path in report.empty:
            console.print(f"  {rel_path}")

    if report.failed:
        console.print("\n[red]Failed documents:[/red]")
        for rel_path, error in report.failed:
            console.print(f"  {rel_path}\n    {error}")


@app.command()
def prune() -> None:
    """Drop indexed documents whose source file no longer exists."""
    removed = run_prune(_cfg())
    if removed:
        for rel_path in removed:
            console.print(f"[red]removed[/red] {rel_path}")
    else:
        console.print("[green]Nothing to prune.[/green]")


@app.command()
def status() -> None:
    """Show what is indexed."""
    cfg = _cfg()
    if not cfg.db_path.exists():
        console.print("[yellow]No index yet. Run `hoa ingest`.[/yellow]")
        raise typer.Exit(1)

    conn = db.connect(cfg.db_path)
    rows = conn.execute(
        """
        SELECT d.id, d.title, d.category, d.doc_year, d.page_count, d.ocr_pages, d.authority,
               (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunks
        FROM documents d ORDER BY d.authority DESC, d.doc_year DESC, d.title
        """
    ).fetchall()

    table = Table(title=f"{len(rows)} indexed document(s)")
    table.add_column("Title", overflow="fold", max_width=52)
    table.add_column("Category")
    table.add_column("Year", justify="right")
    table.add_column("Pages", justify="right")
    table.add_column("OCR", justify="right")
    table.add_column("Chunks", justify="right")
    for row in rows:
        table.add_row(
            row["title"],
            row["category"],
            str(row["doc_year"] or "—"),
            str(row["page_count"]),
            str(row["ocr_pages"] or "—"),
            str(row["chunks"]),
        )
    console.print(table)
    console.print(f"\nLast ingest: {db.get_meta(conn, 'last_ingest') or 'never'}")
    conn.close()


@app.command()
def audit(
    show_pages: bool = typer.Option(False, "--pages", help="List every affected page."),
) -> None:
    """Check indexed text quality and flag pages that look like bad OCR.

    Catches the failure mode a length check misses: a scanned page carrying a
    bad OCR layer baked in by the scanner. It has plenty of text, so it looks
    healthy, but the text is wrong — and wrong text gets retrieved and quoted.
    """
    from .ocr import garble_score, looks_garbled

    cfg = _cfg()
    if not cfg.db_path.exists():
        console.print("[yellow]No index yet. Run `hoa ingest`.[/yellow]")
        raise typer.Exit(1)

    conn = db.connect(cfg.db_path)
    rows = conn.execute(
        """SELECT p.page_no, p.text, p.source, d.title, d.rel_path
           FROM pages p JOIN documents d ON d.id = p.doc_id
           ORDER BY d.authority DESC, d.title, p.page_no"""
    ).fetchall()

    by_doc: dict[str, dict] = {}
    flagged: list[tuple] = []
    for row in rows:
        entry = by_doc.setdefault(
            row["title"], {"bad": 0, "total": 0, "empty": 0, "path": row["rel_path"]}
        )
        entry["total"] += 1
        if not row["text"].strip():
            entry["empty"] += 1
        elif looks_garbled(row["text"]):
            entry["bad"] += 1
            novowel, oddcap, _ = garble_score(row["text"])
            flagged.append((row["title"], row["page_no"], row["source"], novowel, oddcap))
    conn.close()

    problems = {t: e for t, e in by_doc.items() if e["bad"] or e["empty"]}
    if not problems:
        console.print(
            f"[green]No text-quality problems found[/green] across "
            f"{len(rows)} pages in {len(by_doc)} documents."
        )
        return

    table = Table(title="Pages with unusable text")
    table.add_column("Document", overflow="fold", max_width=50)
    table.add_column("Garbled", justify="right")
    table.add_column("Empty", justify="right")
    table.add_column("Pages", justify="right")
    for title, entry in sorted(problems.items(), key=lambda kv: -kv[1]["bad"]):
        table.add_row(
            title,
            str(entry["bad"] or "—"),
            str(entry["empty"] or "—"),
            str(entry["total"]),
        )
    console.print(table)

    if show_pages:
        detail = Table(title="Affected pages")
        detail.add_column("Document", overflow="fold", max_width=44)
        detail.add_column("Page", justify="right")
        detail.add_column("Source")
        detail.add_column("vowel-less", justify="right")
        detail.add_column("odd-caps", justify="right")
        for title, page_no, source, novowel, oddcap in flagged:
            detail.add_row(title, str(page_no), source, f"{novowel:.3f}", f"{oddcap:.3f}")
        console.print(detail)

    console.print(
        "\n[yellow]Re-read these with the vision model:[/yellow] `hoa ingest --force`\n"
        "[dim]Cached OCR is reused, so only the flagged pages are re-read.[/dim]"
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question about the HOA documents."),
    top_k: int = typer.Option(0, "--top-k", help="Override how many excerpts to retrieve."),
    show_sources: bool = typer.Option(True, "--sources/--no-sources"),
) -> None:
    """Ask one question and print a cited answer."""
    cfg = _cfg()
    retriever = Retriever(cfg)
    if retriever.is_empty:
        console.print("[red]The index is empty. Run `hoa ingest` first.[/red]")
        raise typer.Exit(1)

    llm = build_chat_llm(cfg)
    expansion_llm = llm if cfg.retrieval.query_expansion else None

    with console.status("Searching documents…"):
        hits, _queries = retriever.search(
            question, expansion_llm=expansion_llm, top_k=top_k or None
        )
    sources = build_sources(hits)

    console.print()
    for token in answer_stream(llm, question, sources):
        console.print(token, end="", markup=False, highlight=False)
    console.print("\n")

    if show_sources and sources:
        table = Table(title="Sources", show_lines=False)
        table.add_column("#", justify="right")
        table.add_column("Document", overflow="fold", max_width=46)
        table.add_column("Where")
        table.add_column("Section", overflow="fold", max_width=28)
        for source in sources:
            table.add_row(
                str(source.number),
                f"{source.title}" + (f" ({source.doc_year})" if source.doc_year else ""),
                source.page_label,
                source.heading or "—",
            )
        console.print(table)

    console.print(f"[dim]{llm.model} · ${llm.cost:.4f} this question[/dim]")
    retriever.close()


@app.command(name="violation")
def review_violation(
    path: Path = typer.Argument(..., help="Path to the violation notice (PDF, DOCX, image, txt)."),
    show_sources: bool = typer.Option(False, "--sources/--no-sources"),
) -> None:
    """Review a violation notice against your documents and draft a response."""
    cfg = _cfg()
    if not path.exists():
        console.print(f"[red]No such file:[/red] {path}")
        raise typer.Exit(1)

    retriever = Retriever(cfg)
    if retriever.is_empty:
        console.print("[red]The index is empty. Run `hoa ingest` first.[/red]")
        raise typer.Exit(1)

    llm = build_chat_llm(cfg)

    with console.status("Reading the notice…"):
        notice = violation.load_notice(path, cfg, build_ocr_llm(cfg))
    if notice.is_empty:
        console.print("[red]No text could be read from that file.[/red]")
        raise typer.Exit(1)

    with console.status("Extracting the claims…"):
        facts = violation.read_notice(llm, notice)

    table = Table(title=f"Notice: {notice.filename}", show_header=False, box=None)
    table.add_row("alleged", facts.alleged_violation or "—")
    table.add_row("cites", "; ".join(facts.cited_provisions) or "—")
    table.add_row("deadline", facts.deadline or "—")
    table.add_row("penalty", facts.fine_or_penalty or "—")
    table.add_row("sender", facts.sender or "—")
    console.print(table)

    with console.status("Checking your governing documents…"):
        sources = violation.gather_evidence(retriever, facts)
    console.print(f"[dim]{len(sources)} excerpts retrieved[/dim]\n")

    for token in violation.review_stream(llm, notice, facts, sources):
        console.print(token, end="", markup=False, highlight=False)
    console.print("\n")

    if show_sources and sources:
        src_table = Table(title="Sources")
        src_table.add_column("#", justify="right")
        src_table.add_column("Document", overflow="fold", max_width=46)
        src_table.add_column("Where")
        for source in sources:
            src_table.add_row(str(source.number), source.title, source.page_label)
        console.print(src_table)

    console.print(f"[dim]{llm.model} · ${llm.cost:.4f} this review[/dim]")
    retriever.close()


@app.command()
def bundle(
    out: Path = typer.Option(Path("deploy"), "--out", help="Staging directory."),
    documents: bool = typer.Option(True, "--documents/--no-documents",
                                   help="Include source PDFs (needed for 'Open PDF' links)."),
) -> None:
    """Stage documents + index for deployment.

    Docker can only read files inside the build context, and your documents
    live outside the project. This copies them (and the built index) into a
    gitignored staging directory that the image is built from — so the private
    material reaches the container without ever entering the repository.
    """
    cfg = _cfg()
    if not cfg.db_path.exists():
        console.print("[red]No index. Run `hoa ingest` first.[/red]")
        raise typer.Exit(1)

    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)

    for name in ("hoa.db", "chats.db"):
        source = cfg.data_dir / name
        if source.exists():
            shutil.copy2(source, out / "data" / name)
            console.print(f"[green]copied[/green] data/{name}")

    if cfg.ocr_cache_dir.exists():
        target = out / "data" / "ocr_cache"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(cfg.ocr_cache_dir, target)
        console.print("[green]copied[/green] data/ocr_cache")

    if documents:
        target = out / "documents"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(cfg.docs_root, target)
        count = sum(1 for _ in target.rglob("*") if _.is_file())
        console.print(f"[green]copied[/green] {count} document(s)")

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    console.print(f"\n[bold]{out}/[/bold] is {total / 1_048_576:.0f} MB")
    console.print("[yellow]This directory contains private documents.[/yellow] "
                  "It is gitignored; do not commit it.")
    console.print("\nNext: [bold]fly deploy[/bold]  (or `docker build .`)")


@app.command(name="set-password")
def set_password() -> None:
    """Hash a password for a deployed instance, for HOA_PASSWORD_HASH."""
    password = typer.prompt("Password", hide_input=True, confirmation_prompt=True)
    if len(password) < 8:
        console.print("[red]Use at least 8 characters.[/red]")
        raise typer.Exit(1)
    console.print("\n[green]Set this on your host:[/green]\n")
    console.print(f"HOA_PASSWORD_HASH={auth.hash_password(password)}")
    console.print(
        "\n[dim]Also set HOA_SESSION_SECRET to a random string so logins "
        "survive restarts:[/dim]"
    )
    import secrets as pysecrets

    console.print(f"HOA_SESSION_SECRET={pysecrets.token_urlsafe(32)}")


@app.command()
def serve(
    host: str = typer.Option("", help="Override the configured host."),
    port: int = typer.Option(0, help="Override the configured port."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes."),
) -> None:
    """Start the web chat UI."""
    import uvicorn

    cfg = _cfg()
    # PORT is what every container host injects; honour it before the config.
    bind_host = host or os.environ.get("HOA_HOST") or cfg.server.host
    bind_port = port or int(os.environ.get("PORT") or 0) or cfg.server.port

    try:
        auth_cfg = auth.resolve(bind_host)
    except auth.AuthError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(f"[green]HOA Advisor[/green] → http://{bind_host}:{bind_port}")
    console.print(f"[dim]{cfg.chat.provider} / {cfg.chat.model}[/dim]")
    console.print(
        "[dim]auth: password required[/dim]\n"
        if auth_cfg.enabled
        else "[dim]auth: off (localhost only)[/dim]\n"
    )

    if reload:
        uvicorn.run(
            "hoa_advisor.api:create_app",
            factory=True,
            host=bind_host,
            port=bind_port,
            reload=True,
        )
    else:
        from .api import create_app

        uvicorn.run(
            create_app(cfg, auth_cfg), host=bind_host, port=bind_port, log_level="warning"
        )


@app.command()
def init() -> None:
    """Create config.toml from the example, if it does not exist."""
    target = PROJECT_ROOT / "config.toml"
    if target.exists():
        console.print(f"[yellow]{target} already exists.[/yellow]")
        raise typer.Exit(1)
    shutil.copy(PROJECT_ROOT / "config.example.toml", target)
    console.print(f"[green]Created[/green] {target}")


@app.command()
def reset(
    yes: bool = typer.Option(False, "--yes", help="Do not prompt."),
    keep_ocr: bool = typer.Option(True, "--keep-ocr/--drop-ocr", help="Keep the OCR cache."),
) -> None:
    """Delete the index. Documents are never touched."""
    cfg = _cfg()
    if not yes:
        typer.confirm(f"Delete the index at {cfg.db_path}?", abort=True)
    for path in (cfg.db_path, Path(f"{cfg.db_path}-wal"), Path(f"{cfg.db_path}-shm")):
        path.unlink(missing_ok=True)
    if not keep_ocr and cfg.ocr_cache_dir.exists():
        shutil.rmtree(cfg.ocr_cache_dir)
        console.print("[red]Dropped[/red] OCR cache — re-ingest will pay for OCR again.")
    console.print("[green]Index deleted.[/green] Your documents were not modified.")


if __name__ == "__main__":
    app()

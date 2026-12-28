"""Corpus creation & normalization."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import track

app = typer.Typer(help="Corpus creation & normalization.")
console = Console()

TEXT_EXTS = {".txt", ".md", ".text"}
PDF_EXTS = {".pdf"}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "corpus"


def _extract_pdf(path: Path) -> str:
    try:
        import fitz  # pymupdf
    except ImportError:
        console.print("[red]pymupdf is not installed — cannot read PDFs.[/red]")
        console.print("Install with:  [bold]uv add pymupdf[/bold]")
        raise typer.Exit(code=1)
    doc = fitz.open(path)
    try:
        return "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()


@app.command()
def init(name: str = typer.Argument(..., help="Name (or path) for the new corpus.")) -> None:
    """Initialize a new corpus directory (documents/ + manifest.json)."""
    path = Path(name)
    (path / "documents").mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": path.name,
        "created": datetime.now(timezone.utc).isoformat(),
        "documents": [],
    }
    (path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    console.print(f"[green]Corpus initialized[/green] at [cyan]{path.resolve()}[/cyan]")


@app.command()
def build(
    name: str = typer.Argument(..., help="Corpus directory (from `helga corpus init`)."),
    source: Path = typer.Option(..., "--from", help="Directory of raw files to ingest."),
) -> None:
    """Normalize raw .txt/.md/.pdf files into the corpus (documents/ + manifest)."""
    corpus = Path(name)
    manifest_path = corpus / "manifest.json"
    if not manifest_path.exists():
        console.print(
            f"[red]No manifest at {manifest_path}.[/red] "
            f"Run `helga corpus init {name}` first."
        )
        raise typer.Exit(code=1)

    if not source.is_dir():
        console.print(f"[red]Source directory not found:[/red] {source}")
        raise typer.Exit(code=1)

    files = sorted(
        f
        for f in source.iterdir()
        if f.is_file() and f.suffix.lower() in (TEXT_EXTS | PDF_EXTS)
    )
    if not files:
        console.print(f"[yellow]No .txt/.md/.pdf files in {source}.[/yellow]")
        raise typer.Exit(code=1)

    manifest = json.loads(manifest_path.read_text())
    docs_dir = corpus / "documents"
    added = 0

    for f in track(files, description="Normalizing…"):
        ext = f.suffix.lower()
        text = f.read_text(encoding="utf-8", errors="replace") if ext in TEXT_EXTS else _extract_pdf(f)
        if not text.strip():
            console.print(f"[yellow]Skipping empty file[/yellow] {f.name}")
            continue

        doc_id = _slugify(f.stem)
        if (docs_dir / f"{doc_id}.txt").exists():
            n = 2
            while (docs_dir / f"{doc_id}-{n}.txt").exists():
                n += 1
            doc_id = f"{doc_id}-{n}"

        (docs_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        meta = {
            "id": doc_id,
            "title": f.stem,
            "source": str(f),
            "format": ext.lstrip("."),
            "language": None,
            "chars": len(text),
            "added": datetime.now(timezone.utc).isoformat(),
        }
        (docs_dir / f"{doc_id}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False)
        )
        manifest["documents"].append(meta)
        added += 1

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    console.print(f"[green]Added {added} document(s)[/green] to [cyan]{corpus.resolve()}[/cyan]")


@app.command("import")
def import_corpus(
    pkl: Path = typer.Argument(..., help="Path to a LostGen-style .pkl (pandas DataFrame)."),
    out: Path = typer.Option(..., "--out", help="Output corpus directory."),
    author: str = typer.Option(None, "--author", help="Filter to this author."),
    types: str = typer.Option(None, "--types", help="Comma-separated types, e.g. 'Novels,Short stories'."),
) -> None:
    """Import a LostGen .pkl into a HELGA corpus (documents/ + manifest.json)."""
    import pandas as pd

    df = pd.read_pickle(pkl)
    if author:
        df = df[df["author"] == author]
    if types:
        wanted = [t.strip() for t in types.split(",")]
        df = df[df["type"].isin(wanted)]
    if df.empty:
        console.print("[red]No documents matched the filters.[/red]")
        raise typer.Exit(code=1)

    out.mkdir(parents=True, exist_ok=True)
    docs_dir = out / "documents"
    docs_dir.mkdir(exist_ok=True)
    manifest = {
        "name": out.name,
        "created": datetime.now(timezone.utc).isoformat(),
        "documents": [],
    }

    added = 0
    for _, row in df.iterrows():
        text = str(row["text"]).strip()
        if not text:
            continue
        title = str(row["title"]).strip()
        doc_id = _slugify(title) or "doc"
        if (docs_dir / f"{doc_id}.txt").exists():
            n = 2
            while (docs_dir / f"{doc_id}-{n}.txt").exists():
                n += 1
            doc_id = f"{doc_id}-{n}"

        (docs_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        tokens = int(row["tokens"]) if pd.notna(row.get("tokens")) else 0
        meta = {
            "id": doc_id,
            "title": title,
            "author": str(row.get("author", "")),
            "type": str(row.get("type", "")),
            "tokens": tokens,
            "chars": len(text),
        }
        (docs_dir / f"{doc_id}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False)
        )
        manifest["documents"].append(meta)
        added += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    console.print(f"[green]Imported {added} document(s)[/green] to [cyan]{out.resolve()}[/cyan]")

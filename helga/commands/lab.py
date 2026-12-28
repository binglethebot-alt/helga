"""Helga Lab web app launcher."""
from __future__ import annotations

import typer

app = typer.Typer(help="Helga Lab — the self-hosted analysis dashboard.")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes."),
) -> None:
    """Launch the Helga Lab web app (uvicorn)."""
    import uvicorn
    from rich.console import Console

    console = Console()
    console.print(f"[green]Helga Lab[/green] → [cyan]http://{host}:{port}[/cyan] 🐾")
    uvicorn.run("helga.web.app:app", host=host, port=port, reload=reload)

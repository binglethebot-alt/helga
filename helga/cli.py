"""HELGA CLI — the corpus bridge and lab control."""

from __future__ import annotations

import typer
from rich.console import Console

from helga import __version__
from helga.commands import corpus, lab, sentiment
from helga.commands.doctor import doctor

app = typer.Typer(
    name="helga",
    help="HELGA — Humanities Environment for Language, Generation & Analysis 🐾",
    add_completion=False,
)
console = Console()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    """HELGA, the portable DH lab."""
    if version:
        console.print(f"HELGA v{__version__} 🐾")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())
        raise typer.Exit()


app.command(name="doctor", help="Check the HELGA environment.")(doctor)
app.add_typer(corpus.app, name="corpus")
app.add_typer(sentiment.app, name="sentiment")
app.add_typer(lab.app, name="lab")

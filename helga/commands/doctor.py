"""Environment health checks."""

from __future__ import annotations

import importlib.util
import platform
import sys

import typer
from rich.console import Console
from rich.table import Table

console = Console()

CORE_DEPS = [
    "typer",
    "rich",
    "questionary",
    "pandas",
    "numpy",
    "pyarrow",
    "requests",
    "matplotlib",
    "seaborn",
    "plotly",
    "openpyxl",
    "xlsxwriter",
    "docx",
    "pptx",
    "scipy",
    "nltk",
    "sklearn",
    "fastapi",
    "uvicorn",
]


def doctor() -> None:
    """Check the HELGA environment (Python + core deps)."""
    console.print("[bold]HELGA doctor[/bold] 🐾\n")

    table = Table(title="Environment")
    table.add_column("Check", style="cyan", no_wrap=True)
    table.add_column("Result", style="green")

    table.add_row("Python", f"{platform.python_version()}  ({sys.executable})")

    ok, missing = _check_deps()
    if ok:
        table.add_row("Core dependencies", "[green]all import OK[/green]")
    else:
        table.add_row("Core dependencies", f"[red]missing: {', '.join(missing)}[/red]")

    console.print(table)

    if ok:
        console.print("\n[green]All good.[/green]")
    else:
        console.print("\n[red]Some checks failed — see above.[/red]")
        raise typer.Exit(code=1)


def _check_deps() -> tuple[bool, list[str]]:
    missing = [name for name in CORE_DEPS if importlib.util.find_spec(name) is None]
    return not missing, missing

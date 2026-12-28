"""Sentiment analysis — cumulative sentiment arc."""

from __future__ import annotations

import re
from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(help="Sentiment — cumulative arc.")
console = Console()


def _read_text(source: str) -> str:
    p = Path(source)
    if p.is_dir():
        docs_dir = p / "documents"
        files = sorted((docs_dir if docs_dir.is_dir() else p).glob("*.txt"))
        return "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    return p.read_text(encoding="utf-8", errors="replace")


def _split(text: str, granularity: str) -> list[str]:
    if granularity == "paragraph":
        return [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _score_en(segs: list[str]) -> list[float]:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    try:
        sia = SentimentIntensityAnalyzer()
    except LookupError:
        console.print("Downloading VADER lexicon (first use) …")
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
    return [sia.polarity_scores(s)["compound"] for s in segs]


SENSALDO_URL = "https://svn.spraakbanken.gu.se/sb-arkiv/pub/lexikon/sensaldo/sensaldo-v02.zip"
SENSALDO_CACHE = Path.home() / ".cache" / "helga" / "sensaldo-fullform-v02.txt"
_NEGATORS = {"inte", "ej", "icke", "aldrig", "inget", "inga", "ingen"}


def _load_sensaldo() -> dict[str, float]:
    """Return wordform -> mean prior polarity, from the cached SenSALDO fullform list."""
    if not SENSALDO_CACHE.exists():
        console.print("Downloading SenSALDO lexicon (first use) …")
        import io
        import urllib.request
        import zipfile

        SENSALDO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(SENSALDO_URL, timeout=120).read()
        zf = zipfile.ZipFile(io.BytesIO(data))
        fullform = zf.read("sensaldo-fullform-v02.txt").decode("utf-8", errors="replace")
        SENSALDO_CACHE.write_text(fullform, encoding="utf-8")

    from collections import defaultdict

    acc: dict[str, list[int]] = defaultdict(list)
    for line in SENSALDO_CACHE.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        wordform = parts[0].strip().lower()
        pol = parts[2].rsplit(":", 1)[-1].strip()
        if pol in ("-1", "0", "1"):
            acc[wordform].append(int(pol))
    return {w: sum(v) / len(v) for w, v in acc.items()}


def _score_sv(segs: list[str]) -> list[float]:
    """Score Swedish segments with SenSALDO (mean prior polarity per token, simple negation)."""
    lexicon = _load_sensaldo()
    scores: list[float] = []
    for seg in segs:
        tokens = re.findall(r"[a-zåäöéü]+", seg.lower())
        if not tokens:
            scores.append(0.0)
            continue
        total = 0.0
        negate_next = False
        for tok in tokens:
            if tok in _NEGATORS:
                negate_next = True
                continue
            pol = lexicon.get(tok, 0.0)
            if negate_next and pol != 0.0:
                pol = -pol
                negate_next = False
            total += pol
        scores.append(total / len(tokens))
    return scores


@app.command()
def arc(
    source: str = typer.Argument(..., help="Text file or corpus directory."),
    lang: str = typer.Option("en", "--lang", help="Language: en (VADER) or sv (SenSALDO)."),
    granularity: str = typer.Option("sentence", "--granularity", help="sentence or paragraph."),
    out: Path = typer.Option(None, "--out", help="Write per-segment scores to .xlsx."),
    plot: Path = typer.Option(None, "--plot", help="Write a cumulative trajectory plot (.png)."),
) -> None:
    """Trace cumulative sentiment across a text (the HELGA method)."""
    text = _read_text(source)
    segs = _split(text, granularity)
    if not segs:
        console.print("[red]No text found to score.[/red]")
        raise typer.Exit(code=1)

    console.print(f"Scoring [cyan]{len(segs)}[/cyan] {granularity}(s) ({lang}) …")
    scores = _score_en(segs) if lang == "en" else _score_sv(segs)

    import numpy as np

    cumulative = np.cumsum(scores).tolist()
    n = len(segs)
    positions = [round(i / (n - 1) * 100, 2) for i in range(n)] if n > 1 else [100.0]

    mean = float(np.mean(scores))
    console.print(
        f"Segments: [bold]{n}[/bold] | mean score: [bold]{mean:+.3f}[/bold] | "
        f"cumulative drift: [bold]{cumulative[0]:+.3f}[/bold] → [bold]{cumulative[-1]:+.3f}[/bold]"
    )

    if out:
        _write_arc_xlsx(positions, segs, scores, cumulative, out)
        console.print(f"[green]Wrote[/green] [cyan]{out}[/cyan]")
    if plot:
        _write_arc_plot(positions, cumulative, plot)
        console.print(f"[green]Wrote[/green] [cyan]{plot}[/cyan]")


def _write_arc_xlsx(positions, segs, scores, cumulative, out):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "sentiment"
    ws.append(["position_pct", "segment", "score", "cumulative"])
    for pos, seg, s, c in zip(positions, segs, scores, cumulative):
        ws.append([pos, seg, s, c])
    wb.save(out)


def _write_arc_plot(positions, cumulative, plot):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(positions, cumulative, marker="o", linewidth=1.5, markersize=3)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Position in text (%)")
    ax.set_ylabel("Cumulative sentiment")
    ax.set_title("Cumulative sentiment arc")
    fig.tight_layout()
    fig.savefig(plot, dpi=150)
    plt.close(fig)

"""Cumulative sentiment arc (VADER + AFINN English; SenSALDO Swedish)."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

_NEGATORS_EN = {"not", "no", "never", "nor", "nothing", "none"}
_NEGATORS_SV = {"inte", "ej", "icke", "aldrig", "inget", "inga", "ingen"}
_SENSALDO_URL = "https://svn.spraakbanken.gu.se/sb-arkiv/pub/lexikon/sensaldo/sensaldo-v02.zip"
_SENSALDO_CACHE = Path.home() / ".cache" / "helga" / "sensaldo-fullform-v02.txt"
_AFINN_PATH = Path(__file__).parent / "afinn-en-165.txt"
_afinn: dict[str, float] | None = None


def split_segments(text: str, granularity: str = "sentence") -> list[str]:
    if granularity == "document":
        return [text] if text.strip() else []
    if granularity == "paragraph":
        return [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _load_afinn() -> dict[str, float]:
    global _afinn
    if _afinn is None:
        _afinn = {}
        for line in _AFINN_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                try:
                    _afinn[parts[0].lower()] = float(parts[1])
                except ValueError:
                    continue
    return _afinn


def _score_vader(segs: list[str]) -> list[tuple]:
    """Returns (score, None, None) — VADER's neutral is meaningful, no coverage tracked."""
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    try:
        sia = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
    return [(sia.polarity_scores(s)["compound"], None, None) for s in segs]


def _score_afinn(segs: list[str]) -> list[tuple]:
    """Returns (score, matched, eligible) per segment."""
    lex = _load_afinn()
    out: list[tuple] = []
    for seg in segs:
        tokens = re.findall(r"[a-zåäöéü]+", seg.lower())
        if not tokens:
            out.append((0.0, 0, 0))
            continue
        total = 0.0
        matched = 0
        negate_next = False
        for tok in tokens:
            if tok in _NEGATORS_EN:
                negate_next = True
                continue
            val = lex.get(tok, 0.0)
            if negate_next and val != 0.0:
                val = -val
                negate_next = False
            if val != 0.0:
                total += val
                matched += 1
        out.append((total / len(tokens), matched, len(tokens)))
    return out


def _score_en(segs: list[str], lexicon: str = "vader") -> list[tuple]:
    if lexicon == "afinn":
        return _score_afinn(segs)
    return _score_vader(segs)


def _load_sensaldo() -> dict[str, float]:
    if not _SENSALDO_CACHE.exists():
        import io
        import urllib.request
        import zipfile

        _SENSALDO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(_SENSALDO_URL, timeout=120).read()
        zf = zipfile.ZipFile(io.BytesIO(data))
        fullform = zf.read("sensaldo-fullform-v02.txt").decode("utf-8", errors="replace")
        _SENSALDO_CACHE.write_text(fullform, encoding="utf-8")

    from collections import defaultdict

    acc: dict[str, list[int]] = defaultdict(list)
    for line in _SENSALDO_CACHE.read_text(encoding="utf-8", errors="replace").splitlines():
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


def _score_sv(segs: list[str]) -> list[tuple]:
    """Returns (score, matched, eligible) per segment."""
    lexicon = _load_sensaldo()
    out: list[tuple] = []
    for seg in segs:
        tokens = re.findall(r"[a-zåäöéü]+", seg.lower())
        if not tokens:
            out.append((0.0, 0, 0))
            continue
        total = 0.0
        matched = 0
        negate_next = False
        for tok in tokens:
            if tok in _NEGATORS_SV:
                negate_next = True
                continue
            pol = lexicon.get(tok, 0.0)
            if negate_next and pol != 0.0:
                pol = -pol
                negate_next = False
            if pol != 0.0:
                total += pol
                matched += 1
        out.append((total / len(tokens), matched, len(tokens)))
    return out


def _classify(score: float, threshold: float) -> str:
    if score > threshold:
        return "positive"
    if score < -threshold:
        return "negative"
    return "neutral"


def sentiment_arc(
    segments: list[str],
    lang: str = "en",
    lexicon: str = "vader",
    threshold: float = 0.05,
    no_match_policy: str = "missing",
) -> dict:
    segs = [s for s in segments if s.strip()]
    empty = {
        "segments": 0, "mean": 0.0, "lexicon": lexicon, "threshold": threshold,
        "no_match_policy": no_match_policy,
        "scores": [], "cumulative": [], "positions": [], "labels": [], "coverage": [],
        "classification": {"positive": 0, "neutral": 0, "negative": 0, "missing": 0},
    }
    if not segs:
        return empty

    scored = _score_en(segs, lexicon) if lang == "en" else _score_sv(segs)
    lex_used = lexicon if lang == "en" else "sensaldo"

    scores: list = []
    labels: list[str] = []
    coverage: list = []
    for (score, matched, eligible) in scored:
        is_lexicon = matched is not None
        if is_lexicon and matched == 0 and no_match_policy != "neutral":
            if no_match_policy == "exclude":
                continue
            scores.append(None)
            labels.append("missing")
            coverage.append(0.0)
        else:
            scores.append(round(float(score), 4))
            labels.append(_classify(score, threshold))
            coverage.append(round(matched / eligible, 4) if (is_lexicon and eligible) else None)

    cumulative: list = []
    running = 0.0
    for s in scores:
        if s is not None:
            running += s
        cumulative.append(round(running, 4))

    n = len(scores)
    positions = [round(i / (n - 1) * 100, 2) for i in range(n)] if n > 1 else [100.0]
    valid = [s for s in scores if s is not None]
    mean = round(sum(valid) / len(valid), 4) if valid else 0.0
    counts = Counter(labels)

    return {
        "segments": n,
        "mean": mean,
        "lexicon": lex_used,
        "threshold": threshold,
        "no_match_policy": no_match_policy,
        "scores": scores,
        "cumulative": cumulative,
        "positions": positions,
        "labels": labels,
        "coverage": coverage,
        "classification": {
            "positive": counts.get("positive", 0),
            "neutral": counts.get("neutral", 0),
            "negative": counts.get("negative", 0),
            "missing": counts.get("missing", 0),
        },
    }


def segment_spans(text: str, granularity: str = "sentence") -> list[tuple[int, int, str]]:
    """Return (start, end, text) for each segment, with character offsets into text."""
    pattern = r"[^\n]+(?:\n(?!\n)[^\n]+)*" if granularity == "paragraph" else r"[^.!?]+[.!?]?"
    spans = []
    for m in re.finditer(pattern, text):
        raw = m.group(0)
        seg = raw.strip()
        if not seg:
            continue
        lead = len(raw) - len(raw.lstrip())
        start = m.start() + lead
        spans.append((start, start + len(seg), seg))
    return spans


def label_segments(
    segs: list[str],
    lang: str = "en",
    lexicon: str = "vader",
    threshold: float = 0.05,
    no_match_policy: str = "missing",
) -> list[str]:
    """Score + label a list of segments (positive/negative/neutral/missing/skip)."""
    scored = _score_en(segs, lexicon) if lang == "en" else _score_sv(segs)
    labels = []
    for (score, matched, eligible) in scored:
        is_lexicon = matched is not None
        if is_lexicon and matched == 0 and no_match_policy != "neutral":
            labels.append("skip" if no_match_policy == "exclude" else "missing")
        else:
            labels.append(_classify(score, threshold))
    return labels

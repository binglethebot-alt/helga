"""Term frequency trends across the corpus — with normalization + a segment manifest."""
from __future__ import annotations

from helga.analysis.textproc import Profile, tokenize


def _normalize(count: int, seg_tokens: int, normalization: str) -> float:
    if not seg_tokens:
        return 0.0
    if normalization == "per_1k":
        return round(count / seg_tokens * 1000, 2)
    if normalization == "per_10k":
        return round(count / seg_tokens * 10000, 2)
    return float(count)


def _build(segs: list[list[str]], query: str, normalization: str, mode: str, labels: list[str], extra: dict | None = None) -> dict:
    q = query.lower()
    n = max(1, len(segs))
    positions = [round(i / (n - 1) * 100, 1) if n > 1 else 100.0 for i in range(n)]
    raw = [seg.count(q) for seg in segs]
    seg_tokens = [len(seg) for seg in segs]
    freqs = [_normalize(raw[i], seg_tokens[i], normalization) for i in range(n)]
    manifest = [{
        "segment": i + 1,
        "label": labels[i],
        "tokens": seg_tokens[i],
        "raw_count": raw[i],
        "value": freqs[i],
    } for i in range(n)]
    out = {
        "query": query, "segments": n, "mode": mode, "normalization": normalization,
        "positions": positions, "frequencies": freqs, "raw_counts": raw,
        "segment_tokens": seg_tokens, "labels": labels, "manifest": manifest,
    }
    if extra:
        out.update(extra)
    return out


def trends(text: str, query: str, segments: int = 10, normalization: str = "per_10k") -> dict:
    toks = tokenize(text, Profile())
    n = max(1, len(toks))
    segs = [toks[int(s * n / segments):int((s + 1) * n / segments)] for s in range(segments)]
    return _build(segs, query, normalization, "equal", [f"segment {s + 1}" for s in range(segments)])


def trends_by_document(texts: list[str], query: str, labels: list[str] | None = None, normalization: str = "per_10k") -> dict:
    segs = [tokenize(t, Profile()) for t in texts]
    n = max(1, len(texts))
    if labels is None:
        labels = [f"doc {i + 1}" for i in range(n)]
    return _build(segs, query, normalization, "documents", labels)


def trends_by_chunks(text: str, query: str, chunk_size: int = 500, normalization: str = "per_10k") -> dict:
    toks = tokenize(text, Profile())
    chunks = [toks[i:i + chunk_size] for i in range(0, len(toks), chunk_size)]
    n = max(1, len(chunks))
    return _build(chunks, query, normalization, "chunks", [f"chunk {i + 1}" for i in range(n)], {"chunk_size": chunk_size})

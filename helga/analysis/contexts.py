"""Keyword-in-context (KWIC) analysis — query modes, matching, reproducible sampling."""
from __future__ import annotations

import random
import re

_TOKEN_RE = re.compile(r"[A-Za-zÅÄÖåäöÉéÜü0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _matches(tok: str, query: str, query_mode: str, case_sensitive: bool) -> bool:
    if query_mode == "regex":
        try:
            return re.search(query, tok) is not None
        except re.error:
            return False
    if case_sensitive:
        return tok == query
    return tok.lower() == query.lower()


def contexts(
    texts: list[str],
    query: str,
    window: int = 6,
    limit: int = 50,
    query_mode: str = "literal",
    case_sensitive: bool = False,
    hit_selection: str = "first",
    random_seed: int = 42,
    sort_by: str = "corpus_order",
    labels: list[str] | None = None,
) -> dict:
    hits: list[dict] = []
    for doc_id, text in enumerate(texts):
        doc_label = labels[doc_id] if labels else f"doc {doc_id + 1}"
        tokens = _tokenize(text)
        for i, tok in enumerate(tokens):
            if _matches(tok, query, query_mode, case_sensitive):
                hits.append({
                    "document": doc_label,
                    "index": i,
                    "left": " ".join(tokens[max(0, i - window):i]),
                    "keyword": tok,
                    "right": " ".join(tokens[i + 1:i + 1 + window]),
                })

    total_hits = len(hits)

    if hit_selection == "random":
        rng = random.Random(random_seed)
        hits = rng.sample(hits, min(limit, len(hits)))
    elif hit_selection == "all":
        pass  # keep every hit
    else:  # "first"
        hits = hits[:limit]

    if sort_by == "left_context":
        hits.sort(key=lambda h: h["left"].lower())
    elif sort_by == "right_context":
        hits.sort(key=lambda h: h["right"].lower())

    return {
        "query": query,
        "query_mode": query_mode,
        "case_sensitive": case_sensitive,
        "hit_selection": hit_selection,
        "total_hits": total_hits,
        "shown": len(hits),
        "contexts": hits,
    }

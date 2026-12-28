"""Term frequency analysis — document frequency, n-grams, TF-IDF, normalization."""
from __future__ import annotations

import math
import re
from collections import Counter

from helga.analysis import textproc

# --- Legacy tokenizer (kept only for trends/contexts until they migrate to textproc) ---
_LEGACY_RE = re.compile(r"[a-zåäöéü]+")
_legacy_stop: dict[str, set[str]] = {}


def tokenize(text: str) -> list[str]:
    return _LEGACY_RE.findall(text.lower())


def _load_stopwords(lang: str) -> set[str]:
    import nltk
    from nltk.corpus import stopwords

    key = {"en": "english", "sv": "swedish"}.get(lang.lower(), lang.lower())
    if key not in _legacy_stop:
        nltk.download("stopwords", quiet=True)
        _legacy_stop[key] = set(stopwords.words(key))
    return _legacy_stop[key]


def _ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def term_analysis(
    texts: list[str],
    profile: textproc.Profile,
    limit: int = 50,
    ngram_range: str = "1",
    ranking: str = "frequency",
) -> dict:
    doc_tokens = textproc.tokenize_documents(texts, profile)
    ns = [1] if ngram_range == "1" else ([2] if ngram_range == "2" else [1, 2])

    doc_counts: list[Counter] = []
    for toks in doc_tokens:
        c: Counter = Counter()
        for n in ns:
            c.update(_ngrams(toks, n))
        doc_counts.append(c)

    n_docs = len(doc_counts)
    total_tokens = sum(len(t) for t in doc_tokens) or 1
    doc_lens = [len(t) or 1 for t in doc_tokens]

    total_count: Counter = Counter()
    doc_freq: Counter = Counter()
    for c in doc_counts:
        for term in c:
            total_count[term] += c[term]
            doc_freq[term] += 1

    idf = {term: math.log(n_docs / df) for term, df in doc_freq.items()} if n_docs else {}

    tfidf: dict[str, float] = {}
    for i, c in enumerate(doc_counts):
        for term, cnt in c.items():
            tfidf[term] = tfidf.get(term, 0.0) + (cnt / doc_lens[i]) * idf[term]

    rows = []
    for term, count in total_count.items():
        df = doc_freq[term]
        rows.append({
            "term": term,
            "count": count,
            "document_frequency": df,
            "tfidf": round(tfidf[term], 4),
            "frequency_per_10k": round(count / total_tokens * 10000, 2),
        })

    key = {"frequency": "count", "document_frequency": "document_frequency", "tfidf": "tfidf"}.get(
        ranking, "count"
    )
    rows.sort(key=lambda r: r[key], reverse=True)
    rows = rows[:limit]

    return {
        "terms": rows,
        "total_documents": n_docs,
        "total_tokens": total_tokens,
        "ranking": ranking,
        "ngram_range": ngram_range,
        "profile": profile.to_dict(),
        "profile_hash": profile.hash(),
    }

"""Preprocessing profile + word-count analysis (the transparent foundation)."""
from __future__ import annotations

from collections import Counter

from helga.analysis.textproc import Profile, tokenize_with_breakdown


def preprocess(text: str, profile: Profile) -> dict:
    b = tokenize_with_breakdown(text, profile)
    raw = b["raw"]
    lexical = b["lexical"]
    raw_types = len(set(raw))
    lex_types = len(set(lexical))
    lex_counter = Counter(lexical)
    hapax = sum(1 for c in lex_counter.values() if c == 1)
    ttr = round(lex_types / len(lexical), 4) if lexical else 0.0
    return {
        "profile": profile.to_dict(),
        "profile_hash": profile.hash(),
        "raw_token_count": len(raw),
        "raw_type_count": raw_types,
        "lexical_token_count": len(lexical),
        "lexical_type_count": lex_types,
        "hapax_count": hapax,
        "type_token_ratio": ttr,
        "removed_as_numbers": b["removed_numbers"],
        "removed_by_length": b["removed_length"],
        "removed_as_stopwords": b["removed_stop"],
        "top": [{"term": t, "count": c} for t, c in lex_counter.most_common(20)],
    }

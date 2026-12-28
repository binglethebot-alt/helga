"""Shared preprocessing profile + tokenizer — the foundation every lexical module uses."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-zåäöéü0-9]+")
_LANG_MAP = {"en": "english", "sv": "swedish"}
_stop_cache: dict[str, set[str]] = {}


@dataclass(frozen=True)
class Profile:
    language: str = "en"
    lowercase: bool = True
    min_token_length: int = 2
    remove_numbers: bool = False
    stoplist: str = "none"  # none | en | sv
    custom_stopwords: tuple[str, ...] = ()

    def stopwords(self) -> set[str]:
        out = {w.lower() for w in self.custom_stopwords}
        if self.stoplist in ("en", "sv"):
            out |= _nltk_stopwords(self.stoplist)
        return out

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "lowercase": self.lowercase,
            "min_token_length": self.min_token_length,
            "remove_numbers": self.remove_numbers,
            "stoplist": self.stoplist,
            "custom_stopwords": list(self.custom_stopwords),
        }

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _nltk_stopwords(lang: str) -> set[str]:
    key = _LANG_MAP.get(lang, lang)
    if key not in _stop_cache:
        import nltk
        from nltk.corpus import stopwords

        nltk.download("stopwords", quiet=True)
        _stop_cache[key] = set(stopwords.words(key))
    return _stop_cache[key]


def _raw(text: str, profile: Profile) -> list[str]:
    s = text.lower() if profile.lowercase else text
    return _WORD_RE.findall(s)


def tokenize(text: str, profile: Profile) -> list[str]:
    return tokenize_with_breakdown(text, profile)["lexical"]


def tokenize_documents(texts: list[str], profile: Profile) -> list[list[str]]:
    return [tokenize(t, profile) for t in texts]


def tokenize_with_breakdown(text: str, profile: Profile) -> dict:
    """Return raw + filtered tokens plus per-stage removal counts."""
    raw = _raw(text, profile)
    stop = profile.stopwords()
    lexical: list[str] = []
    removed_numbers = removed_length = removed_stop = 0
    for t in raw:
        if profile.remove_numbers and t.isdigit():
            removed_numbers += 1
        elif len(t) < profile.min_token_length:
            removed_length += 1
        elif t in stop:
            removed_stop += 1
        else:
            lexical.append(t)
    return {
        "raw": raw,
        "lexical": lexical,
        "removed_numbers": removed_numbers,
        "removed_length": removed_length,
        "removed_stop": removed_stop,
    }
